//! Per-expert SLRU / decaying-LFU VRAM cache with async H2D staging for large MoE models
//! (e.g. `Qwen4-35B-A3B`: `40` layers x `256` experts x `~1.18 MB` = `12.11 GB` total).
//!
//! Tracks `(layer, expert)` slots in a contiguous device slab (`DevPool`), keeps hot experts
//! resident using frequency-weighted LRU eviction with periodic halving decay, and promotes
//! cold experts asynchronously over a dedicated `CUstream` with pinned host staging so GPU
//! hits and shared experts can overlap with CPU cold-expert execution.

use super::buf::{align_up, DevPool, DevPtr, DoneEvent, GraphApi, PinnedBuf, Stream, ALIGN};
use std::collections::HashMap;
use std::sync::Arc;

/// Identifies a single routed expert weight bundle (`gate` / `up` / `down`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExpertKey {
    pub layer: u16,
    pub expert: u16,
}

impl ExpertKey {
    pub const fn new(layer: u16, expert: u16) -> ExpertKey {
        ExpertKey { layer, expert }
    }
}

/// Result of partitioning a layer's routed experts into GPU cache hits vs CPU cold misses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertHit {
    pub expert: u16,
    pub slot: u32,
    pub ptr: DevPtr,
    pub logical_bytes: usize,
}

#[derive(Debug, Clone, Copy)]
struct SlotMeta {
    key: ExpertKey,
    logical_bytes: usize,
    freq: u32,
    last_used: u64,
    in_flight: bool,
}

/// Pure-Rust slot table implementing decaying-LFU / frequency-weighted LRU eviction.
pub struct SlotTable {
    slot_stride: usize,
    max_slots: usize,
    decay_interval: u64,
    clock: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    slots: Vec<Option<SlotMeta>>,
    index: HashMap<ExpertKey, u32>,
}

impl SlotTable {
    /// Builds a slot table for `capacity_bytes` divided into `slot_bytes` slots (256B-aligned).
    pub fn new(capacity_bytes: usize, slot_bytes: usize, decay_interval: u64) -> Option<SlotTable> {
        if slot_bytes == 0 {
            return None;
        }
        let slot_stride = align_up(slot_bytes, ALIGN)?;
        let max_slots = capacity_bytes / slot_stride;
        if max_slots == 0 {
            return None;
        }
        Some(SlotTable {
            slot_stride,
            max_slots,
            decay_interval,
            clock: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            slots: vec![None; max_slots],
            index: HashMap::with_capacity(max_slots),
        })
    }

    pub fn slot_stride(&self) -> usize {
        self.slot_stride
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    pub fn stats(&self) -> (u64, u64, u64) {
        (self.hits, self.misses, self.evictions)
    }

    /// Byte offset inside the contiguous VRAM pool for `slot`.
    pub fn slot_offset(&self, slot: u32) -> usize {
        slot as usize * self.slot_stride
    }

    fn tick(&mut self) {
        self.clock = self.clock.wrapping_add(1);
        if self.decay_interval > 0 && self.clock.is_multiple_of(self.decay_interval) {
            for meta in self.slots.iter_mut().flatten() {
                meta.freq >>= 1;
            }
        }
    }

    /// Looks up `key` without mutating stats or frequencies (for static resident layers).
    pub fn get_readonly(&self, key: ExpertKey) -> Option<(u32, usize)> {
        let &slot = self.index.get(&key)?;
        let meta = self.slots[slot as usize].as_ref()?;
        (!meta.in_flight).then_some((slot, meta.logical_bytes))
    }

    /// Updates the stored frequency of a resident `key` if present.
    pub fn set_freq(&mut self, key: ExpertKey, freq: u32) {
        if let Some(&slot) = self.index.get(&key) {
            if let Some(meta) = self.slots[slot as usize].as_mut() {
                meta.freq = freq;
            }
        }
    }

    /// Returns the lowest `(key, freq)` among ready resident slots when the table is full.
    pub fn min_resident_freq(&self) -> Option<(ExpertKey, u32)> {
        if self.index.len() < self.max_slots {
            return None;
        }
        self.slots.iter().flatten().filter(|m| !m.in_flight).min_by_key(|m| (m.freq, m.last_used)).map(|m| (m.key, m.freq))
    }

    /// Clears all resident entries and resets cache statistics.
    pub fn clear(&mut self) {
        self.clock = 0;
        self.hits = 0;
        self.misses = 0;
        self.evictions = 0;
        self.slots.fill(None);
        self.index.clear();
    }

    /// Looks up `key`, updating its recency/frequency on hit.
    /// In-flight slots (still being DMA'd) are reported as misses so compute never reads partial data.
    pub fn get(&mut self, key: ExpertKey) -> Option<(u32, usize)> {
        self.tick();
        if let Some(&slot) = self.index.get(&key) {
            let meta = self.slots[slot as usize].as_mut()?;
            if meta.in_flight {
                self.misses += 1;
                return None;
            }
            meta.freq = meta.freq.saturating_add(1);
            meta.last_used = self.clock;
            self.hits += 1;
            return Some((slot, meta.logical_bytes));
        }
        self.misses += 1;
        None
    }

    /// Splits a layer's routed `experts` into resident GPU hits and cold CPU misses.
    pub fn partition(&mut self, base_ptr: DevPtr, layer: u16, experts: &[u16]) -> (Vec<ExpertHit>, Vec<u16>) {
        let mut gpu_hits = Vec::with_capacity(experts.len());
        let mut cpu_misses = Vec::new();
        for &expert in experts {
            let key = ExpertKey::new(layer, expert);
            if let Some((slot, logical_bytes)) = self.get(key) {
                gpu_hits.push(ExpertHit { expert, slot, ptr: base_ptr + self.slot_offset(slot) as u64, logical_bytes });
            } else {
                cpu_misses.push(expert);
            }
        }
        (gpu_hits, cpu_misses)
    }

    /// Reserves a slot for `key` (`logical_bytes <= slot_stride`), evicting the coldest non-in-flight
    /// slot if full. Returns `None` only if `logical_bytes` exceeds `slot_stride` or every slot is in flight.
    pub fn allocate(&mut self, key: ExpertKey, logical_bytes: usize, in_flight: bool) -> Option<u32> {
        if logical_bytes > self.slot_stride {
            return None;
        }
        self.tick();
        if let Some(&slot) = self.index.get(&key) {
            let meta = self.slots[slot as usize].as_mut()?;
            meta.logical_bytes = logical_bytes;
            meta.freq = meta.freq.saturating_add(1);
            meta.last_used = self.clock;
            meta.in_flight = in_flight;
            return Some(slot);
        }
        let slot = if let Some(pos) = self.slots.iter().position(Option::is_none) {
            pos as u32
        } else {
            let (victim_idx, _) = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.as_ref().filter(|m| !m.in_flight).map(|m| (i, (m.freq, m.last_used))))
                .min_by_key(|&(_, score)| score)?;
            if let Some(old) = self.slots[victim_idx].take() {
                self.index.remove(&old.key);
                self.evictions += 1;
            }
            victim_idx as u32
        };
        self.slots[slot as usize] = Some(SlotMeta { key, logical_bytes, freq: 1, last_used: self.clock, in_flight });
        self.index.insert(key, slot);
        Some(slot)
    }

    /// Marks all in-flight slots as resident and readable after async copy stream sync.
    pub fn mark_all_ready(&mut self) {
        for meta in self.slots.iter_mut().flatten() {
            meta.in_flight = false;
        }
    }
}

/// GPU-backed per-expert VRAM cache with dedicated async copy stream and pinned staging buffer.
pub struct MoeExpertCache {
    // Drop order: event -> copy_stream -> staging -> pool (while CUDA context remains valid).
    copy_event: Option<DoneEvent>,
    copy_stream: Stream,
    staging: Option<PinnedBuf<u8>>,
    pool: DevPool,
    base_ptr: DevPtr,
    table: SlotTable,
    api: Arc<GraphApi>,
}

impl MoeExpertCache {
    /// Allocates a cache of `num_slots` slots, each rounded up to 256 bytes from `max_expert_bytes`.
    ///
    /// # Safety
    /// `ctx` must be valid and current on the calling thread.
    pub unsafe fn new(
        api: Arc<GraphApi>,
        ctx: *mut std::ffi::c_void,
        num_slots: usize,
        max_expert_bytes: usize,
        decay_interval: u64,
    ) -> Result<MoeExpertCache, String> {
        let slot_stride = align_up(max_expert_bytes.max(1), ALIGN).ok_or("expert slot size overflow")?;
        let capacity = num_slots.checked_mul(slot_stride).ok_or("expert cache capacity overflow")?;
        let table = SlotTable::new(capacity, slot_stride, decay_interval).ok_or("invalid MoE cache dimensions")?;
        let mut pool = DevPool::new(api.clone(), ctx, capacity)?;
        let base_ptr = pool.alloc(capacity).ok_or("failed to reserve MoE expert slab")?;
        let copy_stream = Stream::new(api.clone(), ctx)?;
        let copy_event = DoneEvent::new(api.clone(), ctx);
        let staging = PinnedBuf::<u8>::new(api.clone(), ctx, slot_stride);
        Ok(MoeExpertCache { copy_event, copy_stream, staging, pool, base_ptr, table, api })
    }

    pub fn table(&self) -> &SlotTable {
        &self.table
    }

    pub fn base_ptr(&self) -> DevPtr {
        self.base_ptr
    }

    pub fn capacity_bytes(&self) -> usize {
        self.pool.capacity()
    }

    /// Updates the stored frequency of a resident `key`.
    pub fn set_freq(&mut self, key: ExpertKey, freq: u32) {
        self.table.set_freq(key, freq);
    }

    /// Returns the coldest ready resident `(key, freq)` when the cache is full.
    pub fn min_resident_freq(&self) -> Option<(ExpertKey, u32)> {
        self.table.min_resident_freq()
    }

    /// Returns all currently resident keys (including in-flight slots).
    pub fn resident_keys(&self) -> Vec<ExpertKey> {
        self.table.index.keys().copied().collect()
    }

    /// Waits for pending DMA promotions and clears all cached slots.
    ///
    /// # Safety
    /// The CUDA context passed to [`Self::new`] must be current on the calling thread.
    pub unsafe fn clear(&mut self) -> Result<(), String> {
        self.finish_promotions()?;
        self.table.clear();
        Ok(())
    }

    /// Splits a layer's routed experts into GPU hits and CPU cold misses.
    pub fn partition(&mut self, layer: u16, experts: &[u16]) -> (Vec<ExpertHit>, Vec<u16>) {
        self.table.partition(self.base_ptr, layer, experts)
    }

    /// Returns `true` when `copy_stream` has no in-flight DMA promotion (non-blocking).
    /// Marks previously in-flight slots ready if their event has completed.
    ///
    /// # Safety
    /// The CUDA context passed to [`Self::new`] must be current on the calling thread.
    pub unsafe fn is_copy_ready(&mut self) -> bool {
        if let Some(ev) = self.copy_event.as_ref() {
            if self.table.slots.iter().any(|s| s.is_some_and(|m| m.in_flight)) {
                if !ev.is_ready() {
                    return false;
                }
                self.table.mark_all_ready();
            }
        }
        true
    }

    /// Attempts to queue an asynchronous promotion without blocking if a previous DMA is still in flight.
    /// Returns `Ok(None)` when the single staging buffer is busy or the cache has no evictable slot.
    ///
    /// # Safety
    /// The CUDA context passed to [`Self::new`] must be current on the calling thread.
    pub unsafe fn try_promote_async(&mut self, key: ExpertKey, host_bytes: &[u8]) -> Result<Option<(u32, DevPtr)>, String> {
        if host_bytes.len() > self.table.slot_stride() {
            return Err("expert payload exceeds cache slot stride".into());
        }
        if let Some(ev) = self.copy_event.as_ref() {
            if self.table.slots.iter().any(|s| s.is_some_and(|m| m.in_flight)) {
                if !ev.is_ready() {
                    return Ok(None);
                }
                self.table.mark_all_ready();
            }
        }
        let Some(slot) = self.table.allocate(key, host_bytes.len(), self.staging.is_some()) else {
            return Ok(None);
        };
        let dst = self.base_ptr + self.table.slot_offset(slot) as u64;
        if let Some(staging) = self.staging.as_mut() {
            staging.as_mut_slice()[..host_bytes.len()].copy_from_slice(host_bytes);
            let src = &staging.as_slice()[..host_bytes.len()];
            self.copy_stream.htod_async(dst, src)?;
            if let Some(ev) = self.copy_event.as_ref() {
                ev.record(&self.copy_stream)?;
            }
        } else if !host_bytes.is_empty() && (self.api.htod)(dst, host_bytes.as_ptr().cast(), host_bytes.len()) != 0 {
            return Err("cuMemcpyHtoD_v2 failed promoting expert".into());
        }
        Ok(Some((slot, dst)))
    }

    /// Queues an asynchronous promotion of `host_bytes` into the cache over `copy_stream`.
    /// Falls back to synchronous `cuMemcpyHtoD` when pinned staging is unavailable.
    ///
    /// # Safety
    /// The CUDA context passed to [`Self::new`] must be current on the calling thread.
    pub unsafe fn promote_async(&mut self, key: ExpertKey, host_bytes: &[u8]) -> Result<Option<(u32, DevPtr)>, String> {
        if host_bytes.len() > self.table.slot_stride() {
            return Err("expert payload exceeds cache slot stride".into());
        }
        // Wait for any previous DMA sharing the single pinned staging buffer before overwriting it.
        if self.staging.is_some() {
            self.finish_promotions()?;
        }
        let Some(slot) = self.table.allocate(key, host_bytes.len(), self.staging.is_some()) else {
            return Ok(None);
        };
        let dst = self.base_ptr + self.table.slot_offset(slot) as u64;
        if let Some(staging) = self.staging.as_mut() {
            staging.as_mut_slice()[..host_bytes.len()].copy_from_slice(host_bytes);
            let src = &staging.as_slice()[..host_bytes.len()];
            self.copy_stream.htod_async(dst, src)?;
            if let Some(ev) = self.copy_event.as_ref() {
                ev.record(&self.copy_stream)?;
            }
        } else if !host_bytes.is_empty() && (self.api.htod)(dst, host_bytes.as_ptr().cast(), host_bytes.len()) != 0 {
            return Err("cuMemcpyHtoD_v2 failed promoting expert".into());
        }
        Ok(Some((slot, dst)))
    }

    /// Waits for all queued async promotions on `copy_stream` to finish and marks them ready.
    ///
    /// # Safety
    /// The CUDA context passed to [`Self::new`] must be current on the calling thread.
    pub unsafe fn finish_promotions(&mut self) -> Result<(), String> {
        if let Some(ev) = self.copy_event.as_ref() {
            // Only wait when at least one slot is still in flight.
            if self.table.slots.iter().any(|s| s.is_some_and(|m| m.in_flight)) {
                ev.wait_poll()?;
            }
        } else {
            self.copy_stream.sync()?;
        }
        self.table.mark_all_ready();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_table_hit_miss_and_partition() {
        assert!(SlotTable::new(0, 1024, 0).is_none());
        assert!(SlotTable::new(1024, 0, 0).is_none());
        assert!(SlotTable::new(128, 512, 0).is_none());

        let mut t = SlotTable::new(4 * 512, 300, 0).unwrap();
        assert_eq!(t.slot_stride(), 512);
        assert_eq!(t.max_slots(), 4);
        assert!(t.is_empty());

        let s0 = t.allocate(ExpertKey::new(0, 1), 256, false).unwrap();
        let s1 = t.allocate(ExpertKey::new(0, 2), 300, false).unwrap();
        assert_ne!(s0, s1);
        assert!(t.allocate(ExpertKey::new(0, 3), 600, false).is_none());

        let (hits, misses) = t.partition(0x1000, 0, &[1, 9, 2, 7]);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].expert, 1);
        assert_eq!(hits[0].ptr, 0x1000 + t.slot_offset(s0) as u64);
        assert_eq!(hits[1].expert, 2);
        assert_eq!(hits[1].logical_bytes, 300);
        assert_eq!(misses, vec![9, 7]);
        assert_eq!(t.stats(), (2, 2, 0));
    }

    #[test]
    fn slru_decay_and_eviction_keeps_hot_experts() {
        let mut t = SlotTable::new(3 * 256, 256, 8).unwrap();
        let k_hot = ExpertKey::new(1, 0);
        let k_warm = ExpertKey::new(1, 1);
        let k_cold = ExpertKey::new(1, 2);
        let k_new = ExpertKey::new(1, 3);
        let k_pin = ExpertKey::new(1, 4);

        t.allocate(k_hot, 128, false).unwrap();
        t.allocate(k_warm, 128, false).unwrap();
        t.allocate(k_cold, 128, false).unwrap();
        // Make k_hot very frequent and k_warm moderately frequent.
        for _ in 0..10 {
            assert!(t.get(k_hot).is_some());
        }
        assert!(t.get(k_warm).is_some());
        // Insert k_new -> must evict k_cold.
        t.allocate(k_new, 128, true).unwrap();
        assert!(t.get(k_cold).is_none());
        assert!(t.get(k_hot).is_some());
        // In-flight slot reads as a miss and cannot be evicted.
        assert!(t.get(k_new).is_none());
        t.mark_all_ready();
        assert!(t.get(k_new).is_some());
        // Decay halves frequencies; verify hot remains resident on next eviction.
        for _ in 0..8 {
            let _ = t.get(k_pin);
        }
        t.allocate(k_pin, 128, false).unwrap();
        assert!(t.get(k_hot).is_some());
        assert_eq!(t.len(), 3);
    }

    #[test]
    fn cuda_gpu_moe_cache_async_promote_round_trip() {
        let Ok(api) = GraphApi::load() else {
            eprintln!("no CUDA driver, skipping");
            return;
        };
        let api = Arc::new(api);
        // SAFETY: ordinal 0 test using 256 KiB total VRAM; cache/stream dropped before ctx destroy.
        unsafe {
            if (api.init)(0) != 0 {
                return;
            }
            let mut dev = 0;
            if (api.device_get)(&mut dev, 0) != 0 {
                return;
            }
            let mut ctx = std::ptr::null_mut();
            assert_eq!((api.ctx_create)(&mut ctx, 0, dev), 0);
            {
                let slot_bytes = 64 * 1024;
                let mut cache = MoeExpertCache::new(api.clone(), ctx, 4, slot_bytes, 64).unwrap();
                assert!(cache.capacity_bytes() <= 1 << 20);
                for e in 0..5u16 {
                    let payload: Vec<u8> = (0..slot_bytes).map(|i| ((i as u32 + e as u32 * 31) & 0xFF) as u8).collect();
                    let (_slot, ptr) = cache.promote_async(ExpertKey::new(0, e), &payload).unwrap().unwrap();
                    cache.finish_promotions().unwrap();
                    let mut back = vec![0u8; slot_bytes];
                    assert_eq!((api.dtoh)(back.as_mut_ptr().cast(), ptr, slot_bytes), 0);
                    assert_eq!(back, payload, "mismatch for expert {e}");
                }
                assert_eq!(cache.table().len(), 4);
                let (_, _, evictions) = cache.table().stats();
                assert_eq!(evictions, 1);
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }
}
