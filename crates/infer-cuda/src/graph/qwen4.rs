//! Hybrid GPU/CPU MoE routing, cache sizing, and CPU cold-expert overlap helpers
//! for `Qwen4-35B-A3B` and similar sparse-attention / DeltaNet / hyper-connection models.
//!
//! Each `MoeExpertCache` slot packs `[gate | up | down]` with 256-byte alignment between
//! matrices so `GemvFast::launch_moe_gemv` can address `cache.base_ptr() + part_off + slot * slot_stride`
//! directly using `ExpertHit::slot` indices.

use super::buf::{align_up, ALIGN};
use infer_core::cpu::matmul::{products, products_beside, Product};
use infer_core::cpu::{self, Cpu};
use infer_core::graph::{DecoderExperts, Handles};
use infer_core::quant::{act_format, quantize_act, GgmlType};

/// Reserve left inside `free_budget` when auto-sizing `MoeExpertCache`.
const CACHE_RESERVE_BYTES: usize = 256 << 20;
/// Cap on auto-sized MoE cache budget so very large GPUs still leave comfortable headroom.
const MAX_AUTO_CACHE_BYTES: usize = 4352 << 20; // ~4.25 GiB (~3,600 Qwen4 experts)

/// Packed `[gate | up | down]` byte layout inside one `MoeExpertCache` slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertLayout {
    pub gate_ty: GgmlType,
    pub up_ty: GgmlType,
    pub down_ty: GgmlType,
    pub embd: usize,
    pub expert_rows: usize,
    pub gate_bytes: usize,
    pub up_bytes: usize,
    pub down_bytes: usize,
    pub gate_off: usize,
    pub up_off: usize,
    pub down_off: usize,
    pub slot_bytes: usize,
}

impl ExpertLayout {
    /// Computes the 256B-aligned packed slot layout for one routed expert.
    pub fn from_decoder(desc: &DecoderExperts<'_>, embd: usize) -> Result<ExpertLayout, String> {
        let rows = desc.expert_rows;
        if embd == 0 || rows == 0 {
            return Err("degenerate MoE expert dimensions".into());
        }
        let gate_bytes = desc.gate.ty.row_bytes(embd).checked_mul(rows).ok_or("expert gate size overflow")?;
        let up_bytes = desc.up.ty.row_bytes(embd).checked_mul(rows).ok_or("expert up size overflow")?;
        let down_bytes = desc.down.ty.row_bytes(rows).checked_mul(embd).ok_or("expert down size overflow")?;
        let gate_off = 0usize;
        let up_off = align_up(gate_bytes.max(1), ALIGN).ok_or("expert up offset overflow")?;
        let down_off = up_off
            .checked_add(align_up(up_bytes.max(1), ALIGN).ok_or("expert down size overflow")?)
            .ok_or("expert down offset overflow")?;
        let slot_bytes =
            down_off.checked_add(align_up(down_bytes.max(1), ALIGN).ok_or("expert slot size overflow")?).ok_or("expert slot overflow")?;
        if desc.n_expert == 0 {
            return Err("MoE layer has 0 experts".into());
        }
        let gate_step = desc.gate.data.len() / desc.n_expert;
        let up_step = desc.up.data.len() / desc.n_expert;
        let down_step = desc.down.data.len() / desc.n_expert;
        if gate_bytes > gate_step || up_bytes > up_step || down_bytes > down_step {
            return Err(format!(
                "expert payload exceeds tensor stride (gate {gate_bytes}/{gate_step}, up {up_bytes}/{up_step}, down {down_bytes}/{down_step})"
            ));
        }
        if desc.expert_step != 0 && rows > desc.expert_step {
            return Err(format!("expert rows ({rows}) exceed expert_step ({})", desc.expert_step));
        }
        Ok(ExpertLayout {
            gate_ty: desc.gate.ty,
            up_ty: desc.up.ty,
            down_ty: desc.down.ty,
            embd,
            expert_rows: rows,
            gate_bytes,
            up_bytes,
            down_bytes,
            gate_off,
            up_off,
            down_off,
            slot_bytes,
        })
    }
}

/// Computes the number of `MoeExpertCache` slots that fit inside `free_budget`.
///
/// Honors `disabled` (`DRAGGY_CUDA_NO_MOE_CACHE=1`) and optional `override_mb`
/// (`DRAGGY_CUDA_MOE_CACHE_MB`), otherwise auto-sizes up to ~4.25 GiB minus `CACHE_RESERVE_BYTES`.
pub fn compute_moe_cache_slots(
    free_budget: usize,
    dense_bytes: usize,
    session_bytes: usize,
    slot_bytes: usize,
    override_mb: Option<&str>,
    disabled: bool,
) -> usize {
    if disabled || slot_bytes == 0 {
        return 0;
    }
    let Some(stride) = align_up(slot_bytes, ALIGN) else { return 0 };
    let used = dense_bytes.saturating_add(session_bytes).saturating_add(CACHE_RESERVE_BYTES);
    let avail = free_budget.saturating_sub(used);
    if avail < stride {
        return 0;
    }
    let target = match override_mb.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(0) => return 0,
        Some(mb) => mb.saturating_mul(1 << 20).min(avail),
        None => avail.min(MAX_AUTO_CACHE_BYTES),
    };
    target / stride
}

/// Selects the top-`n_expert_used` routed experts from `logits` (length `n_expert`).
///
/// Supports softmax vs sigmoid scoring, optional router `bias` (added for selection only),
/// optional group top-`k` (`n_group`/`group_used`), optional weight normalization (`norm_w`),
/// and final `scale`.
#[allow(clippy::too_many_arguments)]
pub fn select_top_k_experts(
    logits: &[f32],
    n_expert: usize,
    n_expert_used: usize,
    sigmoid: bool,
    bias: Option<&[f32]>,
    norm_w: bool,
    scale: f32,
    n_group: usize,
    group_used: usize,
) -> Vec<(u16, f32)> {
    let k = n_expert_used.min(n_expert);
    if n_expert == 0 || k == 0 || logits.len() < n_expert {
        return Vec::new();
    }
    let mut probs = vec![0.0f32; n_expert];
    if sigmoid {
        for (p, &z) in probs.iter_mut().zip(&logits[..n_expert]) {
            *p = 1.0 / (1.0 + (-z).exp());
        }
    } else {
        let m = logits[..n_expert].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for (p, &z) in probs.iter_mut().zip(&logits[..n_expert]) {
            let e = (z - m).exp();
            *p = e;
            sum += e;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        for p in &mut probs {
            *p *= inv;
        }
    }

    let mut sel_scores = probs.clone();
    if let Some(b) = bias {
        for (s, &bi) in sel_scores.iter_mut().zip(b.iter()) {
            *s += bi;
        }
    }

    // Group top-k masking matching `infer-core/src/model.rs`: sum of top-2 scores per group.
    if n_group > 1 && group_used > 0 && group_used < n_group && n_expert.is_multiple_of(n_group) {
        let gsz = n_expert / n_group;
        let mut gscores: Vec<(usize, f32)> = (0..n_group)
            .map(|g| {
                let mut v = sel_scores[g * gsz..(g + 1) * gsz].to_vec();
                v.sort_by(|a, b| b.total_cmp(a));
                (g, v.iter().take(2).sum())
            })
            .collect();
        gscores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut keep = vec![false; n_group];
        for &(g, _) in &gscores[..group_used] {
            keep[g] = true;
        }
        for (g, &ok) in keep.iter().enumerate() {
            if !ok {
                for s in &mut sel_scores[g * gsz..(g + 1) * gsz] {
                    *s = f32::NEG_INFINITY;
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..n_expert).collect();
    order.sort_by(|&a, &b| sel_scores[b].total_cmp(&sel_scores[a]).then_with(|| a.cmp(&b)));
    order.truncate(k);

    let tot: f32 = order.iter().map(|&i| probs[i]).sum::<f32>().max(6.103_515_6e-5);
    let denom = if norm_w { tot } else { 1.0 };
    order.into_iter().map(|i| (i as u16, probs[i] / denom * scale)).collect()
}

/// Reads a single routed expert's packed `[gate | up | down]` weights from host-mmap'd storage.
/// Prefers zero-syscall slice copies from `Weight::data` when mapped in-bounds, falling back to
/// `Weight::read` otherwise.
pub fn read_expert_bundle(
    desc: &DecoderExperts<'_>,
    handles: &mut Handles,
    expert: u16,
    layout: &ExpertLayout,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let idx = expert as usize;
    if idx >= desc.n_expert {
        return Err(format!("expert index {idx} out of range {}", desc.n_expert));
    }
    out.resize(layout.slot_bytes, 0);
    let gate_step = desc.gate.data.len() / desc.n_expert;
    let up_step = desc.up.data.len() / desc.n_expert;
    let down_step = desc.down.data.len() / desc.n_expert;
    let gate_at = idx.checked_mul(gate_step).ok_or("expert gate offset overflow")?;
    let up_at = idx.checked_mul(up_step).ok_or("expert up offset overflow")?;
    let down_at = idx.checked_mul(down_step).ok_or("expert down offset overflow")?;

    let copy_part = |w: &infer_core::graph::Weight<'_>, at: usize, dst: &mut [u8], h: &mut Handles, name: &str| -> Result<(), String> {
        if let Some(end) = at.checked_add(dst.len()) {
            if let Some(src) = w.data.get(at..end) {
                dst.copy_from_slice(src);
                return Ok(());
            }
        }
        let f = h.of(w);
        w.read(f, at, dst).map_err(|e| format!("read expert {idx} {name}: {e}"))
    };
    copy_part(&desc.gate, gate_at, &mut out[layout.gate_off..layout.gate_off + layout.gate_bytes], handles, "gate")?;
    copy_part(&desc.up, up_at, &mut out[layout.up_off..layout.up_off + layout.up_bytes], handles, "up")?;
    copy_part(&desc.down, down_at, &mut out[layout.down_off..layout.down_off + layout.down_bytes], handles, "down")?;
    Ok(())
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6f32 * (x + 0.044_715f32 * x * x * x)).tanh())
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Output of [`run_cold_experts_beside`]: weighted CPU miss sum, raw expert bundles for async
/// cache promotion, and the concurrent GPU closure result.
pub struct ColdExpertResult<R> {
    pub sum: Vec<f32>,
    pub bundles: Vec<(u16, Vec<u8>)>,
    pub gpu: R,
}

/// Reusable flat buffers for `run_cold_experts_beside_with`, eliminating ~32 heap allocations per layer.
#[derive(Default)]
pub struct ColdScratch {
    x_gate_q: Vec<u8>,
    x_up_q: Vec<u8>,
    gate_outs: Vec<f32>,
    up_outs: Vec<f32>,
    down_acts: Vec<u8>,
    down_outs: Vec<f32>,
    mid: Vec<f32>,
    pub sum: Vec<f32>,
}

/// Evaluates cold MoE experts on the CPU pool **in parallel** with `gpu_work()` (GPU cache hits
/// and always-on shared expert), reading **zero-copy straight from `Weight::data` mmap slices**
/// whenever in-bounds (falling back to `Weight::read` only when a slice is out of bounds).
#[allow(clippy::too_many_arguments)]
pub fn run_cold_experts_beside<R>(
    desc: &DecoderExperts<'_>,
    handles: &mut Handles,
    layout: &ExpertLayout,
    x_tok: &[f32],
    misses: &[(u16, f32)],
    gelu: bool,
    gpu_work: impl FnOnce() -> Result<R, String>,
) -> Result<ColdExpertResult<R>, String> {
    let mut scratch = ColdScratch::default();
    let gpu = run_cold_experts_beside_with(desc, handles, layout, x_tok, misses, gelu, &mut scratch, gpu_work)?;
    Ok(ColdExpertResult { sum: scratch.sum, bundles: Vec::new(), gpu })
}

/// Allocation-free hot-path variant of [`run_cold_experts_beside`] writing the weighted sum into `scratch.sum`.
#[allow(clippy::too_many_arguments)]
pub fn run_cold_experts_beside_with<R>(
    desc: &DecoderExperts<'_>,
    handles: &mut Handles,
    layout: &ExpertLayout,
    x_tok: &[f32],
    misses: &[(u16, f32)],
    gelu: bool,
    scratch: &mut ColdScratch,
    gpu_work: impl FnOnce() -> Result<R, String>,
) -> Result<R, String> {
    if misses.is_empty() {
        scratch.sum.clear();
        return gpu_work();
    }
    let m_cnt = misses.len();
    let embd = layout.embd;
    let rows = layout.expert_rows;
    let gate_step = desc.gate.data.len() / desc.n_expert;
    let up_step = desc.up.data.len() / desc.n_expert;
    let down_step = desc.down.data.len() / desc.n_expert;

    // Fast path: zero-copy mmap slices (no 1.35 MB `memcpy` or `Vec<u8>` alloc per cold miss!).
    let mut direct_slices: Vec<(&[u8], &[u8], &[u8])> = Vec::with_capacity(m_cnt);
    let mut all_mapped = true;
    for &(expert, _) in misses {
        let idx = expert as usize;
        if idx >= desc.n_expert {
            return Err(format!("expert index {idx} out of range {}", desc.n_expert));
        }
        let g = desc.gate.data.get(idx * gate_step..idx * gate_step + layout.gate_bytes);
        let u = desc.up.data.get(idx * up_step..idx * up_step + layout.up_bytes);
        let d = desc.down.data.get(idx * down_step..idx * down_step + layout.down_bytes);
        if let (Some(g), Some(u), Some(d)) = (g, u, d) {
            direct_slices.push((g, u, d));
        } else {
            all_mapped = false;
            break;
        }
    }

    let fallback_bundles: Vec<(u16, Vec<u8>)> = if all_mapped {
        Vec::new()
    } else {
        let mut bs = Vec::with_capacity(m_cnt);
        for &(expert, _) in misses {
            let mut buf = Vec::with_capacity(layout.slot_bytes);
            read_expert_bundle(desc, handles, expert, layout, &mut buf)?;
            bs.push((expert, buf));
        }
        bs
    };

    let cpu = Cpu::get();
    let pool = cpu::pool();
    let gate_fmt = act_format(layout.gate_ty);
    let up_fmt = act_format(layout.up_ty);
    let down_fmt = act_format(layout.down_ty);
    scratch.x_gate_q.resize(gate_fmt.row_bytes(embd), 0);
    quantize_act(gate_fmt, x_tok, &mut scratch.x_gate_q);
    let x_up_q: &[u8] = if up_fmt == gate_fmt {
        &scratch.x_gate_q
    } else {
        scratch.x_up_q.resize(up_fmt.row_bytes(embd), 0);
        quantize_act(up_fmt, x_tok, &mut scratch.x_up_q);
        &scratch.x_up_q
    };

    scratch.gate_outs.resize(m_cnt * rows, 0.0);
    scratch.up_outs.resize(m_cnt * rows, 0.0);
    let mut list: Vec<Product<'_>> = Vec::with_capacity(m_cnt * 2);
    let g_chunks = scratch.gate_outs.chunks_exact_mut(rows);
    let u_chunks = scratch.up_outs.chunks_exact_mut(rows);
    if all_mapped {
        for (&(g_w, u_w, _), (g_out, u_out)) in direct_slices.iter().zip(g_chunks.zip(u_chunks)) {
            list.push(Product { ty: layout.gate_ty, cols: embd, weights: g_w, act: &scratch.x_gate_q, out: g_out });
            list.push(Product { ty: layout.up_ty, cols: embd, weights: u_w, act: x_up_q, out: u_out });
        }
    } else {
        for ((_, buf), (g_out, u_out)) in fallback_bundles.iter().zip(g_chunks.zip(u_chunks)) {
            list.push(Product {
                ty: layout.gate_ty,
                cols: embd,
                weights: &buf[layout.gate_off..layout.gate_off + layout.gate_bytes],
                act: &scratch.x_gate_q,
                out: g_out,
            });
            list.push(Product {
                ty: layout.up_ty,
                cols: embd,
                weights: &buf[layout.up_off..layout.up_off + layout.up_bytes],
                act: x_up_q,
                out: u_out,
            });
        }
    }
    let gpu_res = products_beside(cpu, pool, list, gpu_work)?;

    let act_stride = down_fmt.row_bytes(rows);
    scratch.down_acts.resize(m_cnt * act_stride, 0);
    scratch.mid.resize(rows, 0.0);
    for e in 0..m_cnt {
        let g_out = &scratch.gate_outs[e * rows..(e + 1) * rows];
        let u_out = &scratch.up_outs[e * rows..(e + 1) * rows];
        for ((m, &g), &u) in scratch.mid.iter_mut().zip(g_out.iter()).zip(u_out.iter()) {
            *m = (if gelu { gelu_tanh(g) } else { silu(g) }) * u;
        }
        quantize_act(down_fmt, &scratch.mid, &mut scratch.down_acts[e * act_stride..(e + 1) * act_stride]);
    }

    scratch.down_outs.resize(m_cnt * embd, 0.0);
    let mut down_list: Vec<Product<'_>> = Vec::with_capacity(m_cnt);
    let d_acts = scratch.down_acts.chunks_exact(act_stride);
    let d_chunks = scratch.down_outs.chunks_exact_mut(embd);
    if all_mapped {
        for (&(_, _, d_w), (act, d_out)) in direct_slices.iter().zip(d_acts.zip(d_chunks)) {
            down_list.push(Product { ty: layout.down_ty, cols: rows, weights: d_w, act, out: d_out });
        }
    } else {
        for ((_, buf), (act, d_out)) in fallback_bundles.iter().zip(d_acts.zip(d_chunks)) {
            down_list.push(Product {
                ty: layout.down_ty,
                cols: rows,
                weights: &buf[layout.down_off..layout.down_off + layout.down_bytes],
                act,
                out: d_out,
            });
        }
    }
    products(cpu, pool, down_list);

    scratch.sum.clear();
    scratch.sum.resize(embd, 0.0);
    for (e, &(_, w)) in misses.iter().enumerate() {
        let d_out = &scratch.down_outs[e * embd..(e + 1) * embd];
        for (a, &v) in scratch.sum.iter_mut().zip(d_out.iter()) {
            *a += w * v;
        }
    }
    Ok(gpu_res)
}

/// Reusable flat buffers for [`run_cold_batch_dedup_with`], eliminating ~20 heap allocations per layer.
#[derive(Default)]
pub struct BatchColdScratch {
    flat_pairs: Vec<(u16, usize, f32)>,
    unique_experts: Vec<u16>,
    exp_offsets: Vec<usize>,
    tok_pairs: Vec<(usize, f32)>,
    x_gate_q: Vec<u8>,
    x_up_q: Vec<u8>,
    gate_outs: Vec<f32>,
    up_outs: Vec<f32>,
    down_acts: Vec<u8>,
    down_outs: Vec<f32>,
    mid: Vec<f32>,
    meta: Vec<(usize, f32, usize)>,
}

/// Evaluates a small batch of `n` tokens (`n = 2..=4`, e.g. MTP speculative verify) on the CPU
/// pool using zero-copy mmap slices, **grouping assignments by unique expert ID** so overlapping
/// experts between tokens are read from DRAM **once** (L2 serves repeat tokens).
/// Writes the weighted routed sum for each token into `out` (`n * embd`), **excluding `shared`**.
#[allow(clippy::too_many_arguments)]
pub fn run_cold_batch_dedup(
    desc: &DecoderExperts<'_>,
    handles: &mut Handles,
    layout: &ExpertLayout,
    x_batch: &[f32],
    picked_per_tok: &[Vec<(u16, f32)>],
    gelu: bool,
    out: &mut [f32],
) -> Result<(), String> {
    let mut scratch = BatchColdScratch::default();
    run_cold_batch_dedup_with(desc, handles, layout, x_batch, picked_per_tok, gelu, out, &mut scratch, || Ok(()))
}

/// Allocation-free hot-path variant of [`run_cold_batch_dedup`] that also runs `gpu_work()`
/// (e.g. GPU `shared` expert) **in parallel** with the CPU `gate`/`up` pass via `products_beside`.
#[allow(clippy::too_many_arguments)]
pub fn run_cold_batch_dedup_with<R>(
    desc: &DecoderExperts<'_>,
    handles: &mut Handles,
    layout: &ExpertLayout,
    x_batch: &[f32],
    picked_per_tok: &[Vec<(u16, f32)>],
    gelu: bool,
    out: &mut [f32],
    scratch: &mut BatchColdScratch,
    gpu_work: impl FnOnce() -> Result<R, String>,
) -> Result<R, String> {
    let n = picked_per_tok.len();
    let embd = layout.embd;
    let rows = layout.expert_rows;
    out.fill(0.0);
    if n == 0 {
        return gpu_work();
    }
    let gate_step = desc.gate.data.len() / desc.n_expert;
    let up_step = desc.up.data.len() / desc.n_expert;
    let down_step = desc.down.data.len() / desc.n_expert;

    // Group `(tok, weight)` by unique expert ID in ascending order for DRAM locality.
    scratch.flat_pairs.clear();
    for (t, list) in picked_per_tok.iter().enumerate() {
        for &(e, w) in list {
            scratch.flat_pairs.push((e, t, w));
        }
    }
    if scratch.flat_pairs.is_empty() {
        return gpu_work();
    }
    scratch.flat_pairs.sort_unstable_by_key(|&(e, _, _)| e);
    scratch.unique_experts.clear();
    scratch.exp_offsets.clear();
    scratch.tok_pairs.clear();
    scratch.exp_offsets.push(0);
    for &(e, t, w) in &scratch.flat_pairs {
        if scratch.unique_experts.last() != Some(&e) {
            if !scratch.unique_experts.is_empty() {
                scratch.exp_offsets.push(scratch.tok_pairs.len());
            }
            scratch.unique_experts.push(e);
        }
        scratch.tok_pairs.push((t, w));
    }
    scratch.exp_offsets.push(scratch.tok_pairs.len());
    let n_uniq = scratch.unique_experts.len();
    let total_pairs = scratch.tok_pairs.len();

    let mut direct_slices: Vec<(&[u8], &[u8], &[u8])> = Vec::with_capacity(n_uniq);
    let mut all_mapped = true;
    for &expert in &scratch.unique_experts {
        let idx = expert as usize;
        if idx >= desc.n_expert {
            return Err(format!("expert index {idx} out of range {}", desc.n_expert));
        }
        let g = desc.gate.data.get(idx * gate_step..idx * gate_step + layout.gate_bytes);
        let u = desc.up.data.get(idx * up_step..idx * up_step + layout.up_bytes);
        let d = desc.down.data.get(idx * down_step..idx * down_step + layout.down_bytes);
        if let (Some(g), Some(u), Some(d)) = (g, u, d) {
            direct_slices.push((g, u, d));
        } else {
            all_mapped = false;
            break;
        }
    }
    let fallback_bundles: Vec<(u16, Vec<u8>)> = if all_mapped {
        Vec::new()
    } else {
        let mut bs = Vec::with_capacity(n_uniq);
        for &expert in &scratch.unique_experts {
            let mut buf = Vec::with_capacity(layout.slot_bytes);
            read_expert_bundle(desc, handles, expert, layout, &mut buf)?;
            bs.push((expert, buf));
        }
        bs
    };

    let cpu = Cpu::get();
    let pool = cpu::pool();
    let gate_fmt = act_format(layout.gate_ty);
    let up_fmt = act_format(layout.up_ty);
    let down_fmt = act_format(layout.down_ty);
    let g_stride = gate_fmt.row_bytes(embd);
    let u_stride = up_fmt.row_bytes(embd);
    let d_stride = down_fmt.row_bytes(rows);
    scratch.x_gate_q.resize(n * g_stride, 0);
    if up_fmt != gate_fmt {
        scratch.x_up_q.resize(n * u_stride, 0);
    }
    for t in 0..n {
        let xt = &x_batch[t * embd..(t + 1) * embd];
        quantize_act(gate_fmt, xt, &mut scratch.x_gate_q[t * g_stride..(t + 1) * g_stride]);
        if up_fmt != gate_fmt {
            quantize_act(up_fmt, xt, &mut scratch.x_up_q[t * u_stride..(t + 1) * u_stride]);
        }
    }

    scratch.gate_outs.resize(total_pairs * rows, 0.0);
    scratch.up_outs.resize(total_pairs * rows, 0.0);
    scratch.meta.clear();
    let mut list: Vec<Product<'_>> = Vec::with_capacity(total_pairs * 2);
    let mut g_chunks = scratch.gate_outs.chunks_exact_mut(rows);
    let mut u_chunks = scratch.up_outs.chunks_exact_mut(rows);
    for ei in 0..n_uniq {
        let (g_w, u_w) = if all_mapped {
            (direct_slices[ei].0, direct_slices[ei].1)
        } else {
            let b = &fallback_bundles[ei].1;
            (&b[layout.gate_off..layout.gate_off + layout.gate_bytes], &b[layout.up_off..layout.up_off + layout.up_bytes])
        };
        let start = scratch.exp_offsets[ei];
        let end = scratch.exp_offsets[ei + 1];
        for &(t, w) in &scratch.tok_pairs[start..end] {
            let g_out = g_chunks.next().unwrap();
            let u_out = u_chunks.next().unwrap();
            let xg = &scratch.x_gate_q[t * g_stride..(t + 1) * g_stride];
            let xu = if up_fmt == gate_fmt { xg } else { &scratch.x_up_q[t * u_stride..(t + 1) * u_stride] };
            list.push(Product { ty: layout.gate_ty, cols: embd, weights: g_w, act: xg, out: g_out });
            list.push(Product { ty: layout.up_ty, cols: embd, weights: u_w, act: xu, out: u_out });
            scratch.meta.push((t, w, ei));
        }
    }
    let gpu_res = products_beside(cpu, pool, list, gpu_work)?;

    scratch.down_acts.resize(total_pairs * d_stride, 0);
    scratch.mid.resize(rows, 0.0);
    for p in 0..total_pairs {
        let g_out = &scratch.gate_outs[p * rows..(p + 1) * rows];
        let u_out = &scratch.up_outs[p * rows..(p + 1) * rows];
        for ((m, &g), &u) in scratch.mid.iter_mut().zip(g_out.iter()).zip(u_out.iter()) {
            *m = (if gelu { gelu_tanh(g) } else { silu(g) }) * u;
        }
        quantize_act(down_fmt, &scratch.mid, &mut scratch.down_acts[p * d_stride..(p + 1) * d_stride]);
    }

    scratch.down_outs.resize(total_pairs * embd, 0.0);
    let mut down_list: Vec<Product<'_>> = Vec::with_capacity(total_pairs);
    for (p, (d_act, d_out)) in scratch.down_acts.chunks_exact(d_stride).zip(scratch.down_outs.chunks_exact_mut(embd)).enumerate() {
        let ei = scratch.meta[p].2;
        let d_w = if all_mapped {
            direct_slices[ei].2
        } else {
            let b = &fallback_bundles[ei].1;
            &b[layout.down_off..layout.down_off + layout.down_bytes]
        };
        down_list.push(Product { ty: layout.down_ty, cols: rows, weights: d_w, act: d_act, out: d_out });
    }
    products(cpu, pool, down_list);

    for (p, &(t, w, _)) in scratch.meta.iter().enumerate() {
        let d_out = &scratch.down_outs[p * embd..(p + 1) * embd];
        for (a, &v) in out[t * embd..(t + 1) * embd].iter_mut().zip(d_out.iter()) {
            *a += w * v;
        }
    }
    Ok(gpu_res)
}

/// Computes `(conv_mem_bytes, state_bytes)` for one DeltaNet layer.
pub fn delta_state_bytes(kernel: usize, value_heads: usize, key_heads: usize, head_dim: usize) -> Option<(usize, usize)> {
    let channels = (2usize.checked_mul(key_heads)?).checked_add(value_heads)?.checked_mul(head_dim)?;
    let conv_bytes = kernel.saturating_sub(1).checked_mul(channels)?.checked_mul(4)?;
    let state_bytes = value_heads.checked_mul(head_dim)?.checked_mul(head_dim)?.checked_mul(4)?;
    Some((conv_bytes, state_bytes))
}

/// Computes rolling dilated n-gram convolution memory size in bytes.
pub fn ngram_conv_bytes(kernel: usize, apart: usize, wide_channels: usize) -> Option<usize> {
    kernel.saturating_sub(1).checked_mul(apart)?.checked_mul(wide_channels)?.checked_mul(4)
}

/// Computes `sigmoid(dot(x_norm, gate_s))` used by `DecoderShared::gate_s`.
pub fn sigmoid_dot_gate(x_norm: &[f32], gate_s: &[f32]) -> f32 {
    let dot: f32 = x_norm.iter().zip(gate_s.iter()).map(|(&a, &b)| a * b).sum();
    1.0 / (1.0 + (-dot).exp())
}

/// Builds a dense `u32` block mask (length `n_blocks`) where `1` attends to block `b` and `0` skips it.
/// Always marks the trailing partial block `pos / block_size` as attended so causal self-attention is non-empty.
pub fn build_sparse_block_mask(scores: &[f32], block_size: usize, keep: usize, pos: usize) -> Vec<u32> {
    if block_size == 0 {
        return Vec::new();
    }
    let n_blocks = scores.len();
    let mut mask = vec![0u32; n_blocks];
    if n_blocks == 0 {
        return mask;
    }
    let last_blk = (pos / block_size).min(n_blocks - 1);
    let mut order: Vec<usize> = (0..n_blocks).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
    for &b in order.iter().take(keep.min(n_blocks)) {
        mask[b] = 1;
    }
    mask[last_blk] = 1;
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_cache_slots_respects_budget_and_flags() {
        let slot = 1_200_000usize; // ~1.18 MB Qwen4 expert
                                   // Disabled or zero slot bytes always return 0.
        assert_eq!(compute_moe_cache_slots(8 << 30, 2 << 30, 256 << 20, slot, None, true), 0);
        assert_eq!(compute_moe_cache_slots(8 << 30, 2 << 30, 256 << 20, 0, None, false), 0);
        assert_eq!(compute_moe_cache_slots(8 << 30, 2 << 30, 256 << 20, slot, Some("0"), false), 0);

        // 8 GiB budget - 2 GiB dense - 256 MiB session - 256 MiB reserve = ~5.5 GiB -> capped to ~4.25 GiB.
        let slots = compute_moe_cache_slots(8 << 30, 2 << 30, 256 << 20, slot, None, false);
        assert!(slots > 3500 && slots < 3900, "got {slots} slots");

        // Tight 6.4 GiB budget (typical free VRAM on 8 GB RTX 4070 with desktop overhead): ~3,200+ slots.
        let tight = compute_moe_cache_slots(6443 << 20, 2050 << 20, 128 << 20, slot, None, false);
        assert!(tight > 3000 && tight < 3600, "got {tight} slots");

        // Explicit override clamped to available budget.
        let ov = compute_moe_cache_slots(6443 << 20, 2050 << 20, 128 << 20, slot, Some("512"), false);
        let stride = align_up(slot, ALIGN).unwrap();
        assert_eq!(ov, (512 << 20) / stride);
    }

    #[test]
    fn top_k_routing_softmax_sigmoid_bias_and_groups() {
        // Softmax + norm + scale.
        let logits = [0.0f32, 2.0, 1.0, -1.0];
        let out = select_top_k_experts(&logits, 4, 2, false, None, true, 1.5, 0, 0);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].0, 1);
        assert_eq!(out[1].0, 2);
        let sum: f32 = out.iter().map(|&(_, w)| w).sum();
        assert!((sum - 1.5).abs() < 1e-5);

        // Sigmoid + bias changes selection order while weighting by unbiased sigmoid.
        let bias = [5.0f32, 0.0, 0.0, 0.0];
        let out_b = select_top_k_experts(&logits, 4, 2, true, Some(&bias), false, 1.0, 0, 0);
        assert_eq!(out_b[0].0, 0);
        assert!((out_b[0].1 - 0.5).abs() < 1e-6);

        // Group top-k uses sum of top-2 scores per group (matching `infer-core/src/model.rs`):
        // softmax([3.0, 2.9, 3.2, 0.1]): group 0 sum (e^3.0+e^2.9) > group 1 sum (e^3.2+e^0.1)
        // so group 0 MUST win even though expert 2 (3.2) has the single highest logit!
        let out_g = select_top_k_experts(&[3.0, 2.9, 3.2, 0.1], 4, 2, false, None, false, 1.0, 2, 1);
        assert_eq!(out_g[0].0, 0);
        assert_eq!(out_g[1].0, 1);
    }

    #[test]
    fn delta_state_bytes_and_shared_gate_scaling() {
        let (conv_b, state_b) = delta_state_bytes(4, 16, 8, 128).unwrap();
        assert_eq!(conv_b, 3 * (2 * 8 + 16) * 128 * 4);
        assert_eq!(state_b, 16 * 128 * 128 * 4);
        assert_eq!(ngram_conv_bytes(4, 8, 4 * 2048).unwrap(), 3 * 8 * 8192 * 4);
        let s = sigmoid_dot_gate(&[1.0, -1.0], &[1.0, -1.0]);
        let expected = 1.0 / (1.0 + (-2.0f32).exp());
        assert!((s - expected).abs() < 1e-6);
    }

    #[test]
    fn partial_hit_miss_split_and_slru_promotion() {
        let mut table = super::super::moe_cache::SlotTable::new(3 * 512, 512, 16).unwrap();
        let k0 = super::super::moe_cache::ExpertKey::new(0, 0);
        let k1 = super::super::moe_cache::ExpertKey::new(0, 1);
        let k2 = super::super::moe_cache::ExpertKey::new(0, 2);
        let k3 = super::super::moe_cache::ExpertKey::new(0, 3);
        table.allocate(k0, 256, false).unwrap();
        table.allocate(k1, 256, false).unwrap();
        // Partial hit: [0, 1] hit, [2, 3] miss.
        let (hits, misses) = table.partition(0x2000, 0, &[0, 2, 1, 3]);
        assert_eq!(hits.len(), 2);
        assert_eq!(misses, vec![2, 3]);
        // Simulate async SLRU promotion of misses without crashing when cache fills up.
        assert!(table.allocate(k2, 256, true).is_some());
        table.mark_all_ready();
        assert!(table.allocate(k3, 256, true).is_some());
        table.mark_all_ready();
        assert_eq!(table.len(), 3);
        assert_eq!(table.stats().2, 1); // 1 eviction
        assert!(table.get(k3).is_some());
    }
}
