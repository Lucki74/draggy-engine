//! Memory of the GPU and the copies into it.

use super::{capability, err, Gpu, Recording};
use ash::vk;
use std::sync::Arc;

const MAPPED: vk::MemoryPropertyFlags =
    vk::MemoryPropertyFlags::from_raw(vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw() | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw());
pub(super) const MAPPED_CARD: vk::MemoryPropertyFlags =
    vk::MemoryPropertyFlags::from_raw(MAPPED.as_raw() | vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw());

/// Where a buffer lives and who touches it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Place {
    /// Only the GPU reads and writes it.
    Device,
    /// Card memory the CPU fills once, through a mapping when the card allows it.
    Upload,
    /// What the CPU writes for each token: CPU memory, or mapped card memory with `Traits::card_inputs`.
    Input,
    /// CPU memory with a cached mapping, for the logits.
    Host,
}

impl Gpu {
    pub fn buffer(self: &Arc<Self>, size: u64, place: Place) -> Result<Arc<Buffer>, String> {
        use vk::MemoryPropertyFlags as F;
        let size = size.max(16);
        let want = match place {
            Place::Upload if self.traits.mapped => MAPPED_CARD,
            Place::Input if self.traits.card_inputs => MAPPED_CARD,
            Place::Device | Place::Upload => F::DEVICE_LOCAL,
            Place::Input | Place::Host => F::HOST_CACHED | MAPPED,
        };
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let mut flags = vk::MemoryAllocateFlagsInfo::default();
        if self.capabilities.contains(&capability::ADDRESSES) {
            // Kernels with this capability turn any buffer they are given into pointers.
            usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
            flags = flags.flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        }
        let info = vk::BufferCreateInfo::default().size(size).usage(usage);
        // SAFETY: a valid create info; the handles go straight into `out`, whose drop frees them on every path.
        let buf = unsafe { self.dev.create_buffer(&info, None) }.map_err(|e| err("buffer", e))?;
        let mut out = Buffer { gpu: self.clone(), buf, mem: vk::DeviceMemory::null(), map: std::ptr::null_mut(), size, local: 0 };
        // SAFETY: `buf` was just created by this device.
        let req = unsafe { self.dev.get_buffer_memory_requirements(buf) };
        let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
        let heap = |i: usize| self.memory.memory_heaps[types[i].heap_index as usize].size;
        let ty = (0..types.len())
            .filter(|i| req.memory_type_bits >> i & 1 == 1 && types[*i].property_flags.contains(want) && heap(*i) >= req.size)
            .max_by_key(|i| (heap(*i), std::cmp::Reverse(*i)))
            .ok_or_else(|| format!("{} has no memory of the right kind for {} MiB", self.name(), req.size >> 20))?;
        let alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty as u32).push_next(&mut flags);
        // SAFETY: size and type come from the requirements of `buf`, which has no memory yet. The mapping covers
        // the whole allocation and lives until the memory is freed.
        unsafe {
            out.mem = self.dev.allocate_memory(&alloc, None).map_err(|e| err(&format!("{} MiB of GPU memory", req.size >> 20), e))?;
            if types[ty].property_flags.contains(F::DEVICE_LOCAL) {
                out.local = req.size;
                infer_core::hardware::device_took(out.local);
            }
            self.dev.bind_buffer_memory(buf, out.mem, 0).map_err(|e| err("buffer memory", e))?;
            if want.contains(MAPPED) {
                let p = self.dev.map_memory(out.mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(|e| err("mapping", e))?;
                out.map = p.cast();
            }
        }
        Ok(Arc::new(out))
    }

    /// Copies `data` to `off` bytes into `to`, part of an `Upload` buffer.
    pub fn upload(self: &Arc<Self>, to: &Slice, off: u64, data: &[u8]) -> Result<(), String> {
        let len = data.len() as u64;
        assert!(off + len <= to.len, "upload outside its slice");
        let (buf, dst_offset) = (&to.buf, to.off + off);
        if !buf.map.is_null() {
            buf.write(dst_offset, data);
            return Ok(());
        }
        let host = self.buffer(len, Place::Host)?;
        host.write(0, data);
        self.fetch(&host, to, off, len)
    }

    /// Lets the card copy the first `len` bytes of `from` to `off` bytes into `to`.
    pub fn fetch(self: &Arc<Self>, from: &Buffer, to: &Slice, off: u64, len: u64) -> Result<(), String> {
        assert!(len <= from.size && off + len <= to.len, "copy outside a buffer");
        let region = [vk::BufferCopy { src_offset: 0, dst_offset: to.off + off, size: len }];
        // SAFETY: both buffers belong to this device, hold the region, have transfer usage like every buffer
        // and outlive the run, which waits for the GPU.
        self.transfer(|d, cmd| unsafe { d.cmd_copy_buffer(cmd, from.buf, to.buf.buf, &region) })
    }

    /// Fills whole buffers with zeros.
    pub fn clear(self: &Arc<Self>, bufs: &[&Arc<Buffer>]) -> Result<(), String> {
        self.transfer(|d, cmd| {
            for b in bufs {
                // SAFETY: the buffer belongs to this device, has transfer usage like every buffer and outlives the
                // run, which waits for the GPU.
                unsafe { d.cmd_fill_buffer(cmd, b.buf, 0, vk::WHOLE_SIZE, 0) };
            }
        })
    }

    /// Copies the whole of `from`, which is as large as `to`, once every run before is over.
    pub fn copy(self: &Arc<Self>, from: &Arc<Buffer>, to: &Arc<Buffer>) -> Result<(), String> {
        assert!(from.size == to.size && !Arc::ptr_eq(from, to), "bad copy");
        self.transfer(|d, cmd| {
            let written = vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE;
            let next = vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE;
            let b = [vk::MemoryBarrier::default().src_access_mask(written).dst_access_mask(next)];
            let before = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
            let region = [vk::BufferCopy { src_offset: 0, dst_offset: 0, size: from.size }];
            // SAFETY: both buffers belong to this device, have transfer usage like every buffer and outlive the run, which
            // waits for the GPU. The region is all of both, and they are not the same.
            unsafe {
                d.cmd_pipeline_barrier(cmd, before, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &b, &[], &[]);
                d.cmd_copy_buffer(cmd, from.buf, to.buf, &region);
            }
        })
    }

    /// Runs the transfers `write` records and waits for them.
    fn transfer(self: &Arc<Self>, write: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<(), String> {
        let mut once = Recording::new(self)?;
        let e = |e| err("copy to the card", e);
        // SAFETY: nothing was submitted yet.
        unsafe { once.commands(1) }.map_err(e)?;
        let (d, cmd) = (&self.dev, once.cmds[0]);
        let b = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        let (from, to) = (vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER);
        // SAFETY: the command buffer is new and only used here.
        unsafe { d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()) }.map_err(e)?;
        write(d, cmd);
        // SAFETY: as above; it is recording since the call before.
        unsafe {
            d.cmd_pipeline_barrier(cmd, from, to, vk::DependencyFlags::empty(), &b, &[], &[]);
            d.end_command_buffer(cmd).map_err(e)?;
        }
        once.run()
    }
}

pub struct Buffer {
    gpu: Arc<Gpu>,
    pub(super) buf: vk::Buffer,
    mem: vk::DeviceMemory,
    /// Start of the mapping, or null for memory the CPU does not see.
    pub(super) map: *mut u8,
    pub size: u64,
    /// The bytes of it that are in the device's own memory.
    local: u64,
}

// SAFETY: the handles are plain ids and the mapping stays valid for the life of the buffer. Reads and writes
// through it only copy bytes, and callers wait for the GPU before touching a buffer it uses.
unsafe impl Send for Buffer {}
// SAFETY: as above. Several threads may write to one buffer at the same time, as when a model loads, but never to the
// same bytes: a writer only gets a part of the buffer that nobody else writes or reads until all of them are done.
// `Packer::place` gives every weight its own slice, and `copy_weights` gives every piece of one to a single thread.
unsafe impl Sync for Buffer {}

/// Copies to the card in pieces, each made in a small block that stays in the CPU's cache.
pub struct Uploader<'a> {
    gpu: &'a Arc<Gpu>,
    block: Vec<u8>,
    /// Holds a piece for the card to fetch when the CPU can't write to its memory.
    staging: Option<Arc<Buffer>>,
}

impl<'a> Uploader<'a> {
    pub fn new(gpu: &'a Arc<Gpu>) -> Uploader<'a> {
        Uploader { gpu, block: vec![0; 256 << 10], staging: None }
    }

    /// Fills `len` bytes from `off` within `to`, part of an `Upload` buffer. `fill` gets a block and where in the piece
    /// it lies.
    pub fn copy(&mut self, to: &Slice, off: u64, len: usize, fill: impl Fn(usize, &mut [u8]) -> Result<(), String>) -> Result<(), String> {
        assert!(off + len as u64 <= to.len, "upload outside its slice");
        let direct = !to.buf.map.is_null();
        if !direct && self.staging.as_ref().map_or(0, |b| b.size) < len as u64 {
            self.staging = Some(self.gpu.buffer(len as u64, Place::Host)?);
        }
        let (buf, base) = match &self.staging {
            Some(b) if !direct => (b, 0),
            _ => (&to.buf, to.off + off),
        };
        for at in (0..len).step_by(self.block.len()) {
            let n = self.block.len().min(len - at);
            fill(at, &mut self.block[..n])?;
            buf.write(base + at as u64, &self.block[..n]);
        }
        match direct {
            true => Ok(()),
            false => self.gpu.fetch(buf, to, off, len as u64),
        }
    }
}

/// Floats that only the CPU writes, in place, and that kernels read.
pub struct Input(Arc<Buffer>);

impl Input {
    pub fn new(gpu: &Arc<Gpu>, n: usize) -> Result<Input, String> {
        Ok(Input(gpu.buffer(n as u64 * 4, Place::Input)?))
    }

    /// For kernels to read. A run must have ended before the next `floats`.
    pub fn all(&self) -> Slice {
        self.0.all()
    }

    pub fn floats(&mut self, n: usize) -> &mut [f32] {
        assert!(!self.0.map.is_null() && n as u64 * 4 <= self.0.size, "write outside a mapped buffer");
        // SAFETY: the mapping lives as long as the buffer, is aligned to at least 64 bytes as the spec requires, and
        // every bit pattern is a valid f32. `&mut self` keeps other slices of it out, as nothing else here writes it.
        unsafe { std::slice::from_raw_parts_mut(self.0.map.cast(), n) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: recordings keep their buffers alive and wait for the GPU, so nothing uses this one any more.
        // Destroying null handles is allowed, and freeing memory unmaps it.
        unsafe {
            self.gpu.dev.destroy_buffer(self.buf, None);
            self.gpu.dev.free_memory(self.mem, None);
        }
        infer_core::hardware::device_gave(self.local);
    }
}

impl Buffer {
    pub fn write(&self, off: u64, data: &[u8]) {
        assert!(!self.map.is_null() && off + data.len() as u64 <= self.size, "write outside a mapped buffer");
        // SAFETY: the range is inside the mapping by the check above and cannot overlap a Rust slice.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.map.add(off as usize), data.len()) }
    }

    pub fn write_f32(&self, off: u64, data: &[f32]) {
        // SAFETY: any f32 is four initialized bytes, and u8 has no alignment needs.
        self.write(off, unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data)) });
    }

    /// Appends `n` floats from the start of the buffer to `out`.
    pub fn read_f32(&self, n: usize, out: &mut Vec<f32>) {
        assert!(!self.map.is_null() && n as u64 * 4 <= self.size, "read outside a mapped buffer");
        out.reserve(n);
        // SAFETY: source and reserved space both hold `n` floats, the mapping is aligned to at least 64 bytes as the
        // spec requires, and every bit pattern is a valid f32, so the new elements are initialized.
        unsafe {
            std::ptr::copy_nonoverlapping(self.map.cast::<f32>(), out.as_mut_ptr().add(out.len()), n);
            out.set_len(out.len() + n);
        }
    }

    pub fn all(self: &Arc<Self>) -> Slice {
        self.at(0, self.size)
    }

    pub fn at(self: &Arc<Self>, off: u64, len: u64) -> Slice {
        Slice { buf: self.clone(), off, len }
    }
}

/// A byte range of a buffer.
#[derive(Clone)]
pub struct Slice {
    pub(super) buf: Arc<Buffer>,
    pub(super) off: u64,
    pub(super) len: u64,
}

impl Slice {
    pub fn buffer(&self) -> Arc<Buffer> {
        self.buf.clone()
    }

    /// `len` bytes from `off` within this slice.
    pub fn part(&self, off: u64, len: u64) -> Slice {
        assert!(off + len <= self.len, "part outside its slice");
        Slice { buf: self.buf.clone(), off: self.off + off, len }
    }

    pub(super) fn overlaps(&self, o: &Slice) -> bool {
        self.buf.buf == o.buf.buf && self.off < o.off + o.len && o.off < self.off + self.len
    }
}
