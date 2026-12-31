//! Vulkan matmul backend. WGSL kernels read the quantized weights in place and multiply
//! them by f32 activations. Everything the device cannot take stays on the CPU.

#[cfg(not(target_os = "macos"))]
pub mod graph;
mod kernels;

use infer_core::accel::{Accel, Product};
use infer_core::hardware::DeviceHeld;
use infer_core::quant::GgmlType;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Vulkan everywhere except macOS, where the same kernels run through Metal.
#[cfg(target_os = "macos")]
const BACKENDS: wgpu::Backends = wgpu::Backends::METAL;
#[cfg(not(target_os = "macos"))]
const BACKENDS: wgpu::Backends = wgpu::Backends::VULKAN;

/// Most bytes of activations or results in a batch.
const CHUNK_BYTES: u64 = 64 << 20;
/// Most multiplications in a batch, so that a slow card isn't reset for being busy too long.
const CHUNK_WORK: u64 = 1 << 32;
/// Elements that a workgroup of the kernels computes.
const LANES: usize = 64;
/// Bytes of the parameters of a dispatch, and the distance between those of two.
const PARAM_BYTES: u64 = 32;
const PARAM_STRIDE: u64 = 256;
/// Most dispatches in a batch.
const DISPATCHES: usize = 64;

struct Tensor {
    buf: wgpu::Buffer,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
}

/// One dispatch: rows `row0..row0 + rows` of a tensor times `n` activations of a product.
struct Piece {
    product: usize,
    t: usize,
    row0: usize,
    rows: usize,
    cols: usize,
    n: usize,
    /// The first of its activations in the product.
    from: usize,
    /// Where its activations and results start in the scratch buffers, in numbers.
    x: u64,
    y: u64,
}

/// Dispatches that go to the device together.
#[derive(Default)]
struct Batch<'a> {
    pieces: Vec<Piece>,
    /// Activations and where they start. Products that share them, such as queries and keys, find them here.
    inputs: Vec<(&'a [f32], u64)>,
    x: u64,
    y: u64,
    work: u64,
    /// Products whose last piece is in this batch.
    whole: Vec<usize>,
}

impl<'a> Batch<'a> {
    fn known(&self, x: &[f32]) -> Option<u64> {
        self.inputs.iter().find(|(o, _)| std::ptr::eq(*o, x)).map(|(_, at)| *at)
    }

    /// Whether the batch has room for `y` more results that take `work` multiplications. `cap` numbers fit into a buffer.
    fn fits(&self, x: &[f32], y: usize, work: usize, cap: u64) -> bool {
        let more = if self.known(x).is_some() { 0 } else { x.len() as u64 };
        self.pieces.len() < DISPATCHES && self.x + more <= cap && self.y + y as u64 <= cap && self.work + work as u64 <= CHUNK_WORK
    }

    fn add(&mut self, mut p: Piece, x: &'a [f32]) {
        p.x = self.known(x).unwrap_or_else(|| {
            self.inputs.push((x, self.x));
            self.x += x.len() as u64;
            self.x - x.len() as u64
        });
        p.y = self.y;
        self.y += (p.rows * p.n) as u64;
        self.work += (p.rows * p.cols * p.n) as u64;
        self.pieces.push(p);
    }
}

struct Scratch {
    x: wgpu::Buffer,
    y: wgpu::Buffer,
    read: wgpu::Buffer,
    cap_x: u64,
    cap_y: u64,
}

#[derive(Default)]
struct State {
    tensors: Vec<Tensor>,
    pipes: HashMap<GgmlType, Arc<wgpu::ComputePipeline>>,
    lut: Option<wgpu::Buffer>,
    scratch: Option<Scratch>,
    /// The buffers of a product, for each tensor used since the scratch buffers were made.
    binds: HashMap<usize, wgpu::BindGroup>,
    used: u64,
    /// Weights, the lookup table and the scratch buffers that stay on the device.
    held: DeviceHeld,
}

pub struct Vulkan {
    dev: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
    max_bind: u64,
    budget: u64,
    lost: Arc<AtomicBool>,
    ubuf: wgpu::Buffer,
    /// Layouts of the kernels without and with the lookup table.
    layouts: [wgpu::BindGroupLayout; 2],
    state: Mutex<State>,
}

/// Names of the Vulkan adapters, in the order `open` indexes them.
pub fn list() -> Vec<String> {
    adapters().iter().map(describe).collect()
}

fn adapters() -> Vec<wgpu::Adapter> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = BACKENDS;
    pollster::block_on(wgpu::Instance::new(desc).enumerate_adapters(BACKENDS))
}

fn describe(a: &wgpu::Adapter) -> String {
    let i = a.get_info();
    format!("{} ({:?}, {})", i.name, i.device_type, if cfg!(target_os = "macos") { "metal" } else { "vulkan" })
}

/// The adapter `open` takes when none is named: the first discrete GPU, else the first other one. A driver that computes
/// on the processor, such as lavapipe, is far slower than the CPU backend, so "auto" never takes one.
fn pick(kinds: &[wgpu::DeviceType], auto: bool) -> Option<usize> {
    let at = |fits: fn(wgpu::DeviceType) -> bool| kinds.iter().position(|k| fits(*k));
    at(|k| k == wgpu::DeviceType::DiscreteGpu)
        .or_else(|| at(|k| k != wgpu::DeviceType::Cpu))
        .or_else(|| (!auto && !kinds.is_empty()).then_some(0))
}

/// `sel` is an adapter index, "auto" (a real GPU or nothing) or empty (a GPU if there is one, else whatever there is).
pub fn open(sel: &str) -> Result<Arc<dyn Accel>, String> {
    let mut all = adapters();
    if all.is_empty() {
        return Err("no GPU adapter found".into());
    }
    let at = match sel.trim() {
        s @ ("" | "auto") => {
            let kinds: Vec<_> = all.iter().map(|a| a.get_info().device_type).collect();
            pick(&kinds, s == "auto").ok_or("no GPU adapter found")?
        }
        s => s.parse::<usize>().ok().filter(|i| *i < all.len()).ok_or_else(|| format!("no GPU adapter '{s}'"))?,
    };
    let adapter = all.swap_remove(at);
    Vulkan::new(adapter).map(|v| Arc::new(v) as Arc<dyn Accel>)
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|e| e.to_le_bytes()).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = vec![0; v.len() * 4];
    out.chunks_exact_mut(4).zip(v).for_each(|(o, e)| o.copy_from_slice(&e.to_le_bytes()));
    out
}

/// The buffers of a kernel: weights, activations, results, parameters and, for some, the lookup table.
fn layout(dev: &wgpu::Device, lut: bool) -> wgpu::BindGroupLayout {
    let entry = |binding, ty, dynamic, size| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: dynamic, min_binding_size: std::num::NonZeroU64::new(size) },
        count: None,
    };
    let read = wgpu::BufferBindingType::Storage { read_only: true };
    let mut entries = vec![
        entry(0, read, false, 4),
        entry(1, read, false, 4),
        entry(2, wgpu::BufferBindingType::Storage { read_only: false }, false, 4),
        entry(3, wgpu::BufferBindingType::Uniform, true, PARAM_BYTES),
    ];
    if lut {
        entries.push(entry(4, read, false, 4));
    }
    dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries })
}

impl Vulkan {
    fn new(adapter: wgpu::Adapter) -> Result<Vulkan, String> {
        let name = describe(&adapter);
        let al = adapter.limits();
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: al.max_storage_buffer_binding_size,
            max_buffer_size: al.max_buffer_size,
            ..wgpu::Limits::default()
        };
        let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("draggy"),
            required_limits: limits,
            ..Default::default()
        }))
        .map_err(|e| format!("{name}: {e}"))?;
        let lost = Arc::new(AtomicBool::new(false));
        let l2 = lost.clone();
        dev.set_device_lost_callback(move |reason, msg| {
            log::error!("vulkan device lost ({reason:?}): {msg}");
            l2.store(true, Ordering::SeqCst);
        });
        let info = adapter.get_info();
        let override_mb = std::env::var("DRAGGY_VRAM_MB").ok();
        let budget = vram_budget_bytes(override_mb.as_deref(), info.device_type);
        let ubuf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: DISPATCHES as u64 * PARAM_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layouts = [layout(&dev, false), layout(&dev, true)];
        Ok(Vulkan {
            dev,
            queue,
            name,
            max_bind: al.max_storage_buffer_binding_size,
            budget,
            lost,
            ubuf,
            layouts,
            state: Mutex::new(State::default()),
        })
    }

    fn buffer(&self, size: u64, usage: wgpu::BufferUsages) -> Option<wgpu::Buffer> {
        let scope = self.dev.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let b = self.dev.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        if pollster::block_on(scope.pop()).is_some() {
            return None;
        }
        Some(b)
    }

    fn pipeline(&self, st: &mut State, ty: GgmlType) -> Option<Arc<wgpu::ComputePipeline>> {
        if let Some(p) = st.pipes.get(&ty) {
            return Some(p.clone());
        }
        let k = kernels::kernel(ty)?;
        let src = kernels::source(ty, &k);
        let scope = self.dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let module =
            self.dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) });
        let bind = &self.layouts[k.uses_lut as usize];
        let layout =
            self.dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { bind_group_layouts: &[Some(bind)], ..Default::default() });
        let pipe = self.dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(e) = pollster::block_on(scope.pop()) {
            log::error!("kernel {ty:?}: {e}");
            return None;
        }
        let p = Arc::new(pipe);
        st.pipes.insert(ty, p.clone());
        Some(p)
    }

    /// Computes the products in as few round trips to the device as the scratch buffers allow. Marks those that worked.
    fn run_all(&self, st: &mut State, products: &mut [Product]) {
        let cap = CHUNK_BYTES.min(self.max_bind) / 4;
        let mut batch = Batch::default();
        for i in 0..products.len() {
            let p = &products[i];
            let (x, n, rows, row0) = (p.x, p.n, p.rows, p.row0);
            let Some(t) = st.tensors.get(p.id as usize) else { continue };
            let cols = t.cols;
            let widest = rows.max(cols) as u64;
            if n == 0 || rows == 0 || row0 + rows > t.rows || x.len() < n * cols || p.out.len() < n * rows || widest * 4 > self.max_bind {
                continue;
            }
            let step = (cap / widest).min(CHUNK_WORK / (rows * cols) as u64).max(1) as usize;
            for from in (0..n).step_by(step) {
                let m = step.min(n - from);
                let part = &x[from * cols..(from + m) * cols];
                let full = !batch.pieces.is_empty() && !batch.fits(part, rows * m, rows * cols * m, cap);
                if full && self.finish(st, &mut batch, products).is_none() {
                    return;
                }
                let t = products[i].id as usize;
                batch.add(Piece { product: i, t, row0, rows, cols, n: m, from, x: 0, y: 0 }, part);
            }
            batch.whole.push(i);
        }
        self.finish(st, &mut batch, products);
    }

    /// Runs a batch and empties it. `None` when the device failed.
    fn finish(&self, st: &mut State, batch: &mut Batch, products: &mut [Product]) -> Option<()> {
        if !batch.pieces.is_empty() {
            self.submit(st, batch, products)?;
        }
        batch.whole.iter().for_each(|&i| products[i].done = true);
        *batch = Batch::default();
        Some(())
    }

    /// Room for `x` and `y` numbers.
    fn scratch(&self, st: &mut State, x: u64, y: u64) -> Option<()> {
        let (x, y) = (x * 4, y * 4);
        if st.scratch.as_ref().is_some_and(|s| s.cap_x >= x && s.cap_y >= y) {
            return Some(());
        }
        let old = st.scratch.take().map(|s| (s.cap_x, s.cap_y));
        if let Some((x, y)) = old {
            st.held.gave(x + y);
        }
        let old = old.unwrap_or((1 << 16, 1 << 16));
        st.binds.clear();
        let grown = |need: u64, old: u64| need.next_power_of_two().min(self.max_bind).max(need).max(old);
        let (cap_x, cap_y) = (grown(x, old.0), grown(y, old.1));
        st.scratch = Some(Scratch {
            x: self.buffer(cap_x, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST)?,
            y: self.buffer(cap_y, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC)?,
            read: self.buffer(cap_y, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)?,
            cap_x,
            cap_y,
        });
        st.held.took(cap_x + cap_y);
        Some(())
    }

    /// The buffers of a product with tensor `t`. They stay the same until the scratch buffers grow.
    fn bind(&self, st: &mut State, t: usize) -> Option<wgpu::BindGroup> {
        if let Some(b) = st.binds.get(&t) {
            return Some(b.clone());
        }
        let k = kernels::kernel(st.tensors[t].ty)?;
        if k.uses_lut && st.lut.is_none() {
            let bytes = kernels::lut_bytes();
            let buf = self.buffer(bytes.len() as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST)?;
            self.queue.write_buffer(&buf, 0, &bytes);
            st.lut = Some(buf);
            st.held.took(bytes.len() as u64);
        }
        let sc = st.scratch.as_ref()?;
        let slot = wgpu::BufferBinding { buffer: &self.ubuf, offset: 0, size: std::num::NonZeroU64::new(PARAM_BYTES) };
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: st.tensors[t].buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: sc.x.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: sc.y.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Buffer(slot) },
        ];
        if k.uses_lut {
            entries.push(wgpu::BindGroupEntry { binding: 4, resource: st.lut.as_ref()?.as_entire_binding() });
        }
        let layout = &self.layouts[k.uses_lut as usize];
        let b = self.dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries });
        st.binds.insert(t, b.clone());
        Some(b)
    }

    fn submit(&self, st: &mut State, batch: &Batch, products: &mut [Product]) -> Option<()> {
        self.scratch(st, batch.x, batch.y)?;
        let mut params = vec![0u8; batch.pieces.len() * PARAM_STRIDE as usize];
        let mut steps = Vec::with_capacity(batch.pieces.len());
        for (p, slot) in batch.pieces.iter().zip(params.chunks_exact_mut(PARAM_STRIDE as usize)) {
            let (ty, row_bytes) = (st.tensors[p.t].ty, st.tensors[p.t].row_bytes);
            let blocks = p.cols / kernels::kernel(ty)?.be;
            let v = [p.rows as u32, p.cols as u32, p.row0 as u32, p.n as u32, blocks as u32, row_bytes as u32, p.x as u32, p.y as u32];
            slot[..PARAM_BYTES as usize].copy_from_slice(&u32_bytes(&v));
            steps.push((self.pipeline(st, ty)?, self.bind(st, p.t)?, (p.rows * p.n).div_ceil(LANES) as u32));
        }
        let sc = st.scratch.as_ref()?;
        self.queue.write_buffer(&self.ubuf, 0, &params);
        for (x, at) in &batch.inputs {
            self.queue.write_buffer(&sc.x, at * 4, &f32_bytes(x));
        }
        let bytes = batch.y * 4;
        let mut enc = self.dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for (i, (pipe, bind, groups)) in steps.iter().enumerate() {
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bind, &[i as u32 * PARAM_STRIDE as u32]);
                pass.dispatch_workgroups((*groups).min(65535), groups.div_ceil(65535), 1);
            }
        }
        enc.copy_buffer_to_buffer(&sc.y, 0, &sc.read, 0, bytes);
        self.queue.submit([enc.finish()]);
        let slice = sc.read.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.dev.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        rx.recv().ok()?.ok()?;
        {
            let data = slice.get_mapped_range().ok()?;
            for p in &batch.pieces {
                let (at, len) = (p.y as usize * 4, p.rows * p.n);
                let out = &mut products[p.product].out[p.from * p.rows..][..len];
                for (o, c) in out.iter_mut().zip(data[at..at + len * 4].chunks_exact(4)) {
                    *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
        }
        sc.read.unmap();
        Some(())
    }
}

fn vram_budget_bytes(override_mb: Option<&str>, device_type: wgpu::DeviceType) -> u64 {
    let default_mb: u64 = match device_type {
        wgpu::DeviceType::DiscreteGpu => 8192,
        wgpu::DeviceType::IntegratedGpu => 4096,
        _ => 2048,
    };
    let mb = override_mb.and_then(|v| v.parse::<u64>().ok()).unwrap_or(default_mb);
    mb.saturating_mul(1 << 20)
}

fn remaining_budget(budget: u64, used: u64) -> u64 {
    budget.saturating_sub(used)
}

impl Accel for Vulkan {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn upload(&self, ty: GgmlType, rows: usize, cols: usize, data: &[u8]) -> Option<u64> {
        if self.lost.load(Ordering::SeqCst) {
            return None;
        }
        let k = kernels::kernel(ty)?;
        if cols % k.be != 0 || rows == 0 || data.len() != rows * (cols / k.be) * k.bs {
            return None;
        }
        let size = (data.len() as u64).div_ceil(4) * 4;
        if size > self.max_bind || size >= u32::MAX as u64 {
            return None;
        }
        let mut st = self.state.lock().ok()?;
        if st.used + size > self.budget {
            return None;
        }
        self.pipeline(&mut st, ty)?;
        let buf = self.buffer(size, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST)?;
        let whole = data.len() & !3;
        self.queue.write_buffer(&buf, 0, &data[..whole]);
        if whole < data.len() {
            let mut tail = [0u8; 4];
            tail[..data.len() - whole].copy_from_slice(&data[whole..]);
            self.queue.write_buffer(&buf, whole as u64, &tail);
        }
        st.used += size;
        st.held.took(size);
        st.tensors.push(Tensor { buf, ty, rows, cols, row_bytes: cols / k.be * k.bs });
        Some(st.tensors.len() as u64 - 1)
    }

    fn matmul(&self, id: u64, row0: usize, rows: usize, x: &[f32], n: usize, out: &mut [f32]) -> bool {
        let mut one = [Product { id, row0, rows, x, n, out, done: false }];
        self.matmul_all(&mut one);
        one[0].done
    }

    fn matmul_all(&self, products: &mut [Product]) {
        if self.lost.load(Ordering::SeqCst) {
            return;
        }
        if let Ok(mut st) = self.state.lock() {
            self.run_all(&mut st, products);
        }
    }

    fn memory_budget(&self) -> Option<u64> {
        if self.lost.load(Ordering::SeqCst) {
            return Some(0);
        }
        let st = self.state.lock().ok()?;
        Some(remaining_budget(self.budget, st.used))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infer_core::quant::dequantize_row;

    fn lcg(s: &mut u64) -> u32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*s >> 33) as u32
    }

    /// CI sets `DRAGGY_TEST_GPU` where there is a GPU, so that losing it fails instead of skipping.
    fn skip_gpu_test(error: &str) {
        assert!(std::env::var_os("DRAGGY_TEST_GPU").is_none(), "{error}");
        eprintln!("skipped: {error}");
    }

    #[test]
    fn auto_never_takes_a_software_adapter() {
        use wgpu::DeviceType::{Cpu, DiscreteGpu, IntegratedGpu};
        assert_eq!(pick(&[Cpu], true), None);
        assert_eq!(pick(&[Cpu], false), Some(0));
        assert_eq!(pick(&[Cpu, IntegratedGpu], true), Some(1));
        assert_eq!(pick(&[Cpu, IntegratedGpu], false), Some(1));
        assert_eq!(pick(&[IntegratedGpu, Cpu, DiscreteGpu], true), Some(2));
        assert_eq!(pick(&[], false), None);
    }

    #[test]
    fn what_the_device_holds_is_counted() {
        let mut all = adapters();
        if all.is_empty() {
            return skip_gpu_test("no GPU adapter found");
        }
        let vk = Vulkan::new(all.swap_remove(0)).unwrap();
        let held = || vk.state.lock().unwrap().held.bytes();
        let cols = 32;
        let id = vk.upload(GgmlType::F32, 1, cols, &vec![0; cols * 4]).unwrap();
        assert_eq!(held(), cols as u64 * 4);
        let mut out = [1.0];
        assert!(vk.matmul(id, 0, 1, &vec![1.0; cols], 1, &mut out));
        let first = held();
        assert!(first > cols as u64 * 4, "the scratch buffers count");
        // Larger buffers replace the old ones, which don't count any more.
        let n = 40_000;
        assert!(vk.matmul(id, 0, 1, &vec![1.0; cols * n], n, &mut vec![0.0; n]));
        let scratch = {
            let st = vk.state.lock().unwrap();
            let s = st.scratch.as_ref().unwrap();
            s.cap_x + s.cap_y
        };
        assert_eq!(held(), cols as u64 * 4 + scratch);
    }

    /// Every supported type must match the CPU dequantizer on random blocks.
    #[test]
    fn kernels_match_cpu_dequant() {
        let acc = match open("") {
            Ok(acc) => acc,
            Err(error) => return skip_gpu_test(&error),
        };
        // (type, offsets of f16 scale fields inside a block)
        let cases: [(GgmlType, &[usize]); 23] = [
            (GgmlType::F32, &[]),
            (GgmlType::F16, &[0]),
            (GgmlType::Bf16, &[]),
            (GgmlType::Q8_0, &[0]),
            (GgmlType::Q4_0, &[0]),
            (GgmlType::Q5_0, &[0]),
            (GgmlType::Mxfp4, &[]),
            (GgmlType::Iq4Nl, &[0]),
            (GgmlType::Iq4Xs, &[0]),
            (GgmlType::Q2K, &[80, 82]),
            (GgmlType::Q3K, &[108]),
            (GgmlType::Q4K, &[0, 2]),
            (GgmlType::Q5K, &[0, 2]),
            (GgmlType::Q6K, &[208]),
            (GgmlType::Iq2Xxs, &[0]),
            (GgmlType::Iq2Xs, &[0]),
            (GgmlType::Iq2S, &[0]),
            (GgmlType::Iq3Xxs, &[0]),
            (GgmlType::Iq3S, &[0]),
            (GgmlType::Iq1S, &[0]),
            (GgmlType::Iq1M, &[]),
            (GgmlType::Tq1_0, &[52]),
            (GgmlType::Tq2_0, &[64]),
        ];
        let (rows, cols, n) = (37usize, 512usize, 3usize);
        let mut seed = 7u64;
        for (ty, scales) in cases {
            let k = kernels::kernel(ty).unwrap();
            let rb = cols / k.be * k.bs;
            let mut data: Vec<u8> = (0..rows * rb).map(|_| lcg(&mut seed) as u8).collect();
            if ty == GgmlType::F32 {
                for c in data.chunks_exact_mut(4) {
                    c.copy_from_slice(&((lcg(&mut seed) % 2000) as f32 / 1000.0 - 1.0).to_le_bytes());
                }
            }
            if ty == GgmlType::Bf16 {
                for c in data.chunks_exact_mut(2) {
                    c[1] = c[1] & 0x80 | 0x3f;
                }
            }
            if ty == GgmlType::Mxfp4 {
                for r in 0..rows {
                    for b in 0..cols / k.be {
                        data[r * rb + b * k.bs] = 120 + (lcg(&mut seed) % 9) as u8;
                    }
                }
            }
            if ty == GgmlType::Iq1M {
                for r in 0..rows {
                    for b in 0..cols / k.be {
                        // Pack f16 scale between 0.25 and 1.0 into the top 4 bits of each u16 at 48..56.
                        let h = 0x3400u16 + (lcg(&mut seed) % 0x0400) as u16;
                        for j in 0..4 {
                            let at = r * rb + b * k.bs + 48 + j * 2;
                            let prev = u16::from_le_bytes([data[at], data[at + 1]]) & 0x0fff;
                            let nib = (h >> (j * 4)) & 0x000f;
                            data[at..at + 2].copy_from_slice(&(prev | (nib << 12)).to_le_bytes());
                        }
                    }
                }
            }
            for r in 0..rows {
                for b in 0..cols / k.be {
                    for &o in scales {
                        // f16 values between 0.25 and 1.0 keep the sums finite.
                        let h = 0x3400u16 + (lcg(&mut seed) % 0x0400) as u16;
                        let at = r * rb + b * k.bs + o;
                        data[at..at + 2].copy_from_slice(&h.to_le_bytes());
                    }
                }
            }
            let x: Vec<f32> = (0..n * cols).map(|_| (lcg(&mut seed) % 2000) as f32 / 1000.0 - 1.0).collect();
            let id = acc.upload(ty, rows, cols, &data).unwrap_or_else(|| panic!("upload {ty:?}"));
            let (row0, take) = (5usize, 30usize);
            let mut got = vec![0f32; n * take];
            assert!(acc.matmul(id, row0, take, &x, n, &mut got), "matmul {ty:?}");
            let mut w = vec![0f32; cols];
            for t in 0..n {
                for r in 0..take {
                    dequantize_row(ty, &data[(row0 + r) * rb..(row0 + r + 1) * rb], &mut w);
                    let want: f64 = w.iter().zip(&x[t * cols..]).map(|(a, b)| *a as f64 * *b as f64).sum();
                    let g = got[t * take + r] as f64;
                    let tol = 1e-3 * (1.0 + want.abs());
                    assert!((g - want).abs() < tol, "{ty:?} t{t} r{r}: gpu {g} cpu {want}");
                }
            }
        }
    }

    /// Products that share activations, that need more than one batch and that can't run, in one call.
    #[test]
    fn products_together_match_products_alone() {
        let acc = match open("") {
            Ok(acc) => acc,
            Err(error) => return skip_gpu_test(&error),
        };
        let (rows, cols, n) = (48usize, 67usize, 3usize);
        let mut seed = 11u64;
        let mut floats = |n: usize| -> Vec<f32> { (0..n).map(|_| (lcg(&mut seed) % 2000) as f32 / 1000.0 - 1.0).collect() };
        let tensors: Vec<(u64, Vec<f32>)> = (0..DISPATCHES + 3)
            .map(|_| {
                let w = floats(rows * cols);
                (acc.upload(GgmlType::F32, rows, cols, &f32_bytes(&w)).expect("upload"), w)
            })
            .collect();
        let (shared, other) = (floats(n * cols), floats(n * cols));
        let x = |i: usize| if i % 3 == 2 { &other } else { &shared };
        let (row0, take) = (7, 41);
        let mut outs = vec![vec![0.0; n * take]; tensors.len()];
        let bad = 5;
        let mut products: Vec<_> = outs
            .iter_mut()
            .enumerate()
            .map(|(i, out)| {
                let row0 = if i == bad { rows } else { row0 };
                Product { id: tensors[i].0, row0, rows: take, x: x(i), n, out, done: false }
            })
            .collect();
        acc.matmul_all(&mut products);
        for (i, p) in products.iter().enumerate() {
            assert_eq!(p.done, i != bad, "product {i}");
        }
        for (i, out) in outs.iter().enumerate().filter(|(i, _)| *i != bad) {
            for (at, got) in out.iter().enumerate() {
                let (w, x) = (&tensors[i].1[(row0 + at % take) * cols..][..cols], &x(i)[at / take * cols..][..cols]);
                let want: f32 = w.iter().zip(x).map(|(a, b)| a * b).sum();
                assert!((got - want).abs() < 1e-3, "product {i} result {at}: {got} for {want}");
            }
        }
    }

    #[test]
    fn memory_budget_respects_override_and_clamps() {
        assert_eq!(vram_budget_bytes(None, wgpu::DeviceType::DiscreteGpu), 8192 << 20);
        assert_eq!(vram_budget_bytes(None, wgpu::DeviceType::IntegratedGpu), 4096 << 20);
        assert_eq!(vram_budget_bytes(None, wgpu::DeviceType::Cpu), 2048 << 20);
        assert_eq!(vram_budget_bytes(Some("6144"), wgpu::DeviceType::DiscreteGpu), 6144 << 20);
        assert_eq!(vram_budget_bytes(Some("bad"), wgpu::DeviceType::DiscreteGpu), 8192 << 20);
        assert_eq!(vram_budget_bytes(Some(&u64::MAX.to_string()), wgpu::DeviceType::DiscreteGpu), u64::MAX);
        assert_eq!(remaining_budget(100, 40), 60);
        assert_eq!(remaining_budget(100, 150), 0);
    }
}
