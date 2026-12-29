//! Vulkan matmul backend. WGSL kernels read the quantized weights in place and multiply
//! them by f32 activations. Everything the device cannot take stays on the CPU.

#[cfg(not(target_os = "macos"))]
pub mod graph;
mod kernels;

use infer_core::accel::Accel;
use infer_core::quant::GgmlType;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Vulkan everywhere except macOS, where the same kernels run through Metal.
#[cfg(target_os = "macos")]
const BACKENDS: wgpu::Backends = wgpu::Backends::METAL;
#[cfg(not(target_os = "macos"))]
const BACKENDS: wgpu::Backends = wgpu::Backends::VULKAN;

/// Largest activation or output slice moved per dispatch, in bytes.
const CHUNK_BYTES: u64 = 64 << 20;

struct Tensor {
    buf: wgpu::Buffer,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
}

/// One matmul request: tensor index, first row, row count and activation count.
struct Job {
    t: usize,
    row0: usize,
    rows: usize,
    n: usize,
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
    used: u64,
}

pub struct Vulkan {
    dev: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
    max_bind: u64,
    budget: u64,
    lost: Arc<AtomicBool>,
    ubuf: wgpu::Buffer,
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

/// `sel` is empty or "auto" (first discrete GPU, else first adapter) or an adapter index.
pub fn open(sel: &str) -> Result<Arc<dyn Accel>, String> {
    let mut all = adapters();
    if all.is_empty() {
        return Err("no GPU adapter found".into());
    }
    let pick = match sel.trim() {
        "" | "auto" => all.iter().position(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu).unwrap_or(0),
        s => s.parse::<usize>().ok().filter(|i| *i < all.len()).ok_or_else(|| format!("no GPU adapter '{s}'"))?,
    };
    let adapter = all.swap_remove(pick);
    Vulkan::new(adapter).map(|v| Arc::new(v) as Arc<dyn Accel>)
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|e| e.to_le_bytes()).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|e| e.to_le_bytes()).collect()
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
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Vulkan {
            dev,
            queue,
            name,
            max_bind: al.max_storage_buffer_binding_size,
            budget,
            lost,
            ubuf,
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
        let src = kernels::source(&k);
        let scope = self.dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let module =
            self.dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) });
        let pipe = self.dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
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

    fn run(&self, st: &mut State, job: Job, x: &[f32], out: &mut [f32]) -> Option<()> {
        let Job { t, row0, rows, n } = job;
        let (ty, cols, rb) = {
            let t = &st.tensors[t];
            (t.ty, t.cols, t.row_bytes)
        };
        let k = kernels::kernel(ty)?;
        let pipe = self.pipeline(st, ty)?;
        let per = (rows.max(cols) * 4) as u64;
        let step = ((CHUNK_BYTES.min(self.max_bind) / per).max(1) as usize).min(n);
        let need_x = (step * cols * 4) as u64;
        let need_y = (step * rows * 4) as u64;
        if need_x > self.max_bind || need_y > self.max_bind {
            return None;
        }
        let grow = st.scratch.as_ref().is_none_or(|s| s.cap_x < need_x || s.cap_y < need_y);
        if grow {
            st.scratch = None;
            let cx = need_x.max(1 << 16);
            let cy = need_y.max(1 << 16);
            st.scratch = Some(Scratch {
                x: self.buffer(cx, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST)?,
                y: self.buffer(cy, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC)?,
                read: self.buffer(cy, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)?,
                cap_x: cx,
                cap_y: cy,
            });
        }
        let sc = st.scratch.as_ref()?;
        let tensor = &st.tensors[t];
        let layout = pipe.get_bind_group_layout(0);
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: tensor.buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: sc.x.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: sc.y.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: self.ubuf.as_entire_binding() },
        ];
        if k.uses_lut {
            if st.lut.is_none() {
                let bytes = kernels::lut_bytes();
                let buf = self.buffer(bytes.len() as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST)?;
                self.queue.write_buffer(&buf, 0, &bytes);
                st.lut = Some(buf);
            }
            entries.push(wgpu::BindGroupEntry { binding: 4, resource: st.lut.as_ref()?.as_entire_binding() });
        }
        let bind = self.dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &entries });
        let mut t0 = 0;
        while t0 < n {
            let m = step.min(n - t0);
            let p = [rows as u32, cols as u32, row0 as u32, m as u32, (cols / k.be) as u32, rb as u32, 0, 0];
            self.queue.write_buffer(&self.ubuf, 0, &u32_bytes(&p));
            self.queue.write_buffer(&sc.x, 0, &f32_bytes(&x[t0 * cols..(t0 + m) * cols]));
            let groups = (rows * m) as u32;
            let gx = groups.min(65535);
            let gy = groups.div_ceil(65535);
            let bytes = (m * rows * 4) as u64;
            let mut enc = self.dev.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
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
                let dst = &mut out[t0 * rows..(t0 + m) * rows];
                for (d, c) in dst.iter_mut().zip(data.chunks_exact(4)) {
                    *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
            sc.read.unmap();
            t0 += m;
        }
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
        st.tensors.push(Tensor { buf, ty, rows, cols, row_bytes: cols / k.be * k.bs });
        Some(st.tensors.len() as u64 - 1)
    }

    fn matmul(&self, id: u64, row0: usize, rows: usize, x: &[f32], n: usize, out: &mut [f32]) -> bool {
        if self.lost.load(Ordering::SeqCst) || n == 0 {
            return false;
        }
        let Ok(mut st) = self.state.lock() else { return false };
        let Some(t) = st.tensors.get(id as usize) else { return false };
        if row0 + rows > t.rows || x.len() < n * t.cols || out.len() < n * rows {
            return false;
        }
        let mut tmp = vec![0f32; n * rows];
        if self.run(&mut st, Job { t: id as usize, row0, rows, n }, x, &mut tmp).is_none() {
            return false;
        }
        out[..n * rows].copy_from_slice(&tmp);
        true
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

    /// Every supported type must match the CPU dequantizer on random blocks.
    #[test]
    fn kernels_match_cpu_dequant() {
        let Ok(acc) = open("auto") else {
            eprintln!("no Vulkan adapter, skipping");
            return;
        };
        // (type, offsets of f16 scale fields inside a block)
        let cases: [(GgmlType, &[usize]); 22] = [
            (GgmlType::F32, &[]),
            (GgmlType::F16, &[0]),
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
