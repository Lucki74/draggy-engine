//! `sm_52`-safe PTX emitters and launchers for Qwen4 per-layer n-gram (`ple`) embedding gating
//! and dilated causal convolution (`ngram_gate`, `ngram_add`, `ngram_keep`).
//! Arithmetic matches `infer-vulkan/shaders/ggml/{ngram_gate,ngram_add,delta_keep}.comp`.
//! Host looks up rows from the mmap'd disk/RAM table and uploads via `htod_async` so large tables never enter VRAM.

use super::buf::{DevPtr, GraphApi, Stream};
use super::deltanet::ptx_delta_keep;
use std::ffi::{c_uint, c_void, CString};
use std::sync::Arc;

const HEADER: &str = ".version 7.0\n.target sm_52\n.address_size 64\n\n";
const BLOCK: u32 = 256;

/// PTX for `ngram_gate(key, query, value, dst, embd, streams)`.
/// Grid: `(streams, n_tokens, 1)`, block: `256` (8 warps, 32B dynamic smem).
pub fn ptx_ngram_gate() -> String {
    format!(
        "{HEADER}.extern .shared .align 16 .b8 smem[];

.visible .entry ngram_gate(
    .param .u64 pkey,
    .param .u64 pquery,
    .param .u64 pvalue,
    .param .u64 pdst,
    .param .u32 pembd,
    .param .u32 pstreams
)
{{
    .reg .pred %p<5>;
    .reg .b32 %b<2>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<10>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ctaid.y;
    mov.u32 %r2, %tid.x;
    ld.param.u32 %r3, [pembd];
    ld.param.u32 %r4, [pstreams];
    ld.param.u64 %rd0, [pkey];
    ld.param.u64 %rd1, [pquery];
    ld.param.u64 %rd2, [pvalue];
    ld.param.u64 %rd3, [pdst];

    mad.lo.u32 %r5, %r1, %r4, %r0;
    mul.lo.u32 %r6, %r5, %r3;
    mul.lo.u32 %r7, %r1, %r3;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r8, %r2;
DOT_LOOP:
    setp.ge.u32 %p0, %r8, %r3;
    @%p0 bra DOT_END;
    add.u32 %r9, %r6, %r8;
    mul.wide.u32 %rd4, %r9, 4;
    add.u64 %rd5, %rd0, %rd4;
    add.u64 %rd6, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];
    ld.global.f32 %f2, [%rd6];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r8, %r8, 256;
    bra DOT_LOOP;
DOT_END:
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 16, 0x1f, 0xffffffff;
    mov.b32 %f3, %b1;
    add.f32 %f0, %f0, %f3;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 8, 0x1f, 0xffffffff;
    mov.b32 %f3, %b1;
    add.f32 %f0, %f0, %f3;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 4, 0x1f, 0xffffffff;
    mov.b32 %f3, %b1;
    add.f32 %f0, %f0, %f3;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 2, 0x1f, 0xffffffff;
    mov.b32 %f3, %b1;
    add.f32 %f0, %f0, %f3;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 1, 0x1f, 0xffffffff;
    mov.b32 %f3, %b1;
    add.f32 %f0, %f0, %f3;

    shr.u32 %r10, %r2, 5;
    and.b32 %r11, %r2, 31;
    cvta.shared.u64 %rd7, smem;
    setp.eq.u32 %p1, %r11, 0;
    @!%p1 bra WAIT;
    mul.wide.u32 %rd8, %r10, 4;
    add.u64 %rd9, %rd7, %rd8;
    st.f32 [%rd9], %f0;
WAIT:
    bar.sync 0;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r8, 0;
SUM_W:
    setp.ge.u32 %p2, %r8, 8;
    @%p2 bra SUM_END;
    mul.wide.u32 %rd8, %r8, 4;
    add.u64 %rd9, %rd7, %rd8;
    ld.f32 %f3, [%rd9];
    add.f32 %f4, %f4, %f3;
    add.u32 %r8, %r8, 1;
    bra SUM_W;
SUM_END:
    cvt.rn.f32.u32 %f5, %r3;
    sqrt.rn.f32 %f5, %f5;
    div.rn.f32 %f4, %f4, %f5;

    // gate = sigmoid(sign(like) * sqrt(max(abs(like), 1e-6)))
    abs.f32 %f6, %f4;
    max.f32 %f6, %f6, 0f358637BD;
    sqrt.rn.f32 %f6, %f6;
    setp.lt.f32 %p3, %f4, 0f00000000;
    neg.f32 %f7, %f6;
    selp.f32 %f6, %f7, %f6, %p3;
    mul.f32 %f8, %f6, 0fBFB8AA3B;
    ex2.approx.f32 %f8, %f8;
    add.f32 %f8, %f8, 0f3F800000;
    div.rn.f32 %f8, 0f3F800000, %f8;

    mov.u32 %r8, %r2;
WRITE_LOOP:
    setp.ge.u32 %p4, %r8, %r3;
    @%p4 bra DONE;
    add.u32 %r9, %r7, %r8;
    mul.wide.u32 %rd4, %r9, 4;
    add.u64 %rd10, %rd2, %rd4;
    ld.global.f32 %f9, [%rd10];
    mul.f32 %f9, %f9, %f8;
    add.u32 %r9, %r6, %r8;
    mul.wide.u32 %rd4, %r9, 4;
    add.u64 %rd11, %rd3, %rd4;
    st.global.f32 [%rd11], %f9;
    add.u32 %r8, %r8, 256;
    bra WRITE_LOOP;
DONE:
    ret;
}}
"
    )
}

/// PTX for `ngram_add(mem, rows, conv, gated, x, kernel, apart, channels)`.
/// Grid: `(ceil(channels / 256), n_tokens, 1)`, block: `256`.
pub fn ptx_ngram_add() -> String {
    format!(
        "{HEADER}.visible .entry ngram_add(
    .param .u64 pmem,
    .param .u64 prows,
    .param .u64 pconv,
    .param .u64 pgated,
    .param .u64 px,
    .param .u32 pkernel,
    .param .u32 papart,
    .param .u32 pchannels
)
{{
    .reg .pred %p<3>;
    .reg .u32 %r<13>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<7>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [pchannels];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    mov.u32 %r5, %ctaid.y;
    ld.param.u32 %r6, [pkernel];
    ld.param.u32 %r7, [papart];
    ld.param.u64 %rd0, [pmem];
    ld.param.u64 %rd1, [prows];
    ld.param.u64 %rd2, [pconv];
    ld.param.u64 %rd3, [pgated];
    ld.param.u64 %rd4, [px];

    sub.u32 %r8, %r6, 1;
    mul.lo.u32 %r8, %r8, %r7;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r9, 0;
CONV_LOOP:
    setp.ge.u32 %p1, %r9, %r6;
    @%p1 bra CONV_END;
    mad.lo.u32 %r10, %r9, %r7, %r5;
    setp.lt.u32 %p2, %r10, %r8;
    @%p2 bra FROM_MEM;
    sub.u32 %r11, %r10, %r8;
    mad.lo.u32 %r11, %r11, %r4, %r3;
    mul.wide.u32 %rd5, %r11, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f1, [%rd6];
    bra LOAD_W;
FROM_MEM:
    mad.lo.u32 %r11, %r10, %r4, %r3;
    mul.wide.u32 %rd5, %r11, 4;
    add.u64 %rd6, %rd0, %rd5;
    ld.global.f32 %f1, [%rd6];
LOAD_W:
    mad.lo.u32 %r12, %r3, %r6, %r9;
    mul.wide.u32 %rd7, %r12, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f2, [%rd8];
    fma.rn.f32 %f0, %f2, %f1, %f0;
    add.u32 %r9, %r9, 1;
    bra CONV_LOOP;
CONV_END:
    mul.f32 %f3, %f0, 0fBFB8AA3B;
    ex2.approx.f32 %f3, %f3;
    add.f32 %f3, %f3, 0f3F800000;
    div.rn.f32 %f4, %f0, %f3;

    mad.lo.u32 %r11, %r5, %r4, %r3;
    mul.wide.u32 %rd5, %r11, 4;
    add.u64 %rd9, %rd3, %rd5;
    add.u64 %rd10, %rd4, %rd5;
    ld.global.f32 %f5, [%rd9];
    ld.global.f32 %f6, [%rd10];
    add.f32 %f6, %f6, %f5;
    add.f32 %f6, %f6, %f4;
    st.global.f32 [%rd10], %f6;
DONE:
    ret;
}}
"
    )
}

unsafe fn compile(api: &GraphApi, ptx: &str, entry: &str) -> Result<*mut c_void, String> {
    let src = CString::new(ptx).map_err(|e| e.to_string())?;
    let name = CString::new(entry).map_err(|e| e.to_string())?;
    let mut module = std::ptr::null_mut();
    if (api.module_load)(&mut module, src.as_ptr().cast()) != 0 {
        return Err(format!("cuModuleLoadData failed for {entry}"));
    }
    let mut func = std::ptr::null_mut();
    if (api.module_get_function)(&mut func, module, name.as_ptr()) != 0 {
        return Err(format!("cuModuleGetFunction failed for {entry}"));
    }
    Ok(func)
}

/// Compiled Qwen4 n-gram kernels bound to a CUDA context.
pub struct NgramOps {
    api: Arc<GraphApi>,
    gate: *mut c_void,
    add: *mut c_void,
    keep: *mut c_void,
}

// SAFETY: CUDA function handles are immutable once loaded on the context.
unsafe impl Send for NgramOps {}
unsafe impl Sync for NgramOps {}

impl NgramOps {
    /// Compiles all n-gram kernels on the current CUDA context.
    ///
    /// # Safety
    /// A valid CUDA context must be current on the calling thread.
    pub unsafe fn new(api: Arc<GraphApi>) -> Result<NgramOps, String> {
        Ok(NgramOps {
            gate: compile(&api, &ptx_ngram_gate(), "ngram_gate")?,
            add: compile(&api, &ptx_ngram_add(), "ngram_add")?,
            keep: compile(&api, &ptx_delta_keep(), "delta_keep")?,
            api,
        })
    }

    /// Uploads CPU-looked-up `f32` embedding rows (keeping large mmap'd n-gram tables off VRAM).
    ///
    /// # Safety
    /// `dst` must hold at least `rows.len()` f32s.
    pub unsafe fn upload_rows(&self, stream: &Stream, dst: DevPtr, rows: &[f32]) -> Result<(), String> {
        if rows.is_empty() {
            return Ok(());
        }
        let rc = (self.api.htod_async)(dst, rows.as_ptr().cast(), std::mem::size_of_val(rows), stream.raw());
        if rc != 0 {
            return Err(format!("ngram upload_rows failed: {rc}"));
        }
        Ok(())
    }

    /// Launches `ngram_gate` for `n` tokens across `streams` streams of length `embd`.
    ///
    /// # Safety
    /// `key`/`query`/`dst` must hold `n * streams * embd` f32s and `value` `n * embd`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gate(
        &self,
        stream: &Stream,
        key: DevPtr,
        query: DevPtr,
        value: DevPtr,
        dst: DevPtr,
        n: u32,
        embd: u32,
        streams: u32,
    ) -> Result<(), String> {
        if n == 0 || embd == 0 || streams == 0 {
            return Ok(());
        }
        let mut params = [
            (&key as *const u64).cast::<c_void>().cast_mut(),
            (&query as *const u64).cast::<c_void>().cast_mut(),
            (&value as *const u64).cast::<c_void>().cast_mut(),
            (&dst as *const u64).cast::<c_void>().cast_mut(),
            (&embd as *const u32).cast::<c_void>().cast_mut(),
            (&streams as *const u32).cast::<c_void>().cast_mut(),
        ];
        let rc = (self.api.launch)(self.gate, streams, n, 1, BLOCK, 1, 1, 32, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut());
        if rc != 0 {
            return Err(format!("ngram_gate launch failed: {rc}"));
        }
        Ok(())
    }

    /// Launches `ngram_add` (dilated causal conv + SiLU + gated add in-place into `x`).
    ///
    /// # Safety
    /// `mem` must hold `(kernel - 1) * apart * channels` f32s, `rows`/`gated`/`x` `n * channels`, `conv` `channels * kernel`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_add(
        &self,
        stream: &Stream,
        mem: DevPtr,
        rows: DevPtr,
        conv: DevPtr,
        gated: DevPtr,
        x: DevPtr,
        n: u32,
        kernel: u32,
        apart: u32,
        channels: u32,
    ) -> Result<(), String> {
        if n == 0 || channels == 0 {
            return Ok(());
        }
        let mut params = [
            (&mem as *const u64).cast::<c_void>().cast_mut(),
            (&rows as *const u64).cast::<c_void>().cast_mut(),
            (&conv as *const u64).cast::<c_void>().cast_mut(),
            (&gated as *const u64).cast::<c_void>().cast_mut(),
            (&x as *const u64).cast::<c_void>().cast_mut(),
            (&kernel as *const u32).cast::<c_void>().cast_mut(),
            (&apart as *const u32).cast::<c_void>().cast_mut(),
            (&channels as *const u32).cast::<c_void>().cast_mut(),
        ];
        let grid_x: c_uint = channels.div_ceil(BLOCK);
        let rc = (self.api.launch)(self.add, grid_x, n, 1, BLOCK, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut());
        if rc != 0 {
            return Err(format!("ngram_add launch failed: {rc}"));
        }
        Ok(())
    }

    /// Updates rolling n-gram conv memory for `reach = (kernel - 1) * apart` rows (safe when `dst == mem`).
    ///
    /// # Safety
    /// `mem`/`dst` must hold `(kernel - 1) * apart * channels` f32s and `rows` `n * channels`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_keep(
        &self,
        stream: &Stream,
        mem: DevPtr,
        rows: DevPtr,
        dst: DevPtr,
        kernel: u32,
        apart: u32,
        channels: u32,
        n: u32,
    ) -> Result<(), String> {
        let reach_plus_1 = (kernel - 1) * apart + 1;
        if channels == 0 || reach_plus_1 <= 1 {
            return Ok(());
        }
        let mut params = [
            (&mem as *const u64).cast::<c_void>().cast_mut(),
            (&rows as *const u64).cast::<c_void>().cast_mut(),
            (&dst as *const u64).cast::<c_void>().cast_mut(),
            (&reach_plus_1 as *const u32).cast::<c_void>().cast_mut(),
            (&channels as *const u32).cast::<c_void>().cast_mut(),
            (&n as *const u32).cast::<c_void>().cast_mut(),
        ];
        let grid_x: c_uint = channels.div_ceil(BLOCK);
        let rc = (self.api.launch)(self.keep, grid_x, 1, 1, BLOCK, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut());
        if rc != 0 {
            return Err(format!("ngram_keep launch failed: {rc}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::buf::DevPool;

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    #[test]
    fn ptx_ngram_well_formed() {
        for ptx in [ptx_ngram_gate(), ptx_ngram_add()] {
            assert!(ptx.contains(".version 7.0"));
            assert!(ptx.contains(".target sm_52"));
            assert!(!ptx.contains("{{") && !ptx.contains("}}"));
        }
    }

    #[test]
    fn cuda_ngram_matches_cpu_multistep() {
        let Ok(api) = GraphApi::load() else { return };
        let api = Arc::new(api);
        // SAFETY: minimal test context creation; skips cleanly when no GPU is present.
        unsafe {
            if (api.init)(0) != 0 {
                return;
            }
            let mut dev = 0;
            if (api.device_get)(&mut dev, 0) != 0 {
                return;
            }
            let mut ctx = std::ptr::null_mut();
            if (api.ctx_create)(&mut ctx, 0, dev) != 0 {
                return;
            }
            let embd = 128usize;
            let streams = 4usize;
            let wide = streams * embd;
            let kernel = 3usize;
            let apart = 2usize;
            let before = (kernel - 1) * apart;

            let ops = NgramOps::new(api.clone()).unwrap();
            let stream = Stream::new(api.clone(), ctx).unwrap();
            let mut pool = DevPool::new(api.clone(), ctx, 2 * 1024 * 1024).unwrap();

            let d_mem = pool.alloc(before * wide * 4).unwrap();
            let d_conv = pool.alloc(wide * kernel * 4).unwrap();
            let d_key = pool.alloc(16 * wide * 4).unwrap();
            let d_query = pool.alloc(16 * wide * 4).unwrap();
            let d_val = pool.alloc(16 * embd * 4).unwrap();
            let d_gated = pool.alloc(16 * wide * 4).unwrap();
            let d_rows = pool.alloc(16 * wide * 4).unwrap();
            let d_x = pool.alloc(16 * wide * 4).unwrap();

            let conv_w: Vec<f32> = (0..wide * kernel).map(|i| ((i * 19 % 53) as f32 - 26.0) * 0.03).collect();
            let mut cpu_mem = vec![0.0f32; before * wide];
            assert_eq!((api.htod)(d_mem, cpu_mem.as_ptr().cast(), cpu_mem.len() * 4), 0);
            assert_eq!((api.htod)(d_conv, conv_w.as_ptr().cast(), conv_w.len() * 4), 0);

            let mut steps = vec![16usize];
            steps.extend(std::iter::repeat_n(1usize, 16));
            for (step, n) in steps.into_iter().enumerate() {
                let key: Vec<f32> = (0..n * wide).map(|i| (((i + step * 11) * 7 % 71) as f32 - 35.0) * 0.03).collect();
                let query: Vec<f32> = (0..n * wide).map(|i| (((i + step * 13) * 11 % 67) as f32 - 33.0) * 0.03).collect();
                let value: Vec<f32> = (0..n * embd).map(|i| (((i + step * 5) * 17 % 59) as f32 - 29.0) * 0.04).collect();
                let rows: Vec<f32> = (0..n * wide).map(|i| (((i + step * 23) * 13 % 83) as f32 - 41.0) * 0.02).collect();
                let mut cpu_x: Vec<f32> = (0..n * wide).map(|i| (((i + step * 3) * 19 % 61) as f32 - 30.0) * 0.03).collect();

                assert_eq!((api.htod)(d_key, key.as_ptr().cast(), key.len() * 4), 0);
                assert_eq!((api.htod)(d_query, query.as_ptr().cast(), query.len() * 4), 0);
                ops.upload_rows(&stream, d_val, &value).unwrap();
                assert_eq!((api.htod)(d_rows, rows.as_ptr().cast(), rows.len() * 4), 0);
                assert_eq!((api.htod)(d_x, cpu_x.as_ptr().cast(), cpu_x.len() * 4), 0);

                ops.launch_gate(&stream, d_key, d_query, d_val, d_gated, n as u32, embd as u32, streams as u32).unwrap();
                ops.launch_add(&stream, d_mem, d_rows, d_conv, d_gated, d_x, n as u32, kernel as u32, apart as u32, wide as u32).unwrap();
                ops.launch_keep(&stream, d_mem, d_rows, d_mem, kernel as u32, apart as u32, wide as u32, n as u32).unwrap();
                stream.sync().unwrap();

                let mut gated = vec![0.0f32; n * wide];
                for t in 0..n {
                    for s in 0..streams {
                        let first = (t * streams + s) * embd;
                        let like: f32 = (0..embd).map(|i| key[first + i] * query[first + i]).sum::<f32>() / (embd as f32).sqrt();
                        let sign = if like < 0.0 { -1.0 } else { 1.0 };
                        let g = sigmoid(sign * like.abs().max(1e-6).sqrt());
                        for i in 0..embd {
                            gated[first + i] = value[t * embd + i] * g;
                        }
                    }
                }
                for t in 0..n {
                    for c in 0..wide {
                        let mut sum = 0.0f32;
                        for k in 0..kernel {
                            let r = t + k * apart;
                            let v = if r < before { cpu_mem[r * wide + c] } else { rows[(r - before) * wide + c] };
                            sum += conv_w[c * kernel + k] * v;
                        }
                        cpu_x[t * wide + c] += gated[t * wide + c] + sum * sigmoid(sum);
                    }
                }
                for i in 0..before {
                    let r = i + n;
                    for c in 0..wide {
                        cpu_mem[i * wide + c] = if r < before { cpu_mem[r * wide + c] } else { rows[(r - before) * wide + c] };
                    }
                }

                let mut got_x = vec![0.0f32; cpu_x.len()];
                assert_eq!((api.dtoh)(got_x.as_mut_ptr().cast(), d_x, got_x.len() * 4), 0);
                let max_err = got_x.iter().zip(&cpu_x).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_err < 1e-4, "step {step} (n={n}) ngram max_err={max_err}");
            }

            drop(pool);
            drop(stream);
            drop(ops);
            let _ = (api.ctx_destroy)(ctx);
        }
    }
}
