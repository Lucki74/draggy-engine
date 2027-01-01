//! CUDA Graph capture and replay helpers (`cuStreamBeginCapture` / `cuGraphLaunch`)
//! for collapsing per-token WDDM kernel launches into a single graph launch.
//! Uses a device-resident `d_pos` scalar so captured decode graphs replay with zero recapture.

#[cfg(test)]
use super::buf::GraphApi;
use super::buf::{DevPool, DevPtr, Stream};
use libloading::Library;
use std::ffi::{c_char, c_int, c_uint, c_void};
use std::sync::Arc;

type Res = c_int;
type CuGraph = *mut c_void;
type CuGraphExec = *mut c_void;
type CuStream = *mut c_void;

/// Capture mode that scopes capture checks to the calling thread.
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_uint = 1;

enum InstantiateFn {
    WithFlags(unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> Res),
    Legacy(unsafe extern "C" fn(*mut CuGraphExec, CuGraph, *mut *mut c_void, *mut c_char, usize) -> Res),
}

/// Optional CUDA Graph Driver API entry points.
/// Loaded independently so older drivers without graph capture degrade gracefully to `None`.
pub struct GraphCaptureApi {
    _lib: Library,
    begin_capture: unsafe extern "C" fn(CuStream, c_uint) -> Res,
    end_capture: unsafe extern "C" fn(CuStream, *mut CuGraph) -> Res,
    instantiate: InstantiateFn,
    graph_launch: unsafe extern "C" fn(CuGraphExec, CuStream) -> Res,
    graph_exec_destroy: unsafe extern "C" fn(CuGraphExec) -> Res,
    graph_destroy: unsafe extern "C" fn(CuGraph) -> Res,
}

// SAFETY: driver function pointers are immutable once loaded.
unsafe impl Send for GraphCaptureApi {}
unsafe impl Sync for GraphCaptureApi {}

impl GraphCaptureApi {
    /// Dynamically loads CUDA Graph capture entry points, returning `None` if unavailable.
    pub fn load() -> Option<GraphCaptureApi> {
        let names: &[&str] = if cfg!(windows) { &["nvcuda.dll"] } else { &["libcuda.so.1", "libcuda.so"] };
        // SAFETY: loading the vendor driver runs its initializers, which is expected.
        let lib = names.iter().find_map(|n| unsafe { Library::new(*n).ok() })?;
        // SAFETY: signatures match CUDA driver API headers (`cuda.h`).
        unsafe {
            let begin_capture = *lib.get(b"cuStreamBeginCapture_v2\0").or_else(|_| lib.get(b"cuStreamBeginCapture\0")).ok()?;
            let end_capture = *lib.get(b"cuStreamEndCapture\0").ok()?;
            let instantiate = if let Ok(f) = lib.get(b"cuGraphInstantiateWithFlags\0") {
                InstantiateFn::WithFlags(*f)
            } else {
                InstantiateFn::Legacy(*lib.get(b"cuGraphInstantiate\0").ok()?)
            };
            let graph_launch = *lib.get(b"cuGraphLaunch\0").ok()?;
            let graph_exec_destroy = *lib.get(b"cuGraphExecDestroy\0").ok()?;
            let graph_destroy = *lib.get(b"cuGraphDestroy\0").ok()?;
            Some(GraphCaptureApi { _lib: lib, begin_capture, end_capture, instantiate, graph_launch, graph_exec_destroy, graph_destroy })
        }
    }

    /// Starts stream capture on `stream`.
    ///
    /// # Safety
    /// The context owning `stream` must be current and no conflicting capture may be active.
    pub unsafe fn begin_capture(&self, stream: &Stream, mode: c_uint) -> Result<(), String> {
        if (self.begin_capture)(stream.raw(), mode) != 0 {
            return Err("cuStreamBeginCapture failed".into());
        }
        Ok(())
    }

    /// Ends stream capture on `stream` and returns the captured `CUgraph`.
    ///
    /// # Safety
    /// `stream` must currently be in capture mode.
    pub unsafe fn end_capture(&self, stream: &Stream) -> Result<CuGraph, String> {
        let mut graph: CuGraph = std::ptr::null_mut();
        if (self.end_capture)(stream.raw(), &mut graph) != 0 || graph.is_null() {
            return Err("cuStreamEndCapture failed".into());
        }
        Ok(graph)
    }

    /// Instantiates a captured `CUgraph` into an executable `CUgraphExec`.
    ///
    /// # Safety
    /// `graph` must be a valid `CUgraph` returned by `end_capture`.
    pub unsafe fn instantiate(&self, graph: CuGraph) -> Result<CuGraphExec, String> {
        let mut exec: CuGraphExec = std::ptr::null_mut();
        let rc = match &self.instantiate {
            InstantiateFn::WithFlags(f) => f(&mut exec, graph, 0),
            InstantiateFn::Legacy(f) => f(&mut exec, graph, std::ptr::null_mut(), std::ptr::null_mut(), 0),
        };
        if rc != 0 || exec.is_null() {
            return Err("cuGraphInstantiate failed".into());
        }
        Ok(exec)
    }

    /// Launches an instantiated `CUgraphExec` on `stream`.
    ///
    /// # Safety
    /// `exec` and `stream` must belong to the current CUDA context.
    pub unsafe fn launch(&self, exec: CuGraphExec, stream: &Stream) -> Result<(), String> {
        if (self.graph_launch)(exec, stream.raw()) != 0 {
            return Err("cuGraphLaunch failed".into());
        }
        Ok(())
    }
}

/// Device-resident `u32` scalar (typically `d_pos`) updated via `htod_async` before `cuGraphLaunch`.
pub struct DeviceScalarU32 {
    ptr: DevPtr,
}

impl DeviceScalarU32 {
    /// Reserves a 256-byte-aligned 4-byte scalar inside `pool`.
    pub fn new(pool: &mut DevPool) -> Option<DeviceScalarU32> {
        Some(DeviceScalarU32 { ptr: pool.alloc(size_of::<u32>())? })
    }

    pub fn ptr(&self) -> DevPtr {
        self.ptr
    }

    /// Asynchronously updates the scalar on `stream`.
    ///
    /// # Safety
    /// `self.ptr` must remain valid and the context owning `stream` must be current.
    pub unsafe fn write_async(&self, stream: &Stream, value: u32) -> Result<(), String> {
        let bytes = value.to_le_bytes();
        stream.htod_async(self.ptr, &bytes)
    }
}

/// RAII handle owning a captured `CUgraph` and its instantiated `CUgraphExec`.
pub struct CapturedDecode {
    api: Arc<GraphCaptureApi>,
    graph: CuGraph,
    exec: CuGraphExec,
    replays: u64,
}

// SAFETY: opaque driver handles used only on the owning context under caller serialization.
unsafe impl Send for CapturedDecode {}

impl CapturedDecode {
    /// Captures the CUDA operations recorded by `f` on `stream` and instantiates the graph.
    ///
    /// # Safety
    /// The context owning `stream` must be current and all device pointers touched by `f`
    /// must remain valid for every subsequent `replay`.
    pub unsafe fn capture<F>(api: Arc<GraphCaptureApi>, stream: &Stream, f: F) -> Result<CapturedDecode, String>
    where
        F: FnOnce() -> Result<(), String>,
    {
        api.begin_capture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let body_res = f();
        let graph_res = api.end_capture(stream);
        if let Err(e) = body_res {
            if let Ok(g) = graph_res {
                let _ = (api.graph_destroy)(g);
            }
            return Err(e);
        }
        let graph = graph_res?;
        match api.instantiate(graph) {
            Ok(exec) => Ok(CapturedDecode { api, graph, exec, replays: 0 }),
            Err(e) => {
                let _ = (api.graph_destroy)(graph);
                Err(e)
            }
        }
    }

    /// Replays the captured graph once on `stream` with zero recapture.
    ///
    /// # Safety
    /// The context owning `stream` must be current and all captured device buffers must be valid.
    pub unsafe fn replay(&mut self, stream: &Stream) -> Result<(), String> {
        self.api.launch(self.exec, stream)?;
        self.replays += 1;
        Ok(())
    }

    pub fn replays(&self) -> u64 {
        self.replays
    }
}

impl Drop for CapturedDecode {
    fn drop(&mut self) {
        // SAFETY: handles were returned by `cuGraphInstantiate` / `cuStreamEndCapture`.
        unsafe {
            if !self.exec.is_null() {
                let _ = (self.api.graph_exec_destroy)(self.exec);
            }
            if !self.graph.is_null() {
                let _ = (self.api.graph_destroy)(self.graph);
            }
        }
    }
}

/// Tiny `sm_52`-safe PTX kernel that reads `*d_pos` and writes `out[i] = *d_pos + i`.
/// Used to verify captured graph replay with changing `d_pos` and zero recapture.
pub fn ptx_write_dpos() -> String {
    r#".version 7.0
.target sm_52
.address_size 64

.visible .entry write_dpos(
    .param .u64 pd_pos,
    .param .u64 pout,
    .param .u32 pcount
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<4>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    ld.param.u32 %r4, [pcount];
    setp.ge.u32 %p1, %r1, %r4;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [pd_pos];
    ld.global.u32 %r2, [%rd1];
    add.u32 %r2, %r2, %r1;
    ld.param.u64 %rd2, [pout];
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd2, %rd2, %rd3;
    st.global.u32 [%rd2], %r2;
DONE:
    ret;
}
"#
    .to_string()
}

/// Compiles `ptx_src` and returns the entry function handle for `entry`.
///
/// # Safety
/// A valid CUDA context must be current on the calling thread.
#[cfg(test)]
unsafe fn load_entry(api: &GraphApi, ptx_src: &str, entry: &str) -> Result<*mut c_void, String> {
    let src = std::ffi::CString::new(ptx_src).map_err(|e| e.to_string())?;
    let name = std::ffi::CString::new(entry).map_err(|e| e.to_string())?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_ptx_is_well_formed() {
        let src = ptx_write_dpos();
        assert!(src.contains(".version 7.0"));
        assert!(src.contains(".target sm_52"));
        assert!(src.contains(".visible .entry write_dpos("));
        assert!(!src.contains("{{") && !src.contains("}}"));
        let opens = src.bytes().filter(|&b| b == b'{').count();
        let closes = src.bytes().filter(|&b| b == b'}').count();
        assert_eq!(opens, closes);
        for line in src.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("mad.").or_else(|| t.strip_prefix("add.")).or_else(|| t.strip_prefix("mul.")) {
                assert!(!rest.contains("%tid.") && !rest.contains("%ctaid.") && !rest.contains("%ntid."), "special reg in {t}");
            }
        }
    }

    #[test]
    fn cuda_gpu_graph_capture_replays_with_dpos() {
        let _gpu = crate::gpu_test_lock();
        let Ok(api) = GraphApi::load() else {
            eprintln!("no CUDA driver, skipping");
            return;
        };
        let Some(cap_api) = GraphCaptureApi::load() else {
            eprintln!("CUDA driver lacks graph capture, skipping");
            return;
        };
        let api = Arc::new(api);
        let cap_api = Arc::new(cap_api);
        // SAFETY: driver calls on ordinal 0; captured/pool/stream dropped before ctx destroy.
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
                let mut pool = DevPool::new(api.clone(), ctx, 1 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let d_pos = DeviceScalarU32::new(&mut pool).unwrap();
                let count = 32u32;
                let out_ptr = pool.alloc(count as usize * size_of::<u32>()).unwrap();
                let func = load_entry(&api, &ptx_write_dpos(), "write_dpos").unwrap();

                let mut captured = CapturedDecode::capture(cap_api.clone(), &stream, || {
                    let mut p_dpos = d_pos.ptr();
                    let mut p_out = out_ptr;
                    let mut p_cnt = count;
                    let mut params: [*mut c_void; 3] = [
                        std::ptr::from_mut(&mut p_dpos).cast(),
                        std::ptr::from_mut(&mut p_out).cast(),
                        std::ptr::from_mut(&mut p_cnt).cast(),
                    ];
                    if (api.launch)(func, 1, 1, 1, count, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
                        return Err("write_dpos launch failed".into());
                    }
                    Ok(())
                })
                .unwrap();

                let mut host_out = [0u32; 32];
                for (step, pos) in [0u32, 7, 42].into_iter().enumerate() {
                    d_pos.write_async(&stream, pos).unwrap();
                    captured.replay(&stream).unwrap();
                    let out_bytes = std::slice::from_raw_parts_mut(host_out.as_mut_ptr().cast::<u8>(), size_of_val(&host_out));
                    stream.dtoh_async(out_bytes, out_ptr).unwrap();
                    stream.sync().unwrap();
                    assert_eq!(captured.replays(), (step + 1) as u64);
                    for (i, &got) in host_out.iter().enumerate() {
                        assert_eq!(got, pos + i as u32, "pos={pos} i={i}: got {got}");
                    }
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }
}
