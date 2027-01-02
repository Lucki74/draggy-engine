//! CUDA whole-token `GraphDevice` MVP (dense single-stream Llama/Qwen with zero H2D/D2H
//! between layers).

pub mod attention;
pub mod buf;
pub mod capture;
pub mod deltanet;
pub mod gemv;
pub mod hyper;
pub mod indexer;
pub mod matmul;
pub mod matmul_f16_mma;
pub mod matmul_mma;
pub mod matmul_mma_64;
pub mod matmul_mma_tiled;
pub mod moe_cache;
pub mod mtp;
pub mod ngram;
pub mod ops;
pub mod qwen4;
pub mod timing;

use crate::ptx;
use attention::{kv_total_bytes_for, AttentionOps, AttnParams, KvCache};
use buf::{align_up, vram_budget_bytes, DevPool, DevPtr, DoneEvent, GraphApi, PinnedBuf, Stream, ALIGN};
use capture::{CapturedDecode, DeviceScalarU32, GraphCaptureApi};
use infer_core::graph::{
    part, Decoder, DecoderEntry, DecoderExperts, DecoderFfn, DecoderHyper, DecoderIndexer, DecoderLinear, DecoderMixer, DecoderShared,
    Experts, GraphDevice, GraphModel, GraphSession, GraphStats, Handles, LoadError, QueryGrowth, StepTime, Times, Timing, Weight,
};
use infer_core::loading;
use infer_core::quant::GgmlType;
use matmul::MatmulOps;
use ops::Ops;
use std::ffi::{c_int, c_void};
use std::sync::{Arc, Mutex};
use timing::{drain_times, time_op, EventApi, EventTimer};

const MAX_BATCH: usize = 1024;
const MAX_ALL_BATCH: usize = 64;
const MIN_BATCH: usize = 64;

fn parse_max_batch(ov: Option<&str>) -> usize {
    ov.and_then(|s| s.trim().parse::<usize>().ok()).filter(|&v| v > 0).map_or(MAX_BATCH, |v| v.min(MAX_BATCH))
}

fn session_scratch(batch: usize, n_embd: usize, qd: usize, kvd: usize, n_ff: usize, n_vocab: usize) -> Option<([usize; 14], usize)> {
    let max_cols = n_embd.max(qd).max(n_ff);
    let q8_bytes = batch.checked_mul(max_cols / 32 + 1)?.checked_mul(ptx::Q8_1_BYTES)?;
    let f16_bytes = batch.checked_mul(max_cols)?.checked_mul(2)?;
    let logits_rows = batch.min(MAX_ALL_BATCH);
    let scratch = [
        batch.checked_mul(n_embd)?.checked_mul(4)?,        // x
        batch.checked_mul(n_embd)?.checked_mul(4)?,        // norm
        batch.checked_mul(qd)?.checked_mul(4)?,            // q
        batch.checked_mul(kvd)?.checked_mul(4)?,           // k
        batch.checked_mul(kvd)?.checked_mul(4)?,           // v
        batch.checked_mul(qd)?.checked_mul(4)?,            // attn_out
        batch.checked_mul(n_embd)?.checked_mul(4)?,        // proj
        batch.checked_mul(n_ff)?.checked_mul(4)?,          // gate
        batch.checked_mul(n_ff)?.checked_mul(4)?,          // up
        batch.checked_mul(n_ff)?.checked_mul(4)?,          // ffn_mid
        logits_rows.checked_mul(n_vocab)?.checked_mul(4)?, // logits (capped to MAX_ALL_BATCH)
        q8_bytes,                                          // q8 scratch
        f16_bytes,                                         // f16 activation scratch
        size_of::<u32>(),                                  // d_pos scalar
    ];
    let need = scratch.iter().try_fold(0usize, |acc, &b| acc.checked_add(align_up(b.max(1), ALIGN)?))?;
    Some((scratch, need))
}

#[allow(clippy::too_many_arguments)]
fn choose_max_batch(
    budget: usize,
    kv_need: usize,
    n_embd: usize,
    qd: usize,
    kvd: usize,
    n_ff: usize,
    n_vocab: usize,
    ov: Option<&str>,
) -> Result<(usize, [usize; 14], usize), String> {
    let target = parse_max_batch(ov);
    let floor = target.min(MIN_BATCH);
    let mut batch = target;
    loop {
        if let Some((scratch, scratch_need)) = session_scratch(batch, n_embd, qd, kvd, n_ff, n_vocab) {
            if let Some(need) = kv_need.checked_add(scratch_need) {
                if need <= budget || batch == floor {
                    if need > budget {
                        return Err(format!("CUDA session needs {} MiB, budget is {} MiB", need >> 20, budget >> 20));
                    }
                    return Ok((batch, scratch, need));
                }
            }
        }
        if batch <= floor {
            return Err("session memory overflow".into());
        }
        let next = if batch.is_power_of_two() { batch / 2 } else { batch.next_power_of_two() / 2 };
        batch = next.max(floor);
    }
}

/// Returns whether a weight quantization type is supported by the CUDA graph backend.
pub fn is_supported_weight(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::Bf16
            | GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q8_0
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Iq4Xs
            | GgmlType::Iq2Xxs
            | GgmlType::Iq2Xs
            | GgmlType::Iq2S
            | GgmlType::Iq3Xxs
            | GgmlType::Iq3S
            | GgmlType::Iq1M
    )
}

/// Returns `true` when `dec` uses features beyond the dense single-stream Llama/Qwen fast path
/// (multi-stream hyper-connections, DeltaNet, n-grams, gated/sparse attention, or MoE experts).
pub fn is_extended_decoder(dec: &Decoder) -> bool {
    dec.streams > 1
        || !matches!(dec.out_entry, DecoderEntry::Norm(_))
        || dec.layers.iter().any(|l| {
            !matches!(l.mixer_entry, DecoderEntry::Norm(_))
                || !matches!(l.ffn_entry, DecoderEntry::Norm(_))
                || matches!(&l.mixer, DecoderMixer::Linear(_))
                || matches!(&l.mixer, DecoderMixer::Attention(a) if a.gated || a.index.is_some())
                || matches!(&l.ffn, DecoderFfn::Experts)
                || l.shared.is_some()
                || l.experts.is_some()
        })
}

fn validate_hyper(label: &str, h: &DecoderHyper) -> Result<(), LoadError> {
    for (name, ty) in [("down", h.down.ty), ("up", h.up.ty)] {
        if !is_supported_weight(ty) {
            return Err(LoadError::Unsupported(format!("{label} hyper {name}: unsupported type {ty:?}")));
        }
    }
    if let Some(inj) = h.inject {
        if !is_supported_weight(inj.ty) {
            return Err(LoadError::Unsupported(format!("{label} hyper inject: unsupported type {:?}", inj.ty)));
        }
    }
    Ok(())
}

fn validate_entry(label: &str, e: &DecoderEntry) -> Result<(), LoadError> {
    match e {
        DecoderEntry::Norm(_) => Ok(()),
        DecoderEntry::Hyper(h) => validate_hyper(label, h),
    }
}

fn validate_linear(i: usize, lin: &DecoderLinear) -> Result<(), LoadError> {
    let hd = lin.shape.head_dim;
    if hd == 0 || hd > 128 || !hd.is_multiple_of(32) {
        return Err(LoadError::Unsupported(format!("layer {i}: DeltaNet head_dim must be 32/64/96/128, got {hd}")));
    }
    for (name, ty) in [("qkv", lin.qkv.ty), ("gate", lin.gate.ty), ("beta", lin.beta.ty), ("alpha", lin.alpha.ty), ("out", lin.out.ty)] {
        if !is_supported_weight(ty) {
            return Err(LoadError::Unsupported(format!("layer {i} linear {name}: unsupported type {ty:?}")));
        }
    }
    if let Some(ng) = &lin.ngrams {
        for (name, ty) in [("key", ng.key.ty), ("value", ng.value.ty)] {
            if !is_supported_weight(ty) {
                return Err(LoadError::Unsupported(format!("layer {i} ngram {name}: unsupported type {ty:?}")));
            }
        }
    }
    Ok(())
}

fn validate_indexer(i: usize, idx: &DecoderIndexer) -> Result<(), LoadError> {
    for (name, ty) in [("q", idx.q.ty), ("k", idx.k.ty)] {
        if !is_supported_weight(ty) {
            return Err(LoadError::Unsupported(format!("layer {i} indexer {name}: unsupported type {ty:?}")));
        }
    }
    Ok(())
}

fn validate_shared(i: usize, s: &DecoderShared) -> Result<(), LoadError> {
    for (name, ty) in [("gate", s.gate.ty), ("up", s.up.ty), ("down", s.down.ty)] {
        if !is_supported_weight(ty) {
            return Err(LoadError::Unsupported(format!("layer {i} shared {name}: unsupported type {ty:?}")));
        }
    }
    Ok(())
}

/// Validates that `dec` fits the CUDA graph backend (dense MVP + Qwen4 hybrid MoE / DeltaNet / sparse attention).
pub fn validate_decoder(dec: &Decoder) -> Result<(), LoadError> {
    if dec.streams == 0 {
        return Err(LoadError::Unsupported("CUDA graph received 0 streams".into()));
    }
    if dec.n_embd == 0 || dec.n_head == 0 || dec.n_head_kv == 0 || dec.head_dim == 0 || dec.views.is_empty() {
        return Err(LoadError::Unsupported("CUDA graph received degenerate model dimensions".into()));
    }
    if dec.n_ff == 0 && !dec.layers.iter().all(|l| matches!(l.ffn, DecoderFfn::Experts)) {
        return Err(LoadError::Unsupported("CUDA graph received n_ff == 0 on dense layer".into()));
    }
    validate_entry("out", &dec.out_entry)?;
    if !is_supported_weight(dec.out.ty) {
        return Err(LoadError::Unsupported(format!("CUDA graph does not support output type {:?}", dec.out.ty)));
    }
    for (i, layer) in dec.layers.iter().enumerate() {
        validate_entry(&format!("layer {i} mixer"), &layer.mixer_entry)?;
        validate_entry(&format!("layer {i} ffn"), &layer.ffn_entry)?;
        match &layer.mixer {
            DecoderMixer::Attention(a) => {
                for (name, ty) in [("wq", a.wq.ty), ("wk", a.wk.ty), ("wv", a.wv.ty), ("wo", a.wo.ty)] {
                    if !is_supported_weight(ty) {
                        return Err(LoadError::Unsupported(format!("layer {i} {name}: unsupported type {ty:?}")));
                    }
                }
                if let Some(idx) = &a.index {
                    validate_indexer(i, idx)?;
                }
            }
            DecoderMixer::Linear(lin) => validate_linear(i, lin)?,
        }
        match &layer.ffn {
            DecoderFfn::Dense { gate, up, down } => {
                for (name, ty) in [("gate", gate.ty), ("up", up.ty), ("down", down.ty)] {
                    if !is_supported_weight(ty) {
                        return Err(LoadError::Unsupported(format!("layer {i} {name}: unsupported type {ty:?}")));
                    }
                }
            }
            DecoderFfn::Experts => {
                if let Some(exp) = &layer.experts {
                    if !is_supported_weight(exp.router.ty) {
                        return Err(LoadError::Unsupported(format!("layer {i} router: unsupported type {:?}", exp.router.ty)));
                    }
                    qwen4::ExpertLayout::from_decoder(exp, dec.n_embd).map_err(LoadError::Unsupported)?;
                }
            }
        }
        if let Some(sh) = &layer.shared {
            validate_shared(i, sh)?;
        }
    }
    Ok(())
}

/// Opens the CUDA whole-token `GraphDevice` on device ordinal `sel` (`""` or `"auto"` = 0).
pub fn open(sel: &str) -> Result<Arc<dyn GraphDevice>, String> {
    let api = Arc::new(GraphApi::load()?);
    let ord: c_int = match sel.trim() {
        "" | "auto" => 0,
        s => s.parse().map_err(|_| format!("no CUDA device '{s}'"))?,
    };
    // SAFETY: documented driver calls; `CudaGraphDevice` destroys `ctx` on drop.
    unsafe {
        if (api.init)(0) != 0 {
            return Err("cuInit failed".into());
        }
        let mut n = 0;
        if (api.device_get_count)(&mut n) != 0 {
            return Err("cuDeviceGetCount failed".into());
        }
        if ord < 0 || ord >= n {
            return Err(format!("no CUDA device '{sel}' ({n} found)"));
        }
        let name = api.device_name(ord).ok_or("cuDeviceGetName failed")?;
        let mut dev = 0;
        if (api.device_get)(&mut dev, ord) != 0 {
            return Err("cuDeviceGet failed".into());
        }
        // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, MINOR = 76.
        let (mut major, mut minor) = (5 as c_int, 2 as c_int);
        let cc = if (api.device_get_attribute)(&mut major, 75, dev) == 0 && (api.device_get_attribute)(&mut minor, 76, dev) == 0 {
            (major as u32) * 10 + (minor as u32)
        } else {
            52
        };
        let use_dp4a = cc >= 61 && std::env::var_os("DRAGGY_CUDA_NO_DP4A").is_none();
        let mut ctx = std::ptr::null_mut();
        if (api.ctx_create)(&mut ctx, 0, dev) != 0 {
            return Err("cuCtxCreate failed".into());
        }
        let (mut free, mut total) = (0usize, 0usize);
        if (api.mem_get_info)(&mut free, &mut total) != 0 {
            let _ = (api.ctx_destroy)(ctx);
            return Err("cuMemGetInfo failed".into());
        }
        let ov = std::env::var("DRAGGY_VRAM_MB").ok();
        let budget = vram_budget_bytes(ov.as_deref(), free);
        let ctx = Arc::new(CudaCtx { api: api.clone(), raw: ctx });
        Ok(Arc::new(CudaGraphDevice { api, ctx, name, cc, use_dp4a, budget, lock: Mutex::new(()) }))
    }
}

/// Refcounted CUDA context handle so models and sessions outlive the `CudaGraphDevice`.
struct CudaCtx {
    api: Arc<GraphApi>,
    raw: *mut c_void,
}

// SAFETY: driver context is serialized by the owner's `Mutex` and destroyed once when dropped.
unsafe impl Send for CudaCtx {}
unsafe impl Sync for CudaCtx {}

impl Drop for CudaCtx {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was created by `open` and no references remain.
        unsafe {
            let _ = (self.api.ctx_destroy)(self.raw);
        }
    }
}

pub struct CudaGraphDevice {
    api: Arc<GraphApi>,
    ctx: Arc<CudaCtx>,
    name: String,
    cc: u32,
    use_dp4a: bool,
    budget: usize,
    lock: Mutex<()>,
}

// SAFETY: driver context is serialized via `lock` and kept alive by `Arc<CudaCtx>`.
unsafe impl Send for CudaGraphDevice {}
unsafe impl Sync for CudaGraphDevice {}

#[derive(Clone, Copy)]
struct DevWeight {
    ptr: DevPtr,
    ty: GgmlType,
    rows: usize,
    cols: usize,
}

struct DevView {
    inv_freq: DevPtr,
    n_rot: usize,
    rope_mscale: f32,
    window: u32,
}

struct DevLayer {
    attn_norm: DevPtr,
    wq: DevWeight,
    wk: DevWeight,
    wv: DevWeight,
    wo: DevWeight,
    q_norm: Option<DevPtr>,
    k_norm: Option<DevPtr>,
    attn_post_norm: Option<DevPtr>,
    view: usize,
    ffn_norm: DevPtr,
    gate: DevWeight,
    up: DevWeight,
    down: DevWeight,
    ffn_post_norm: Option<DevPtr>,
}

struct DevHyper {
    norm: DevPtr,
    down: DevWeight,
    up: DevWeight,
    #[allow(dead_code)]
    inject: Option<DevWeight>,
}

enum DevEntry {
    Norm(DevPtr),
    Hyper(DevHyper),
}

#[allow(dead_code)]
struct DevNgrams {
    key: DevWeight,
    value: DevWeight,
    norm_key: DevPtr,
    norm_query: DevPtr,
    norm_conv: DevPtr,
    conv: DevPtr,
    kernel: usize,
    apart: usize,
}

struct DevLinear {
    shape: infer_core::graph::LinearShape,
    qkv: DevWeight,
    gate: DevWeight,
    beta: DevWeight,
    alpha: DevWeight,
    decay: DevPtr,
    conv: DevPtr,
    norm: DevPtr,
    out: DevWeight,
    sigmoid_gate: bool,
    ngrams: Option<Box<DevNgrams>>,
}

#[allow(dead_code)]
struct DevIndexer {
    heads: usize,
    dim: usize,
    block: usize,
    keep: usize,
    q: DevWeight,
    k: DevWeight,
    q_norm: DevPtr,
    k_norm: DevPtr,
    turns: DevPtr,
}

struct DevShared {
    gate: DevWeight,
    up: DevWeight,
    down: DevWeight,
    #[allow(dead_code)]
    gate_s: Option<DevPtr>,
}

#[allow(dead_code)]
struct DevMoe {
    router: DevWeight,
    bias: Option<DevPtr>,
    bias_host: Option<Vec<f32>>,
    layout: qwen4::ExpertLayout,
    n_expert: usize,
    n_expert_used: usize,
    sigmoid: bool,
    norm_w: bool,
    scale: f32,
    n_group: usize,
    group_used: usize,
}

enum ExtMixer {
    Attention {
        wq: DevWeight,
        wk: DevWeight,
        wv: DevWeight,
        wo: DevWeight,
        #[allow(dead_code)]
        gated: bool,
        q_norm: Option<DevPtr>,
        k_norm: Option<DevPtr>,
        view: usize,
        #[allow(dead_code)]
        index: Option<DevIndexer>,
    },
    Linear(DevLinear),
}

enum ExtFfn {
    Dense { gate: DevWeight, up: DevWeight, down: DevWeight },
    Experts,
}

struct ExtLayer {
    mixer_entry: DevEntry,
    mixer: ExtMixer,
    attn_post_norm: Option<DevPtr>,
    ffn_entry: DevEntry,
    ffn: ExtFfn,
    shared: Option<DevShared>,
    moe: Option<DevMoe>,
    ffn_post_norm: Option<DevPtr>,
}

struct DevMtp {
    #[allow(dead_code)]
    dense_pool: DevPool,
    #[allow(dead_code)]
    experts_pool: DevPool,
    experts_base: DevPtr,
    expert_stride: usize,
    enorm: DevPtr,
    hnorm: DevPtr,
    eh_proj: DevWeight,
    hc_head: DevHyper,
    attn_entry: DevHyper,
    ffn_entry: DevHyper,
    wq: DevWeight,
    wk: DevWeight,
    wv: DevWeight,
    wo: DevWeight,
    gated: bool,
    q_norm: Option<DevPtr>,
    k_norm: Option<DevPtr>,
    index: Option<DevIndexer>,
    shared: Option<DevShared>,
    moe: DevMoe,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
}

struct MtpSessionState {
    #[allow(dead_code)]
    kv_pool: DevPool,
    kv: KvCache,
    idx_state: Option<IndexerLayerState>,
    #[allow(dead_code)]
    buf_pool: DevPool,
    h_nextn: DevPtr,
    h_draft: DevPtr,
    e_buf: DevPtr,
    hnorm_buf: DevPtr,
    eh_buf: DevPtr,
    delta_snaps: Vec<mtp::DeltaSnapshot>,
    snap_pos: Vec<usize>,
    verify_snaps: bool,
    h_ready: bool,
}

struct LoadedModel {
    api: Arc<GraphApi>,
    name: String,
    budget: usize,
    dense_bytes: usize,
    #[allow(dead_code)]
    pool: DevPool,
    ctx: Arc<CudaCtx>,
    capture_api: Option<Arc<GraphCaptureApi>>,
    ops: Ops,
    attn: AttentionOps,
    matmul: MatmulOps,
    f16_mma_glu: matmul_f16_mma::F16MmaMatmul,
    gemv_fused: gemv::GemvFast,
    hyper: Option<hyper::HyperOps>,
    deltanet: Option<deltanet::DeltaNetOps>,
    ngram: Option<ngram::NgramOps>,
    indexer: Option<indexer::IndexerOps>,
    mtp_ops: Option<mtp::MtpOps>,
    mtp: Option<DevMtp>,
    use_fused_gemv: bool,
    use_gemv_add: bool,
    use_fused_add_norm: bool,
    use_fused_prefill_glu: bool,
    use_fused_rope: bool,
    streams: usize,
    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_vocab: usize,
    eps: f32,
    attn_scale: f32,
    attn_softcap: f32,
    halves: bool,
    gelu: bool,
    query_growth: Option<QueryGrowth>,
    views: Vec<DevView>,
    layers: Vec<DevLayer>,
    ext_layers: Vec<ExtLayer>,
    ext_out_entry: Option<DevEntry>,
    has_ngrams: bool,
    max_expert_bytes: usize,
    out_norm: DevPtr,
    out: DevWeight,
    lock: Mutex<()>,
}

// SAFETY: all GPU launches serialize through `lock` with `ctx` made current.
unsafe impl Send for LoadedModel {}
unsafe impl Sync for LoadedModel {}

fn f32_bytes(s: &[f32]) -> &[u8] {
    // SAFETY: f32 slice is initialized POD bytes.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast(), std::mem::size_of_val(s)) }
}

fn f32_bytes_mut(s: &mut [f32]) -> &mut [u8] {
    // SAFETY: f32 slice is initialized POD bytes with exclusive access.
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast(), std::mem::size_of_val(s)) }
}

fn aligned(bytes: usize) -> Result<usize, LoadError> {
    align_up(bytes.max(1), ALIGN).ok_or_else(|| LoadError::Unsupported("weight size overflow".into()))
}

fn add_bytes(total: &mut usize, b: usize) -> Result<(), LoadError> {
    *total = total.checked_add(aligned(b)?).ok_or_else(|| LoadError::Unsupported("weight size overflow".into()))?;
    Ok(())
}

fn add_entry_bytes(total: &mut usize, e: &DecoderEntry) -> Result<(), LoadError> {
    match e {
        DecoderEntry::Norm(s) => add_bytes(total, std::mem::size_of_val(*s)),
        DecoderEntry::Hyper(h) => {
            add_bytes(total, std::mem::size_of_val(h.norm))?;
            add_bytes(total, h.down.data.len())?;
            add_bytes(total, h.up.data.len())?;
            if let Some(inj) = h.inject {
                add_bytes(total, inj.data.len())?;
            }
            Ok(())
        }
    }
}

fn weight_bytes(dec: &Decoder) -> Result<usize, LoadError> {
    let mut total = 0usize;
    add_bytes(&mut total, dec.out.data.len())?;
    add_entry_bytes(&mut total, &dec.out_entry)?;
    for v in &dec.views {
        add_bytes(&mut total, std::mem::size_of_val(v.inv_freq))?;
    }
    for l in &dec.layers {
        add_entry_bytes(&mut total, &l.mixer_entry)?;
        add_entry_bytes(&mut total, &l.ffn_entry)?;
        match &l.mixer {
            DecoderMixer::Attention(a) => {
                for w in [a.wq, a.wk, a.wv, a.wo] {
                    add_bytes(&mut total, w.data.len())?;
                }
                if let Some(s) = a.q_norm {
                    add_bytes(&mut total, std::mem::size_of_val(s))?;
                }
                if let Some(s) = a.k_norm {
                    add_bytes(&mut total, std::mem::size_of_val(s))?;
                }
                if let Some(idx) = &a.index {
                    add_bytes(&mut total, idx.q.data.len())?;
                    add_bytes(&mut total, idx.k.data.len())?;
                    add_bytes(&mut total, std::mem::size_of_val(idx.q_norm))?;
                    add_bytes(&mut total, std::mem::size_of_val(idx.k_norm))?;
                    add_bytes(&mut total, std::mem::size_of_val(idx.turns))?;
                }
            }
            DecoderMixer::Linear(lin) => {
                for w in [lin.qkv, lin.gate, lin.beta, lin.alpha, lin.out] {
                    add_bytes(&mut total, w.data.len())?;
                }
                add_bytes(&mut total, std::mem::size_of_val(lin.decay_bias))?;
                add_bytes(&mut total, std::mem::size_of_val(lin.decay))?;
                add_bytes(&mut total, std::mem::size_of_val(lin.conv))?;
                add_bytes(&mut total, std::mem::size_of_val(lin.norm))?;
                if let Some(ng) = &lin.ngrams {
                    add_bytes(&mut total, ng.key.data.len())?;
                    add_bytes(&mut total, ng.value.data.len())?;
                    add_bytes(&mut total, std::mem::size_of_val(ng.norm_key))?;
                    add_bytes(&mut total, std::mem::size_of_val(ng.norm_query))?;
                    add_bytes(&mut total, std::mem::size_of_val(ng.norm_conv))?;
                    add_bytes(&mut total, std::mem::size_of_val(ng.conv))?;
                }
            }
        }
        if let DecoderFfn::Dense { gate, up, down } = &l.ffn {
            for w in [gate, up, down] {
                add_bytes(&mut total, w.data.len())?;
            }
        }
        if let Some(sh) = &l.shared {
            for w in [sh.gate, sh.up, sh.down] {
                add_bytes(&mut total, w.data.len())?;
            }
            if let Some(gs) = sh.gate_s {
                add_bytes(&mut total, std::mem::size_of_val(gs))?;
            }
        }
        if let Some(exp) = &l.experts {
            add_bytes(&mut total, exp.router.data.len())?;
            if let Some(b) = exp.bias {
                add_bytes(&mut total, std::mem::size_of_val(b))?;
            }
        }
        if let Some(s) = l.attn_post_norm {
            add_bytes(&mut total, std::mem::size_of_val(s))?;
        }
        if let Some(s) = l.ffn_post_norm {
            add_bytes(&mut total, std::mem::size_of_val(s))?;
        }
    }
    Ok(total)
}

impl GraphDevice for CudaGraphDevice {
    fn load(&self, dec: &Decoder) -> Result<Arc<dyn GraphModel>, LoadError> {
        validate_decoder(dec)?;
        let total = weight_bytes(dec)?;
        if total > self.budget {
            return Err(LoadError::Unsupported(format!(
                "model weights ({} MiB) exceed CUDA VRAM budget ({} MiB)",
                total >> 20,
                self.budget >> 20
            )));
        }
        let _guard = self.lock.lock().map_err(|_| LoadError::Lost("CUDA device lock poisoned".into()))?;
        // SAFETY: `self.ctx.raw` is valid and serialized by `self.lock`.
        unsafe {
            if (self.api.ctx_set_current)(self.ctx.raw) != 0 {
                return Err(LoadError::Lost("cuCtxSetCurrent failed".into()));
            }
            let mut pool = DevPool::new(self.api.clone(), self.ctx.raw, total).map_err(LoadError::Unsupported)?;
            let stream = Stream::new(self.api.clone(), self.ctx.raw).map_err(LoadError::Unsupported)?;
            loading::expect(total as u64);
            let upload_bytes = |pool: &mut DevPool, bytes: &[u8]| -> Result<DevPtr, LoadError> {
                let ptr = pool.alloc(bytes.len()).ok_or_else(|| LoadError::Unsupported("out of VRAM uploading weights".into()))?;
                stream.htod_async(ptr, bytes).map_err(LoadError::Unsupported)?;
                let padded = align_up(bytes.len(), ALIGN).unwrap_or(bytes.len());
                loading::add(padded as u64);
                Ok(ptr)
            };
            let upload_w = |pool: &mut DevPool, w: &Weight| -> Result<DevWeight, LoadError> {
                let ptr = upload_bytes(pool, w.data)?;
                Ok(DevWeight { ptr, ty: w.ty, rows: w.rows, cols: w.cols })
            };
            let upload_opt_f32 = |pool: &mut DevPool, s: Option<&[f32]>| -> Result<Option<DevPtr>, LoadError> {
                match s {
                    Some(v) => Ok(Some(upload_bytes(pool, f32_bytes(v))?)),
                    None => Ok(None),
                }
            };

            let mut views = Vec::with_capacity(dec.views.len());
            for v in &dec.views {
                views.push(DevView {
                    inv_freq: upload_bytes(&mut pool, f32_bytes(v.inv_freq))?,
                    n_rot: v.inv_freq.len() * 2,
                    rope_mscale: v.rope_mscale,
                    window: v.window.unwrap_or(0) as u32,
                });
            }
            let extended = is_extended_decoder(dec);
            let mut layers = Vec::with_capacity(if extended { 0 } else { dec.layers.len() });
            let mut ext_layers = Vec::with_capacity(if extended { dec.layers.len() } else { 0 });
            let mut has_ngrams = false;
            let mut has_indexer = false;
            let mut max_expert_bytes = 0usize;
            let mut delta_head_dim: Option<usize> = None;
            let mut need_hyper = dec.streams > 1;
            let mut ext_out_entry: Option<DevEntry> = None;
            let mut out_norm: DevPtr = 0;

            let upload_entry = |pool: &mut DevPool, e: &DecoderEntry| -> Result<DevEntry, LoadError> {
                match e {
                    DecoderEntry::Norm(s) => Ok(DevEntry::Norm(upload_bytes(pool, f32_bytes(s))?)),
                    DecoderEntry::Hyper(h) => Ok(DevEntry::Hyper(DevHyper {
                        norm: upload_bytes(pool, f32_bytes(h.norm))?,
                        down: upload_w(pool, &h.down)?,
                        up: upload_w(pool, &h.up)?,
                        inject: match h.inject {
                            Some(inj) => Some(upload_w(pool, &inj)?),
                            None => None,
                        },
                    })),
                }
            };

            if !extended {
                for l in &dec.layers {
                    let DecoderEntry::Norm(an) = l.mixer_entry else { unreachable!() };
                    let DecoderEntry::Norm(fnm) = l.ffn_entry else { unreachable!() };
                    let DecoderMixer::Attention(a) = &l.mixer else { unreachable!() };
                    let DecoderFfn::Dense { gate, up, down } = &l.ffn else { unreachable!() };
                    layers.push(DevLayer {
                        attn_norm: upload_bytes(&mut pool, f32_bytes(an))?,
                        wq: upload_w(&mut pool, &a.wq)?,
                        wk: upload_w(&mut pool, &a.wk)?,
                        wv: upload_w(&mut pool, &a.wv)?,
                        wo: upload_w(&mut pool, &a.wo)?,
                        q_norm: upload_opt_f32(&mut pool, a.q_norm)?,
                        k_norm: upload_opt_f32(&mut pool, a.k_norm)?,
                        attn_post_norm: upload_opt_f32(&mut pool, l.attn_post_norm)?,
                        view: a.view,
                        ffn_norm: upload_bytes(&mut pool, f32_bytes(fnm))?,
                        gate: upload_w(&mut pool, gate)?,
                        up: upload_w(&mut pool, up)?,
                        down: upload_w(&mut pool, down)?,
                        ffn_post_norm: upload_opt_f32(&mut pool, l.ffn_post_norm)?,
                    });
                }
                let DecoderEntry::Norm(on) = dec.out_entry else { unreachable!() };
                out_norm = upload_bytes(&mut pool, f32_bytes(on))?;
            } else {
                for l in &dec.layers {
                    if matches!(l.mixer_entry, DecoderEntry::Hyper(_)) || matches!(l.ffn_entry, DecoderEntry::Hyper(_)) {
                        need_hyper = true;
                    }
                    let mixer_entry = upload_entry(&mut pool, &l.mixer_entry)?;
                    let ffn_entry = upload_entry(&mut pool, &l.ffn_entry)?;
                    let mixer = match &l.mixer {
                        DecoderMixer::Attention(a) => {
                            let index = if let Some(idx) = &a.index {
                                has_indexer = true;
                                Some(DevIndexer {
                                    heads: idx.heads,
                                    dim: idx.dim,
                                    block: idx.block,
                                    keep: idx.keep,
                                    q: upload_w(&mut pool, &idx.q)?,
                                    k: upload_w(&mut pool, &idx.k)?,
                                    q_norm: upload_bytes(&mut pool, f32_bytes(idx.q_norm))?,
                                    k_norm: upload_bytes(&mut pool, f32_bytes(idx.k_norm))?,
                                    turns: upload_bytes(&mut pool, f32_bytes(idx.turns))?,
                                })
                            } else {
                                None
                            };
                            ExtMixer::Attention {
                                wq: upload_w(&mut pool, &a.wq)?,
                                wk: upload_w(&mut pool, &a.wk)?,
                                wv: upload_w(&mut pool, &a.wv)?,
                                wo: upload_w(&mut pool, &a.wo)?,
                                gated: a.gated,
                                q_norm: upload_opt_f32(&mut pool, a.q_norm)?,
                                k_norm: upload_opt_f32(&mut pool, a.k_norm)?,
                                view: a.view,
                                index,
                            }
                        }
                        DecoderMixer::Linear(lin) => {
                            delta_head_dim.get_or_insert(lin.shape.head_dim);
                            let mut decay_pair = Vec::with_capacity(lin.decay_bias.len() + lin.decay.len());
                            decay_pair.extend_from_slice(lin.decay_bias);
                            decay_pair.extend_from_slice(lin.decay);
                            let ngrams = if let Some(ng) = &lin.ngrams {
                                has_ngrams = true;
                                Some(Box::new(DevNgrams {
                                    key: upload_w(&mut pool, &ng.key)?,
                                    value: upload_w(&mut pool, &ng.value)?,
                                    norm_key: upload_bytes(&mut pool, f32_bytes(ng.norm_key))?,
                                    norm_query: upload_bytes(&mut pool, f32_bytes(ng.norm_query))?,
                                    norm_conv: upload_bytes(&mut pool, f32_bytes(ng.norm_conv))?,
                                    conv: upload_bytes(&mut pool, f32_bytes(ng.conv))?,
                                    kernel: ng.kernel,
                                    apart: ng.apart,
                                }))
                            } else {
                                None
                            };
                            ExtMixer::Linear(DevLinear {
                                shape: lin.shape,
                                qkv: upload_w(&mut pool, &lin.qkv)?,
                                gate: upload_w(&mut pool, &lin.gate)?,
                                beta: upload_w(&mut pool, &lin.beta)?,
                                alpha: upload_w(&mut pool, &lin.alpha)?,
                                decay: upload_bytes(&mut pool, f32_bytes(&decay_pair))?,
                                conv: upload_bytes(&mut pool, f32_bytes(lin.conv))?,
                                norm: upload_bytes(&mut pool, f32_bytes(lin.norm))?,
                                out: upload_w(&mut pool, &lin.out)?,
                                sigmoid_gate: lin.sigmoid_gate,
                                ngrams,
                            })
                        }
                    };
                    let ffn = match &l.ffn {
                        DecoderFfn::Dense { gate, up, down } => ExtFfn::Dense {
                            gate: upload_w(&mut pool, gate)?,
                            up: upload_w(&mut pool, up)?,
                            down: upload_w(&mut pool, down)?,
                        },
                        DecoderFfn::Experts => ExtFfn::Experts,
                    };
                    let shared = if let Some(sh) = &l.shared {
                        Some(DevShared {
                            gate: upload_w(&mut pool, &sh.gate)?,
                            up: upload_w(&mut pool, &sh.up)?,
                            down: upload_w(&mut pool, &sh.down)?,
                            gate_s: upload_opt_f32(&mut pool, sh.gate_s)?,
                        })
                    } else {
                        None
                    };
                    let moe = if let Some(exp) = &l.experts {
                        let layout = qwen4::ExpertLayout::from_decoder(exp, dec.n_embd).map_err(LoadError::Unsupported)?;
                        max_expert_bytes = max_expert_bytes.max(layout.slot_bytes);
                        Some(DevMoe {
                            router: upload_w(&mut pool, &exp.router)?,
                            bias: upload_opt_f32(&mut pool, exp.bias)?,
                            bias_host: exp.bias.map(|b| b.to_vec()),
                            layout,
                            n_expert: exp.n_expert,
                            n_expert_used: exp.n_expert_used,
                            sigmoid: exp.sigmoid,
                            norm_w: exp.norm_w,
                            scale: exp.scale,
                            n_group: exp.n_group,
                            group_used: exp.group_used,
                        })
                    } else {
                        None
                    };
                    ext_layers.push(ExtLayer {
                        mixer_entry,
                        mixer,
                        attn_post_norm: upload_opt_f32(&mut pool, l.attn_post_norm)?,
                        ffn_entry,
                        ffn,
                        shared,
                        moe,
                        ffn_post_norm: upload_opt_f32(&mut pool, l.ffn_post_norm)?,
                    });
                }
                if matches!(dec.out_entry, DecoderEntry::Hyper(_)) {
                    need_hyper = true;
                }
                ext_out_entry = Some(upload_entry(&mut pool, &dec.out_entry)?);
            }
            let out = upload_w(&mut pool, &dec.out)?;
            stream.sync().map_err(LoadError::Unsupported)?;

            let ops = Ops::new(self.api.clone()).map_err(LoadError::Unsupported)?;
            let attn = AttentionOps::new(self.api.clone()).map_err(LoadError::Unsupported)?;
            let matmul = MatmulOps::with_mma(self.api.clone(), self.cc, self.use_dp4a);
            let f16_mma_glu = matmul_f16_mma::F16MmaMatmul::new(self.api.clone(), self.cc);
            let gemv_fused = gemv::GemvFast::new(self.api.clone());
            let hyper = if need_hyper { Some(hyper::HyperOps::new(self.api.clone()).map_err(LoadError::Unsupported)?) } else { None };
            let deltanet = if let Some(hd) = delta_head_dim {
                Some(deltanet::DeltaNetOps::new(self.api.clone(), hd).map_err(LoadError::Unsupported)?)
            } else {
                None
            };
            let ngram = if has_ngrams { Some(ngram::NgramOps::new(self.api.clone()).map_err(LoadError::Unsupported)?) } else { None };
            let indexer = if has_indexer {
                Some(indexer::IndexerOps::with_cc(self.api.clone(), self.cc).map_err(LoadError::Unsupported)?)
            } else {
                None
            };
            let (mtp_ops, mtp) =
                if extended && std::env::var_os("DRAGGY_CUDA_MTP").is_some() && std::env::var_os("DRAGGY_CUDA_NO_MTP").is_none() {
                    if let (Some(ml), true) = (dec.mtp.as_deref(), indexer.is_some()) {
                        if let (
                            DecoderMixer::Attention(a),
                            DecoderEntry::Hyper(hc_h),
                            DecoderEntry::Hyper(ae),
                            DecoderEntry::Hyper(fe),
                            Some(ed),
                        ) = (&ml.layer.mixer, &ml.hc_head, &ml.layer.mixer_entry, &ml.layer.ffn_entry, ml.experts.as_ref())
                        {
                            let layout = qwen4::ExpertLayout::from_decoder(ed, dec.n_embd).map_err(LoadError::Unsupported)?;
                            let exp_stride = align_up(layout.slot_bytes.max(1), ALIGN).unwrap_or(layout.slot_bytes);
                            let exp_total = exp_stride.saturating_mul(ed.n_expert);
                            let mut d_need = 0usize;
                            let mut add_d = |b: usize| {
                                d_need = d_need.saturating_add(align_up(b.max(1), ALIGN).unwrap_or(b));
                            };
                            add_d(f32_bytes(ml.enorm).len());
                            add_d(f32_bytes(ml.hnorm).len());
                            add_d(ml.eh_proj.data.len());
                            for h in [hc_h, ae, fe] {
                                add_d(f32_bytes(h.norm).len());
                                add_d(h.down.data.len());
                                add_d(h.up.data.len());
                                if let Some(inj) = &h.inject {
                                    add_d(inj.data.len());
                                }
                            }
                            add_d(a.wq.data.len());
                            add_d(a.wk.data.len());
                            add_d(a.wv.data.len());
                            add_d(a.wo.data.len());
                            if let Some(s) = a.q_norm {
                                add_d(f32_bytes(s).len());
                            }
                            if let Some(s) = a.k_norm {
                                add_d(f32_bytes(s).len());
                            }
                            if let Some(idx) = &a.index {
                                add_d(idx.q.data.len());
                                add_d(idx.k.data.len());
                                add_d(f32_bytes(idx.q_norm).len());
                                add_d(f32_bytes(idx.k_norm).len());
                                add_d(f32_bytes(idx.turns).len());
                            }
                            if let Some(sh) = &ml.layer.shared {
                                add_d(sh.gate.data.len());
                                add_d(sh.up.data.len());
                                add_d(sh.down.data.len());
                                if let Some(gs) = sh.gate_s {
                                    add_d(f32_bytes(gs).len());
                                }
                            }
                            add_d(ed.router.data.len());
                            if let Some(b) = ed.bias {
                                add_d(f32_bytes(b).len());
                            }
                            let mut free_now = 0usize;
                            let mut total_now = 0usize;
                            let _ = (self.api.mem_get_info)(&mut free_now, &mut total_now);
                            let mtp_total = d_need.saturating_add(exp_total);
                            if mtp_total.saturating_add(256 << 20) <= free_now {
                                let mut dp = DevPool::new(self.api.clone(), self.ctx.raw, d_need).map_err(LoadError::Unsupported)?;
                                let mut ep = DevPool::new(self.api.clone(), self.ctx.raw, exp_total).map_err(LoadError::Unsupported)?;
                                let up_b = |p: &mut DevPool, b: &[u8]| -> Result<DevPtr, LoadError> {
                                    let ptr = p.alloc(b.len()).ok_or_else(|| LoadError::Unsupported("out of VRAM for MTP".into()))?;
                                    stream.htod_async(ptr, b).map_err(LoadError::Unsupported)?;
                                    Ok(ptr)
                                };
                                let up_w = |p: &mut DevPool, w: &Weight| -> Result<DevWeight, LoadError> {
                                    Ok(DevWeight { ptr: up_b(p, w.data)?, ty: w.ty, rows: w.rows, cols: w.cols })
                                };
                                let up_h = |p: &mut DevPool, h: &infer_core::graph::DecoderHyper| -> Result<DevHyper, LoadError> {
                                    Ok(DevHyper {
                                        norm: up_b(p, f32_bytes(h.norm))?,
                                        down: up_w(p, &h.down)?,
                                        up: up_w(p, &h.up)?,
                                        inject: match &h.inject {
                                            Some(inj) => Some(up_w(p, inj)?),
                                            None => None,
                                        },
                                    })
                                };
                                let enorm = up_b(&mut dp, f32_bytes(ml.enorm))?;
                                let hnorm = up_b(&mut dp, f32_bytes(ml.hnorm))?;
                                let eh_proj = up_w(&mut dp, &ml.eh_proj)?;
                                let hc_head = up_h(&mut dp, hc_h)?;
                                let attn_entry = up_h(&mut dp, ae)?;
                                let ffn_entry = up_h(&mut dp, fe)?;
                                let wq = up_w(&mut dp, &a.wq)?;
                                let wk = up_w(&mut dp, &a.wk)?;
                                let wv = up_w(&mut dp, &a.wv)?;
                                let wo = up_w(&mut dp, &a.wo)?;
                                let q_norm = match a.q_norm {
                                    Some(s) => Some(up_b(&mut dp, f32_bytes(s))?),
                                    None => None,
                                };
                                let k_norm = match a.k_norm {
                                    Some(s) => Some(up_b(&mut dp, f32_bytes(s))?),
                                    None => None,
                                };
                                let index = match &a.index {
                                    Some(idx) => Some(DevIndexer {
                                        heads: idx.heads,
                                        dim: idx.dim,
                                        block: idx.block,
                                        keep: idx.keep,
                                        q: up_w(&mut dp, &idx.q)?,
                                        k: up_w(&mut dp, &idx.k)?,
                                        q_norm: up_b(&mut dp, f32_bytes(idx.q_norm))?,
                                        k_norm: up_b(&mut dp, f32_bytes(idx.k_norm))?,
                                        turns: up_b(&mut dp, f32_bytes(idx.turns))?,
                                    }),
                                    None => None,
                                };
                                let shared = match &ml.layer.shared {
                                    Some(sh) => Some(DevShared {
                                        gate: up_w(&mut dp, &sh.gate)?,
                                        up: up_w(&mut dp, &sh.up)?,
                                        down: up_w(&mut dp, &sh.down)?,
                                        gate_s: match sh.gate_s {
                                            Some(gs) => Some(up_b(&mut dp, f32_bytes(gs))?),
                                            None => None,
                                        },
                                    }),
                                    None => None,
                                };
                                let moe = DevMoe {
                                    router: up_w(&mut dp, &ed.router)?,
                                    bias: match ed.bias {
                                        Some(b) => Some(up_b(&mut dp, f32_bytes(b))?),
                                        None => None,
                                    },
                                    bias_host: ed.bias.map(|b| b.to_vec()),
                                    layout,
                                    n_expert: ed.n_expert,
                                    n_expert_used: ed.n_expert_used,
                                    sigmoid: ed.sigmoid,
                                    norm_w: ed.norm_w,
                                    scale: ed.scale,
                                    n_group: ed.n_group,
                                    group_used: ed.group_used,
                                };
                                let experts_base =
                                    ep.alloc(exp_total).ok_or_else(|| LoadError::Unsupported("out of VRAM for MTP experts".into()))?;
                                let mut buf = Vec::new();
                                let mut handles = Handles::default();
                                for e in 0..ed.n_expert as u16 {
                                    qwen4::read_expert_bundle(ed, &mut handles, e, &layout, &mut buf).map_err(LoadError::Unsupported)?;
                                    let dst = experts_base + (e as usize * exp_stride) as u64;
                                    stream.htod_async(dst, &buf).map_err(LoadError::Unsupported)?;
                                }
                                stream.sync().map_err(LoadError::Unsupported)?;
                                let mo = mtp::MtpOps::new(self.api.clone()).map_err(LoadError::Unsupported)?;
                                (
                                    Some(mo),
                                    Some(DevMtp {
                                        dense_pool: dp,
                                        experts_pool: ep,
                                        experts_base,
                                        expert_stride: exp_stride,
                                        enorm,
                                        hnorm,
                                        eh_proj,
                                        hc_head,
                                        attn_entry,
                                        ffn_entry,
                                        wq,
                                        wk,
                                        wv,
                                        wo,
                                        gated: a.gated,
                                        q_norm,
                                        k_norm,
                                        index,
                                        shared,
                                        moe,
                                        n_head: ml.n_head,
                                        n_head_kv: ml.n_head_kv,
                                        head_dim: ml.head_dim,
                                    }),
                                )
                            } else {
                                (None, None)
                            }
                        } else {
                            (None, None)
                        }
                    } else {
                        (None, None)
                    }
                } else {
                    (None, None)
                };
            let use_fused_gemv = matmul.use_gemv() && std::env::var_os("DRAGGY_CUDA_NO_FUSED_GEMV").is_none();
            let use_gemv_add = matmul.use_gemv() && std::env::var_os("DRAGGY_CUDA_NO_GEMV_ADD").is_none();
            let use_fused_add_norm = use_gemv_add && dec.n_embd % 4 == 0 && std::env::var_os("DRAGGY_CUDA_NO_FUSED_ADD_NORM").is_none();
            let use_fused_prefill_glu = f16_mma_glu.is_available() && std::env::var_os("DRAGGY_CUDA_NO_FUSED_PREFILL_GLU").is_none();
            let use_fused_rope = std::env::var_os("DRAGGY_CUDA_NO_FUSED_ROPE").is_none();
            let capture_api = if std::env::var_os("DRAGGY_NO_CUGRAPH").is_none() && dec.query_growth.is_none() {
                GraphCaptureApi::load().map(Arc::new)
            } else {
                None
            };
            let mut mode = if matmul.use_f16_mma() {
                "f16-mma".to_string()
            } else if matmul.use_mma_tiled() {
                "mma-tiled".to_string()
            } else if matmul.use_mma() {
                "mma".to_string()
            } else if self.use_dp4a {
                "dp4a".to_string()
            } else {
                "sm_52".to_string()
            };
            if matmul.use_gemv() {
                mode.push_str("+gemv");
            }
            if capture_api.is_some() {
                mode.push_str("+cugraph");
            }
            if extended {
                mode.push_str("+qwen4");
            }
            if mtp.is_some() {
                mode.push_str("+mtp");
            }
            let mtp_bytes = mtp.as_ref().map_or(0usize, |dm| dm.dense_pool.capacity().saturating_add(dm.experts_pool.capacity()));
            Ok(Arc::new(ModelHandle(Arc::new(LoadedModel {
                api: self.api.clone(),
                name: format!("{} graph-{mode}", self.name),
                budget: self.budget.saturating_sub(total).saturating_sub(mtp_bytes),
                dense_bytes: total.saturating_add(mtp_bytes),
                pool,
                ctx: self.ctx.clone(),
                capture_api,
                ops,
                attn,
                matmul,
                f16_mma_glu,
                gemv_fused,
                hyper,
                deltanet,
                ngram,
                indexer,
                mtp_ops,
                mtp,
                use_fused_gemv,
                use_gemv_add,
                use_fused_add_norm,
                use_fused_prefill_glu,
                use_fused_rope,
                streams: dec.streams,
                n_embd: dec.n_embd,
                n_ff: dec.n_ff,
                n_head: dec.n_head,
                n_head_kv: dec.n_head_kv,
                head_dim: dec.head_dim,
                n_vocab: dec.n_vocab,
                eps: dec.eps,
                attn_scale: dec.attn_scale,
                attn_softcap: dec.attn_softcap,
                halves: dec.halves,
                gelu: dec.gelu,
                query_growth: dec.query_growth,
                views,
                layers,
                ext_layers,
                ext_out_entry,
                has_ngrams,
                max_expert_bytes,
                out_norm,
                out,
                lock: Mutex::new(()),
            }))))
        }
    }
}

struct ModelHandle(Arc<LoadedModel>);

impl GraphModel for ModelHandle {
    fn name(&self) -> String {
        self.0.name.clone()
    }

    fn session(&self, n_ctx: usize) -> Result<Box<dyn GraphSession>, String> {
        self.session_with_f16_kv(n_ctx, None)
    }

    fn session_with_f16_kv(&self, n_ctx: usize, f16_kv: Option<bool>) -> Result<Box<dyn GraphSession>, String> {
        let q8 = f16_kv.is_none() && attention::use_q8_kv();
        self.build_session(n_ctx, f16_kv, q8)
    }

    fn session_with_q8_kv(&self, n_ctx: usize) -> Result<Box<dyn GraphSession>, String> {
        self.build_session(n_ctx, None, true)
    }

    fn measure_kernels(&self) -> Result<Vec<StepTime>, String> {
        Ok(Vec::new())
    }
}

/// Whether the cache is q8_0, and whether it is f16. Where the kernels can't take q8_0, f16 comes closest to the size.
fn kv_format(head_dim: usize, q8_kv: bool, f16_kv: bool) -> (bool, bool) {
    let q8_ok = q8_kv && head_dim.is_multiple_of(32) && head_dim <= 256;
    (q8_ok, !q8_ok && (q8_kv || f16_kv))
}

impl ModelHandle {
    fn build_session(&self, n_ctx: usize, f16_kv: Option<bool>, q8_kv: bool) -> Result<Box<dyn GraphSession>, String> {
        let m = &self.0;
        let default_f16 = if !m.ext_layers.is_empty() { std::env::var_os("DRAGGY_KV_F32").is_none() } else { attention::use_f16_kv() };
        let q8_kv = q8_kv || (!m.ext_layers.is_empty() && attention::use_q8_kv());
        let (q8_ok, f16) = kv_format(m.head_dim, q8_kv, f16_kv.unwrap_or(default_f16));
        if q8_kv && !q8_ok {
            log::warn!("cuda: heads of {} values can't have a q8_0 cache, so it is f16", m.head_dim);
        }
        let n_layers = if m.ext_layers.is_empty() { m.layers.len() } else { m.ext_layers.len() };
        let kv_need = if q8_ok {
            attention::kv_total_bytes_q8_0(n_layers, n_ctx, m.n_head_kv, m.head_dim)
        } else {
            kv_total_bytes_for(n_layers, n_ctx, m.n_head_kv, m.head_dim, f16)
        }
        .ok_or("KV cache size overflow")?;
        let qd = m.n_head * m.head_dim;
        let kvd = m.n_head_kv * m.head_dim;
        let mut s_embd = m.n_embd;
        let mut s_qd = qd;
        let mut s_kvd = kvd;
        let mut s_ff = m.n_ff.max(1);
        for l in &m.ext_layers {
            s_embd = s_embd.max(m.streams * m.n_embd);
            match &l.mixer {
                ExtMixer::Attention { wq, wk, wv, .. } => {
                    s_qd = s_qd.max(wq.rows).max(m.streams * m.n_embd);
                    s_kvd = s_kvd.max(wk.rows).max(wv.rows);
                }
                ExtMixer::Linear(lin) => {
                    s_qd = s_qd.max(lin.qkv.rows).max(m.streams * m.n_embd);
                    s_kvd = s_kvd.max(lin.beta.rows).max(lin.alpha.rows);
                    s_ff = s_ff.max(lin.gate.rows).max(m.streams * m.n_embd);
                    if let Some(ng) = &lin.ngrams {
                        s_kvd = s_kvd.max(ng.key.rows).max(ng.value.rows);
                        s_ff = s_ff.max(ng.key.rows);
                    }
                }
            }
            if let Some(sh) = &l.shared {
                s_ff = s_ff.max(sh.gate.rows).max(sh.up.rows);
            }
            if let Some(moe) = &l.moe {
                s_ff = s_ff.max(moe.n_expert).max(moe.layout.expert_rows * moe.n_expert_used);
            }
        }
        let ov = std::env::var("DRAGGY_CUDA_MAX_BATCH").ok();
        let (max_batch, scratch, need) = choose_max_batch(m.budget, kv_need, s_embd, s_qd, s_kvd, s_ff, m.n_vocab, ov.as_deref())?;
        let _guard = m.lock.lock().map_err(|_| "CUDA model lock poisoned".to_string())?;
        // SAFETY: `m.ctx.raw` is valid and serialized by `m.lock`.
        unsafe {
            if (m.api.ctx_set_current)(m.ctx.raw) != 0 {
                return Err("cuCtxSetCurrent failed".into());
            }
            let mut pool = DevPool::new(m.api.clone(), m.ctx.raw, need + 512)?;
            let stream = Stream::new(m.api.clone(), m.ctx.raw)?;
            let kv = if q8_ok {
                KvCache::new_q8_0(&mut pool, n_layers, n_ctx, m.n_head_kv, m.head_dim)?
            } else {
                KvCache::new_with_dtype(&mut pool, n_layers, n_ctx, m.n_head_kv, m.head_dim, f16)?
            };
            let alloc = |p: &mut DevPool, b: usize| p.alloc(b).ok_or_else(|| "out of VRAM allocating scratch".to_string());
            let (x, norm, q, k, v, attn_out, proj, gate, up, ffn_mid, logits, q8, x_f16) = (
                alloc(&mut pool, scratch[0])?,
                alloc(&mut pool, scratch[1])?,
                alloc(&mut pool, scratch[2])?,
                alloc(&mut pool, scratch[3])?,
                alloc(&mut pool, scratch[4])?,
                alloc(&mut pool, scratch[5])?,
                alloc(&mut pool, scratch[6])?,
                alloc(&mut pool, scratch[7])?,
                alloc(&mut pool, scratch[8])?,
                alloc(&mut pool, scratch[9])?,
                alloc(&mut pool, scratch[10])?,
                alloc(&mut pool, scratch[11])?,
                alloc(&mut pool, scratch[12])?,
            );
            let norm_ctr = alloc(&mut pool, 4)?;
            let norm_ss = alloc(&mut pool, 4)?;
            stream.htod_async(norm_ctr, &0u32.to_le_bytes())?;
            stream.htod_async(norm_ss, &0f32.to_le_bytes())?;
            let d_pos = DeviceScalarU32::new(&mut pool).ok_or_else(|| "out of VRAM allocating d_pos".to_string())?;
            let use_polling = std::env::var_os("DRAGGY_CUDA_NO_POLLING").is_none();
            let done_event = if use_polling { DoneEvent::new(m.api.clone(), m.ctx.raw) } else { None };
            let pinned_pos = PinnedBuf::<u32>::new(m.api.clone(), m.ctx.raw, 1);
            let pinned_in = PinnedBuf::<f32>::new(m.api.clone(), m.ctx.raw, max_batch * m.n_embd);
            let pinned_logits = PinnedBuf::<f32>::new(m.api.clone(), m.ctx.raw, m.n_vocab);
            let host_in = if pinned_in.is_some() { Vec::new() } else { vec![0f32; max_batch * m.n_embd] };
            let pinned_rows = if m.has_ngrams { PinnedBuf::<f32>::new(m.api.clone(), m.ctx.raw, max_batch * m.n_embd) } else { None };
            let host_rows = if m.has_ngrams && pinned_rows.is_none() { vec![0f32; max_batch * m.n_embd] } else { Vec::new() };
            let moe_cache = if m.max_expert_bytes > 0 {
                let disabled = std::env::var_os("DRAGGY_CUDA_NO_MOE_CACHE").is_some();
                let cache_ov = std::env::var("DRAGGY_CUDA_MOE_CACHE_MB").ok();
                let total_budget = m.budget.saturating_add(m.dense_bytes);
                let slots =
                    qwen4::compute_moe_cache_slots(total_budget, m.dense_bytes, need, m.max_expert_bytes, cache_ov.as_deref(), disabled);
                if slots > 0 {
                    moe_cache::MoeExpertCache::new(m.api.clone(), m.ctx.raw, slots, m.max_expert_bytes, 1024).ok()
                } else {
                    None
                }
            } else {
                None
            };
            let delta_states: Vec<Option<DeltaLayerState>> = if m.ext_layers.is_empty() {
                Vec::new()
            } else {
                let mut v = Vec::with_capacity(m.ext_layers.len());
                for l in &m.ext_layers {
                    if let ExtMixer::Linear(lin) = &l.mixer {
                        let (conv_bytes, state_bytes) =
                            qwen4::delta_state_bytes(lin.shape.kernel, lin.shape.value_heads, lin.shape.key_heads, lin.shape.head_dim)
                                .ok_or("DeltaNet state size overflow")?;
                        let ng_bytes = if let Some(ng) = &lin.ngrams {
                            qwen4::ngram_conv_bytes(ng.kernel, ng.apart, m.streams * m.n_embd).ok_or("ngram conv size overflow")?
                        } else {
                            0
                        };
                        let conv_mem = if conv_bytes > 0 {
                            let mut sp = DevPool::new(m.api.clone(), m.ctx.raw, align_up(conv_bytes, ALIGN).unwrap_or(conv_bytes))?;
                            let p = sp.alloc(conv_bytes).ok_or("out of VRAM for DeltaNet conv_mem")?;
                            stream.htod_async(p, &vec![0u8; conv_bytes])?;
                            Some((sp, p))
                        } else {
                            None
                        };
                        let mut state_pool = DevPool::new(m.api.clone(), m.ctx.raw, align_up(state_bytes, ALIGN).unwrap_or(state_bytes))?;
                        let state_ptr = state_pool.alloc(state_bytes).ok_or("out of VRAM for DeltaNet state")?;
                        stream.htod_async(state_ptr, &vec![0u8; state_bytes])?;
                        let ng_mem = if ng_bytes > 0 {
                            let mut np = DevPool::new(m.api.clone(), m.ctx.raw, align_up(ng_bytes, ALIGN).unwrap_or(ng_bytes))?;
                            let p = np.alloc(ng_bytes).ok_or("out of VRAM for ngram conv_mem")?;
                            stream.htod_async(p, &vec![0u8; ng_bytes])?;
                            Some((np, p))
                        } else {
                            None
                        };
                        v.push(Some(DeltaLayerState { conv_mem, conv_bytes, state_pool, state_ptr, state_bytes, ng_mem, ng_bytes }));
                    } else {
                        v.push(None);
                    }
                }
                v
            };
            let idx_states: Vec<Option<IndexerLayerState>> = if m.ext_layers.is_empty() {
                Vec::new()
            } else {
                let mut v = Vec::with_capacity(m.ext_layers.len());
                for l in &m.ext_layers {
                    if let ExtMixer::Attention { index: Some(idx), .. } = &l.mixer {
                        let tok_bytes = n_ctx.checked_mul(idx.dim).and_then(|e| e.checked_mul(4)).ok_or("indexer token key overflow")?;
                        let max_blocks = n_ctx / idx.block.max(1);
                        let blk_bytes =
                            max_blocks.max(1).checked_mul(idx.dim).and_then(|e| e.checked_mul(4)).ok_or("indexer block key overflow")?;
                        let mut tok_pool = DevPool::new(m.api.clone(), m.ctx.raw, align_up(tok_bytes, ALIGN).unwrap_or(tok_bytes))?;
                        let tok_ptr = tok_pool.alloc(tok_bytes).ok_or("out of VRAM for indexer token keys")?;
                        stream.htod_async(tok_ptr, &vec![0u8; tok_bytes])?;
                        let mut blk_pool = DevPool::new(m.api.clone(), m.ctx.raw, align_up(blk_bytes, ALIGN).unwrap_or(blk_bytes))?;
                        let blk_ptr = blk_pool.alloc(blk_bytes).ok_or("out of VRAM for indexer block keys")?;
                        stream.htod_async(blk_ptr, &vec![0u8; blk_bytes])?;
                        v.push(Some(IndexerLayerState { tok_pool, tok_ptr, tok_bytes, blk_pool, blk_ptr, blk_bytes }));
                    } else {
                        v.push(None);
                    }
                }
                v
            };
            let ext_inj_bytes = if m.ext_layers.is_empty() { 4 } else { (max_batch * m.streams.max(1) * 4).max(4) };
            let (inj_pool, inj_buf) = if !m.ext_layers.is_empty() {
                let mut ip = DevPool::new(m.api.clone(), m.ctx.raw, align_up(ext_inj_bytes, ALIGN).unwrap_or(ext_inj_bytes))?;
                let p = ip.alloc(ext_inj_bytes).ok_or("out of VRAM for hyper inject weights")?;
                (Some(ip), p)
            } else {
                (None, 0)
            };
            let sc_bytes = if m.ext_layers.is_empty() { 4 } else { (n_ctx.max(64) * 4).max(4) };
            let (sc_pool, sc_buf) = if !m.ext_layers.is_empty() {
                let mut sp = DevPool::new(m.api.clone(), m.ctx.raw, align_up(sc_bytes, ALIGN).unwrap_or(sc_bytes))?;
                let p = sp.alloc(sc_bytes).ok_or("out of VRAM for indexer scores")?;
                (Some(sp), p)
            } else {
                (None, 0)
            };
            let max_used = m.ext_layers.iter().filter_map(|l| l.moe.as_ref()).map(|e| e.n_expert_used).max().unwrap_or(1).max(1);
            let max_ne = m.ext_layers.iter().filter_map(|l| l.moe.as_ref()).map(|e| e.n_expert).max().unwrap_or(0);
            let pinned_router = if max_ne > 0 { PinnedBuf::<f32>::new(m.api.clone(), m.ctx.raw, max_ne) } else { None };
            let pinned_cold_in = if max_ne > 0 { PinnedBuf::<f32>::new(m.api.clone(), m.ctx.raw, m.n_embd) } else { None };
            let pinned_cold_out = if max_ne > 0 { PinnedBuf::<f32>::new(m.api.clone(), m.ctx.raw, max_used * m.n_embd) } else { None };
            let moe_pair_bytes = if m.ext_layers.is_empty() { 4 } else { (max_batch * max_used * 4).max(4) };
            let nm_bytes = if m.ext_layers.is_empty() { 4 } else { (max_batch * m.n_embd * 4).max(4) };
            let (norm_mixed_pool, norm_mixed, moe_idx_buf, moe_w_buf) = if !m.ext_layers.is_empty() {
                let total = align_up(nm_bytes, ALIGN).unwrap_or(nm_bytes) + 2 * align_up(moe_pair_bytes, ALIGN).unwrap_or(moe_pair_bytes);
                let mut np = DevPool::new(m.api.clone(), m.ctx.raw, total)?;
                let p = np.alloc(nm_bytes).ok_or("out of VRAM for hyper norm_mixed")?;
                let idx_p = np.alloc(moe_pair_bytes).ok_or("out of VRAM for moe_idx_buf")?;
                let w_p = np.alloc(moe_pair_bytes).ok_or("out of VRAM for moe_w_buf")?;
                (Some(np), p, idx_p, w_p)
            } else {
                (None, 0, 0, 0)
            };
            let mtp_state = if let Some(dm) = m.mtp.as_ref() {
                let hc = m.streams.max(1);
                let d = m.n_embd;
                let mtp_kv_need = 2usize
                    .checked_mul(n_ctx)
                    .and_then(|v| v.checked_mul(dm.n_head_kv))
                    .and_then(|v| v.checked_mul(dm.head_dim))
                    .and_then(|v| v.checked_mul(4))
                    .and_then(|v| align_up(v, ALIGN))
                    .map(|v| v.saturating_mul(2))
                    .ok_or("MTP KV cache size overflow")?;
                let mut mtp_kv_pool = DevPool::new(m.api.clone(), m.ctx.raw, mtp_kv_need)?;
                let mtp_kv = KvCache::new_with_dtype(&mut mtp_kv_pool, 1, n_ctx, dm.n_head_kv, dm.head_dim, false)?;
                let idx_state = if let Some(idx) = &dm.index {
                    let tok_bytes = n_ctx.checked_mul(idx.dim).and_then(|e| e.checked_mul(4)).ok_or("MTP idx tok overflow")?;
                    let max_blocks = n_ctx / idx.block.max(1);
                    let blk_bytes = max_blocks.max(1).checked_mul(idx.dim).and_then(|e| e.checked_mul(4)).ok_or("MTP idx blk overflow")?;
                    let mut tok_pool = DevPool::new(m.api.clone(), m.ctx.raw, align_up(tok_bytes, ALIGN).unwrap_or(tok_bytes))?;
                    let tok_ptr = tok_pool.alloc(tok_bytes).ok_or("out of VRAM for MTP idx tok")?;
                    stream.htod_async(tok_ptr, &vec![0u8; tok_bytes])?;
                    let mut blk_pool = DevPool::new(m.api.clone(), m.ctx.raw, align_up(blk_bytes, ALIGN).unwrap_or(blk_bytes))?;
                    let blk_ptr = blk_pool.alloc(blk_bytes).ok_or("out of VRAM for MTP idx blk")?;
                    stream.htod_async(blk_ptr, &vec![0u8; blk_bytes])?;
                    Some(IndexerLayerState { tok_pool, tok_ptr, tok_bytes, blk_pool, blk_ptr, blk_bytes })
                } else {
                    None
                };
                let b_h = hc * d * 4;
                let b_e = d * 4;
                let b_eh = hc * 2 * d * 4;
                let total_b =
                    3 * align_up(b_h, ALIGN).unwrap_or(b_h) + align_up(b_e, ALIGN).unwrap_or(b_e) + align_up(b_eh, ALIGN).unwrap_or(b_eh);
                let mut buf_pool = DevPool::new(m.api.clone(), m.ctx.raw, total_b)?;
                let h_nextn = buf_pool.alloc(b_h).ok_or("out of VRAM for MTP h_nextn")?;
                let h_draft = buf_pool.alloc(b_h).ok_or("out of VRAM for MTP h_draft")?;
                let hnorm_buf = buf_pool.alloc(b_h).ok_or("out of VRAM for MTP hnorm_buf")?;
                let e_buf = buf_pool.alloc(b_e).ok_or("out of VRAM for MTP e_buf")?;
                let eh_buf = buf_pool.alloc(b_eh).ok_or("out of VRAM for MTP eh_buf")?;
                let mut live_spans = Vec::new();
                for ds in delta_states.iter().flatten() {
                    live_spans.push((ds.state_ptr, ds.state_bytes));
                    if let Some((_, cp)) = &ds.conv_mem {
                        live_spans.push((*cp, ds.conv_bytes));
                    }
                    if let Some((_, np)) = &ds.ng_mem {
                        live_spans.push((*np, ds.ng_bytes));
                    }
                }
                let k_max = std::env::var("DRAGGY_MTP_K").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(1).clamp(1, 3);
                let mut delta_snaps = Vec::with_capacity(k_max);
                for _ in 0..k_max {
                    delta_snaps.push(mtp::DeltaSnapshot::new(m.api.clone(), m.ctx.raw, &live_spans)?);
                }
                Some(MtpSessionState {
                    kv_pool: mtp_kv_pool,
                    kv: mtp_kv,
                    idx_state,
                    buf_pool,
                    h_nextn,
                    h_draft,
                    e_buf,
                    hnorm_buf,
                    eh_buf,
                    delta_snaps,
                    snap_pos: vec![0; k_max],
                    verify_snaps: false,
                    h_ready: false,
                })
            } else {
                None
            };
            let prof = std::env::var_os("DRAGGY_QWEN4_PROFILE").is_some().then(|| {
                let (slots, cap_mb) = moe_cache.as_ref().map_or((0, 0), |c| (c.table().max_slots(), c.capacity_bytes() >> 20));
                eprintln!(
                    "[qwen4-prof] n_layers={n_layers} max_batch={max_batch} max_expert_bytes={} cache_slots={slots} cache_mb={cap_mb} kv_f16={f16} kv_q8={q8_ok}",
                    m.max_expert_bytes
                );
                Qwen4Prof::default()
            });
            Ok(Box::new(CudaGraphSession {
                captured: None,
                captured_htod: false,
                captured_dtoh: false,
                decode_warmed: false,
                capture_disabled: false,
                use_polling,
                timer: None,
                done_event,
                stream,
                pool,
                moe_cache,
                delta_states,
                idx_states,
                inj_pool,
                inj_buf,
                sc_pool,
                sc_buf,
                norm_mixed_pool,
                norm_mixed,
                moe_idx_buf,
                moe_w_buf,
                delta_leg_graphs: (0..m.ext_layers.len()).map(|_| None).collect(),
                attn_pre_graphs: (0..m.ext_layers.len()).map(|_| None).collect(),
                attn_post_graphs: (0..m.ext_layers.len()).map(|_| None).collect(),
                delta_leg_warmed: false,
                delta_leg_disabled: false,
                mtp_state,
                cold_counts: std::collections::HashMap::new(),
                static_seeded: false,
                static_full_layers: 0,
                lfu_mode: std::env::var_os("DRAGGY_CUDA_STATIC_MOE").is_none(),
                lfu_seeded: false,
                lfu_freq: vec![0u32; m.ext_layers.len() * max_ne],
                lfu_ne: max_ne,
                prof,
                pinned_pos,
                pinned_in,
                pinned_rows,
                pinned_logits,
                pinned_router,
                pinned_cold_in,
                pinned_cold_out,
                model: self.0.clone(),
                kv,
                d_pos,
                x,
                norm,
                q,
                k,
                v,
                attn_out,
                proj,
                gate,
                up,
                ffn_mid,
                ffn_mid_bytes: scratch[9],
                gqa_split_k: std::env::var("DRAGGY_GQA_SPLIT_K").ok().and_then(|s| s.parse::<u32>().ok()).unwrap_or(4).clamp(1, 8),
                logits,
                q8,
                q8_bytes: scratch[11],
                x_f16,
                norm_ctr,
                norm_ss,
                cur_pos: 0,
                max_batch,
                host_in,
                host_rows,
                stats: GraphStats::default(),
                times: Times::new(Timing::Off),
            }))
        }
    }
}

struct IndexerLayerState {
    #[allow(dead_code)]
    tok_pool: DevPool,
    tok_ptr: DevPtr,
    tok_bytes: usize,
    #[allow(dead_code)]
    blk_pool: DevPool,
    blk_ptr: DevPtr,
    blk_bytes: usize,
}

#[derive(Default)]
struct Qwen4Prof {
    pp_ms: Qwen4Phase,
    tg_ms: Qwen4Phase,
}

#[derive(Default)]
struct Qwen4Phase {
    tokens: u64,
    calls: u64,
    hyper_ms: f64,
    ngram_ms: f64,
    mixer_ms: f64,
    moe_shared_ms: f64,
    moe_route_ms: f64,
    moe_cold_ms: f64,
    moe_cb_ms: f64,
    moe_promote_ms: f64,
    lm_head_ms: f64,
    mx_dn_ms: f64,
    mx_qnorm_ms: f64,
    mx_idx_ms: f64,
    mx_gqa_ms: f64,
    hits: u64,
    misses: u64,
    promotes: u64,
    miss_hist: [u64; 9],
}

impl Qwen4Phase {
    fn print(&self, label: &str) {
        if self.calls == 0 {
            return;
        }
        let tot = self.hyper_ms
            + self.ngram_ms
            + self.mixer_ms
            + self.moe_shared_ms
            + self.moe_route_ms
            + self.moe_cold_ms
            + self.moe_cb_ms
            + self.moe_promote_ms
            + self.lm_head_ms;
        let hit_pct = if self.hits + self.misses > 0 { 100.0 * self.hits as f64 / (self.hits + self.misses) as f64 } else { 0.0 };
        eprintln!(
            "[qwen4-prof] {label}: calls={} tok={} total={tot:.1}ms | hyper={:.1} ngram={:.1} mixer={:.1} (dn={:.1} qnorm={:.1} idx={:.1} gqa={:.1}) shared={:.1} route={:.1} cold={:.1} cb={:.1} prom={:.1} lm={:.1} | hits={} misses={} ({hit_pct:.1}%) promotes={} hist={:?}",
            self.calls, self.tokens, self.hyper_ms, self.ngram_ms, self.mixer_ms, self.mx_dn_ms, self.mx_qnorm_ms, self.mx_idx_ms, self.mx_gqa_ms, self.moe_shared_ms, self.moe_route_ms, self.moe_cold_ms, self.moe_cb_ms, self.moe_promote_ms, self.lm_head_ms, self.hits, self.misses, self.promotes, self.miss_hist
        );
    }
}

impl Drop for Qwen4Prof {
    fn drop(&mut self) {
        self.pp_ms.print("pp(n>1)");
        self.tg_ms.print("tg(n=1)");
    }
}

struct DeltaLayerState {
    conv_mem: Option<(DevPool, DevPtr)>,
    conv_bytes: usize,
    #[allow(dead_code)]
    state_pool: DevPool,
    state_ptr: DevPtr,
    state_bytes: usize,
    ng_mem: Option<(DevPool, DevPtr)>,
    ng_bytes: usize,
}

struct CudaGraphSession {
    /// Dropped BEFORE `pinned_*`, `done_event`, `stream`, `pool`, and `model` (`CudaCtx`) so teardown runs while all handles are valid.
    captured: Option<CapturedDecode>,
    captured_htod: bool,
    captured_dtoh: bool,
    /// True after one uncaptured `n == 1` pass warms up lazy `GemvFast` / `tile=1` modules.
    decode_warmed: bool,
    /// Set if `CapturedDecode::capture` fails so subsequent decode tokens run uncaptured.
    capture_disabled: bool,
    use_polling: bool,
    /// Lazily created only when `set_timing` enables `Timing::Whole` or `Timing::Each`.
    timer: Option<EventTimer>,
    done_event: Option<DoneEvent>,
    stream: Stream,
    #[allow(dead_code)]
    pool: DevPool,
    moe_cache: Option<moe_cache::MoeExpertCache>,
    delta_states: Vec<Option<DeltaLayerState>>,
    idx_states: Vec<Option<IndexerLayerState>>,
    #[allow(dead_code)]
    inj_pool: Option<DevPool>,
    inj_buf: DevPtr,
    #[allow(dead_code)]
    sc_pool: Option<DevPool>,
    sc_buf: DevPtr,
    #[allow(dead_code)]
    norm_mixed_pool: Option<DevPool>,
    norm_mixed: DevPtr,
    moe_idx_buf: DevPtr,
    moe_w_buf: DevPtr,
    delta_leg_graphs: Vec<Option<CapturedDecode>>,
    attn_pre_graphs: Vec<Option<CapturedDecode>>,
    attn_post_graphs: Vec<Option<CapturedDecode>>,
    delta_leg_warmed: bool,
    delta_leg_disabled: bool,
    mtp_state: Option<MtpSessionState>,
    cold_counts: std::collections::HashMap<moe_cache::ExpertKey, u16>,
    static_seeded: bool,
    static_full_layers: usize,
    lfu_mode: bool,
    lfu_seeded: bool,
    lfu_freq: Vec<u32>,
    lfu_ne: usize,
    prof: Option<Qwen4Prof>,
    pinned_pos: Option<PinnedBuf<u32>>,
    pinned_in: Option<PinnedBuf<f32>>,
    pinned_rows: Option<PinnedBuf<f32>>,
    pinned_logits: Option<PinnedBuf<f32>>,
    pinned_router: Option<PinnedBuf<f32>>,
    pinned_cold_in: Option<PinnedBuf<f32>>,
    pinned_cold_out: Option<PinnedBuf<f32>>,
    model: Arc<LoadedModel>,
    kv: KvCache,
    d_pos: DeviceScalarU32,
    x: DevPtr,
    norm: DevPtr,
    q: DevPtr,
    k: DevPtr,
    v: DevPtr,
    attn_out: DevPtr,
    proj: DevPtr,
    gate: DevPtr,
    up: DevPtr,
    ffn_mid: DevPtr,
    ffn_mid_bytes: usize,
    gqa_split_k: u32,
    logits: DevPtr,
    q8: DevPtr,
    q8_bytes: usize,
    x_f16: DevPtr,
    norm_ctr: DevPtr,
    norm_ss: DevPtr,
    cur_pos: usize,
    max_batch: usize,
    host_in: Vec<f32>,
    host_rows: Vec<f32>,
    stats: GraphStats,
    times: Times,
}

/// Spin-polls `cuEventQuery` when `use_polling` is enabled, falling back to `cuStreamSynchronize`.
///
/// # Safety
/// The owning CUDA context must be current on the calling thread.
#[inline]
unsafe fn stream_sync_poll(stream: &Stream, use_polling: bool, done_event: Option<&DoneEvent>) -> Result<(), String> {
    if use_polling {
        if let Some(ev) = done_event {
            ev.record(stream)?;
            return ev.wait_poll();
        }
    }
    stream.sync()
}

impl CudaGraphSession {
    /// Launches indexed MoE GEMV for cache hits using `ExpertHit::slot` indices and
    /// `cache.base_ptr() + part_off` / `cache.table().slot_stride()`.
    ///
    /// # Safety
    /// Device pointers (`active_slots`, `active_weights`, `x_in`, `out_g`, `out_u`, `out_d`)
    /// must be valid and sized for `hits.len()` active experts and `moe.layout`.
    #[allow(clippy::too_many_arguments, dead_code)]
    unsafe fn launch_cached_moe_hits(
        &self,
        moe: &DevMoe,
        active_slots: DevPtr,
        active_weights: DevPtr,
        x_in: DevPtr,
        out_g: DevPtr,
        out_u: DevPtr,
        out_d: DevPtr,
        n_active: usize,
    ) -> Result<(), String> {
        let Some(cache) = self.moe_cache.as_ref() else {
            return Ok(());
        };
        if n_active == 0 {
            return Ok(());
        }
        let m = &*self.model;
        let base = cache.base_ptr();
        let stride = cache.table().slot_stride() as u64;
        let l = &moe.layout;
        m.gemv_fused.launch_moe_gemv(
            &self.stream,
            l.gate_ty,
            base + l.gate_off as u64,
            stride,
            active_slots,
            0,
            x_in,
            out_g,
            l.expert_rows,
            l.embd,
            n_active,
        )?;
        m.gemv_fused.launch_moe_gemv(
            &self.stream,
            l.up_ty,
            base + l.up_off as u64,
            stride,
            active_slots,
            0,
            x_in,
            out_u,
            l.expert_rows,
            l.embd,
            n_active,
        )?;
        m.ops.launch_glu(&self.stream, m.gelu, out_g, out_u, out_g, (n_active * l.expert_rows) as u32)?;
        m.gemv_fused.launch_moe_gemv(
            &self.stream,
            l.down_ty,
            base + l.down_off as u64,
            stride,
            active_slots,
            active_weights,
            out_g,
            out_d,
            l.embd,
            l.expert_rows,
            n_active,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn mm_ext(&self, ty: GgmlType, w: DevPtr, x: DevPtr, y: DevPtr, rows: usize, cols: usize, n: usize) -> Result<(), String> {
        self.model.matmul.launch_with_f16(&self.stream, ty, w, x, y, self.q8, self.x_f16, rows, cols, n)
    }

    unsafe fn launch_norm_streams(&self, x: DevPtr, scales: DevPtr, out: DevPtr, d: usize, n: usize) -> Result<(), String> {
        let m = &*self.model;
        if let Some(hp) = m.hyper.as_ref() {
            return hp.launch_norm_streams(&self.stream, x, scales, out, d as u32, m.streams as u32, n as u32, m.eps);
        }
        for t in 0..n {
            for s in 0..m.streams {
                let x_ptr = x + ((t * m.streams + s) * d * 4) as u64;
                let w_ptr = scales + (s * d * 4) as u64;
                let o_ptr = out + ((t * m.streams + s) * d * 4) as u64;
                m.ops.launch_rmsnorm(&self.stream, x_ptr, w_ptr, o_ptr, d as u32, m.eps, 1)?;
            }
        }
        Ok(())
    }

    /// Spin-polls `cuEventQuery` when `use_polling` is enabled, falling back to `cuStreamSynchronize`.
    ///
    /// # Safety
    /// The owning CUDA context must be current on the calling thread.
    #[inline]
    unsafe fn sync_poll(&self) -> Result<(), String> {
        stream_sync_poll(&self.stream, self.use_polling, self.done_event.as_ref())
    }

    /// Runs the `pos`-independent pre-attention leg (`attn hyper` + `wq`/`wk`/`wv`) for `n == 1`.
    unsafe fn launch_attn_pre_leg(&self, l: &ExtLayer) -> Result<(), String> {
        let (DevEntry::Hyper(ha), ExtMixer::Attention { wq, wk, wv, .. }) = (&l.mixer_entry, &l.mixer) else {
            return Err("layer not eligible for attn pre leg capture".into());
        };
        let dst = ha.inject.is_some().then_some(self.inj_buf);
        let cur_norm = self.apply_hyper_entry(ha, 1, dst)?;
        self.mm_ext(wq.ty, wq.ptr, cur_norm, self.q, wq.rows, wq.cols, 1)?;
        self.mm_ext(wk.ty, wk.ptr, cur_norm, self.k, wk.rows, wk.cols, 1)?;
        self.mm_ext(wv.ty, wv.ptr, cur_norm, self.v, wv.rows, wv.cols, 1)?;
        Ok(())
    }

    /// Runs the `pos`-independent post-attention leg (`wo` + fused `share+ffn hyper` + `router`) for `n == 1`.
    /// Leaves `shared_exps` unlaunched so it overlaps with CPU cold experts.
    unsafe fn launch_attn_post_leg(&self, l: &ExtLayer) -> Result<(), String> {
        let (ExtMixer::Attention { wo, .. }, DevEntry::Hyper(hf), Some(moe)) = (&l.mixer, &l.ffn_entry, &l.moe) else {
            return Err("layer not eligible for attn post leg capture".into());
        };
        let m = &*self.model;
        self.mm_ext(wo.ty, wo.ptr, self.attn_out, self.proj, wo.rows, wo.cols, 1)?;
        let ffn_norm = self.apply_hyper_entry_fused(hf, 1, hf.inject.is_some().then_some(self.inj_buf), Some(self.inj_buf))?;
        m.matmul.launch(&self.stream, moe.router.ty, moe.router.ptr, ffn_norm, self.gate, self.q8, moe.router.rows, moe.router.cols, 1)?;
        Ok(())
    }

    /// Runs the 27 consecutive `pos`-independent pure-GPU launches of a DeltaNet layer
    /// (`attn hyper` + `DeltaNet` + `fused share+ffn hyper` + `shared` + `router`) for `n == 1`.
    unsafe fn launch_delta_leg(&self, li: usize, l: &ExtLayer) -> Result<(), String> {
        let m = &*self.model;
        let d = m.n_embd;
        let (DevEntry::Hyper(ha), ExtMixer::Linear(lin), DevEntry::Hyper(hf), Some(moe)) = (&l.mixer_entry, &l.mixer, &l.ffn_entry, &l.moe)
        else {
            return Err("layer not eligible for delta leg capture".into());
        };
        let dn = m.deltanet.as_ref().ok_or("missing DeltaNetOps for delta leg")?;
        let ds = self.delta_states.get(li).and_then(Option::as_ref).ok_or("missing DeltaNet state for delta leg")?;
        let hp = m.hyper.as_ref().ok_or("missing HyperOps for delta leg")?;
        let cur_norm = self.apply_hyper_entry_fused(ha, 1, Some(self.inj_buf), None)?;
        let hd = lin.shape.head_dim;
        let kh = lin.shape.key_heads;
        let vh = lin.shape.value_heads;
        let qk_ch = 2 * kh * hd;
        let ch = qk_ch + vh * hd;
        self.mm_ext(lin.qkv.ty, lin.qkv.ptr, cur_norm, self.q, lin.qkv.rows, lin.qkv.cols, 1)?;
        self.mm_ext(lin.gate.ty, lin.gate.ptr, cur_norm, self.gate, lin.gate.rows, lin.gate.cols, 1)?;
        self.mm_ext(lin.beta.ty, lin.beta.ptr, cur_norm, self.k, lin.beta.rows, lin.beta.cols, 1)?;
        self.mm_ext(lin.alpha.ty, lin.alpha.ptr, cur_norm, self.v, lin.alpha.rows, lin.alpha.cols, 1)?;
        let conv_mem = ds.conv_mem.as_ref().map_or(0, |(_, p)| *p);
        dn.launch_conv(
            &self.stream,
            conv_mem,
            self.q,
            lin.conv,
            self.attn_out,
            1,
            lin.shape.kernel as u32,
            ch as u32,
            qk_ch as u32,
            m.eps,
        )?;
        if conv_mem != 0 {
            dn.launch_keep(&self.stream, conv_mem, self.q, conv_mem, lin.shape.kernel as u32, ch as u32, 1)?;
        }
        let scale = 1.0 / (hd as f32).sqrt();
        dn.launch_net(
            &self.stream,
            self.attn_out,
            self.v,
            self.k,
            lin.decay,
            ds.state_ptr,
            ds.state_ptr,
            self.up,
            vh as u32,
            kh as u32,
            1,
            scale,
        )?;
        dn.launch_gate(&self.stream, self.up, lin.norm, self.gate, vh as u32, 1, 0, m.eps, lin.sigmoid_gate)?;
        self.mm_ext(lin.out.ty, lin.out.ptr, self.gate, self.proj, lin.out.rows, lin.out.cols, 1)?;
        let ffn_norm = self.apply_hyper_entry_fused(hf, 1, Some(self.inj_buf), Some(self.inj_buf))?;
        if let Some(sh) = &l.shared {
            self.mm_ext(sh.gate.ty, sh.gate.ptr, ffn_norm, self.gate, sh.gate.rows, sh.gate.cols, 1)?;
            self.mm_ext(sh.up.ty, sh.up.ptr, ffn_norm, self.up, sh.up.rows, sh.up.cols, 1)?;
            m.ops.launch_glu(&self.stream, m.gelu, self.gate, self.up, self.ffn_mid, sh.gate.rows as u32)?;
            self.mm_ext(sh.down.ty, sh.down.ptr, self.ffn_mid, self.proj, sh.down.rows, sh.down.cols, 1)?;
            if let Some(gs) = sh.gate_s {
                hp.launch_shared_sigmoid_gate(&self.stream, ffn_norm, gs, self.proj, d as u32, 1)?;
            }
        }
        m.matmul.launch(&self.stream, moe.router.ty, moe.router.ptr, ffn_norm, self.gate, self.q8, moe.router.rows, moe.router.cols, 1)?;
        Ok(())
    }

    unsafe fn apply_hyper_entry(&self, h: &DevHyper, n: usize, inject_out: Option<DevPtr>) -> Result<DevPtr, String> {
        self.apply_hyper_entry_fused(h, n, inject_out, None)
    }

    unsafe fn apply_hyper_entry_fused(
        &self,
        h: &DevHyper,
        n: usize,
        inject_out: Option<DevPtr>,
        share_weights: Option<DevPtr>,
    ) -> Result<DevPtr, String> {
        let m = &*self.model;
        let hp = m.hyper.as_ref().ok_or("missing HyperOps for hyper entry")?;
        let d = m.n_embd;
        // Single-launch fused `hyper_share + norm_streams` when `share_weights` is provided,
        // otherwise standalone batched per-stream RMSNorm.
        if let Some(w_ptr) = share_weights {
            hp.launch_share_norm_streams(
                &self.stream,
                self.x,
                self.proj,
                w_ptr,
                h.norm,
                self.norm,
                d as u32,
                m.streams as u32,
                n as u32,
                m.eps,
            )?;
        } else {
            self.launch_norm_streams(self.x, h.norm, self.norm, d, n)?;
        }
        let wide = m.streams * d;
        static NO_HYPER_FUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let can_fuse_q8 = n == 1
            && m.streams <= 4
            && h.down.ty == GgmlType::Q8_0
            && h.up.ty == GgmlType::Q8_0
            && h.down.cols == wide
            && h.up.rows == wide
            && h.up.cols == h.down.rows
            && wide.is_multiple_of(32)
            && h.down.rows <= 512
            && h.down.rows.is_multiple_of(32)
            && h.inject.is_none_or(|inj| inj.ty == GgmlType::Q8_0 && inj.cols == wide)
            && !*NO_HYPER_FUSE.get_or_init(|| std::env::var_os("DRAGGY_CUDA_NO_HYPER_FUSE").is_some());
        if can_fuse_q8 {
            let (inj_ptr, w_dst, n_inj) = match (h.inject, inject_out) {
                (Some(inj), Some(dst)) => (inj.ptr, dst, inj.rows as u32),
                _ => (0, 0, 0),
            };
            hp.launch_down_inject_low_q8_0(
                &self.stream,
                self.norm,
                h.down.ptr,
                inj_ptr,
                self.proj,
                w_dst,
                wide as u32,
                h.down.rows as u32,
                m.streams as u32,
                n_inj,
            )?;
            hp.launch_up_mix_q8_0(
                &self.stream,
                self.proj,
                h.up.ptr,
                self.norm,
                self.norm_mixed,
                h.down.rows as u32,
                d as u32,
                m.streams as u32,
            )?;
            return Ok(self.norm_mixed);
        }
        self.mm_ext(h.down.ty, h.down.ptr, self.norm, self.proj, h.down.rows, h.down.cols, n)?;
        if let (Some(inj), Some(w_dst)) = (h.inject, inject_out) {
            self.mm_ext(inj.ty, inj.ptr, self.norm, w_dst, inj.rows, inj.cols, n)?;
        }
        hp.launch_low(&self.stream, self.proj, (n * h.down.rows) as u32, m.streams as u32)?;
        self.mm_ext(h.up.ty, h.up.ptr, self.proj, self.attn_out, h.up.rows, h.up.cols, n)?;
        // Write mixed `n * d` output straight to dedicated `self.norm_mixed` (zero host sync!).
        hp.launch_mix(&self.stream, self.norm, self.attn_out, self.norm_mixed, n as u32, d as u32, m.streams as u32)?;
        Ok(self.norm_mixed)
    }

    unsafe fn reset_delta_states(&mut self) -> Result<(), String> {
        for ds in self.delta_states.iter().flatten() {
            if let Some((_, ptr)) = &ds.conv_mem {
                self.stream.htod_async(*ptr, &vec![0u8; ds.conv_bytes])?;
            }
            self.stream.htod_async(ds.state_ptr, &vec![0u8; ds.state_bytes])?;
            if let Some((_, ptr)) = &ds.ng_mem {
                self.stream.htod_async(*ptr, &vec![0u8; ds.ng_bytes])?;
            }
        }
        for is in self.idx_states.iter().flatten() {
            self.stream.htod_async(is.tok_ptr, &vec![0u8; is.tok_bytes])?;
            self.stream.htod_async(is.blk_ptr, &vec![0u8; is.blk_bytes])?;
        }
        Ok(())
    }

    unsafe fn forward_extended(
        &mut self,
        n: usize,
        pos: usize,
        all: bool,
        logits: &mut Vec<f32>,
        experts: &mut Experts,
        host_experts: &[Option<DecoderExperts<'_>>],
    ) -> Result<(), String> {
        if pos == 0 && !self.delta_states.is_empty() {
            self.reset_delta_states()?;
        } else if pos < self.cur_pos && !self.delta_states.is_empty() {
            return Err(format!("DeltaNet partial rewind ({pos} < {}) not supported without checkpoint", self.cur_pos));
        }
        if !self.static_seeded {
            if let Some(cache) = self.moe_cache.as_mut() {
                if !host_experts.is_empty() {
                    let mut buf = Vec::new();
                    let mut handles = Handles::default();
                    let max_slots = cache.table().max_slots();
                    let mut used_slots = 0usize;
                    let m_ref = &*self.model;
                    for (li, l) in m_ref.ext_layers.iter().enumerate() {
                        let (Some(moe), Some(desc)) = (&l.moe, host_experts.get(li).and_then(Option::as_ref)) else {
                            continue;
                        };
                        if used_slots + desc.n_expert > max_slots {
                            break;
                        }
                        for e in 0..desc.n_expert as u16 {
                            if qwen4::read_expert_bundle(desc, &mut handles, e, &moe.layout, &mut buf).is_ok() {
                                let _ = cache.promote_async(moe_cache::ExpertKey::new(li as u16, e), &buf);
                                used_slots += 1;
                            }
                        }
                    }
                    if used_slots > 0 {
                        let _ = cache.finish_promotions();
                    }
                    self.static_seeded = true;
                    self.static_full_layers = used_slots / 256;
                    if self.prof.is_some() {
                        eprintln!("[qwen4-prof] static_seeded={used_slots}/{max_slots} slots ({} full layers)", self.static_full_layers);
                    }
                }
            }
        }
        let m = &*self.model;
        let d = m.n_embd;
        let in_slice = if let Some(p) = self.pinned_in.as_ref() { &p.as_slice()[..n * d] } else { &self.host_in[..n * d] };
        if m.streams > 1 {
            // Stage into `self.norm` first so `hyper_repeat` never aliases `src == dst`.
            self.stream.htod_async(self.norm, f32_bytes(in_slice))?;
            if let Some(hp) = m.hyper.as_ref() {
                hp.launch_repeat(&self.stream, self.norm, self.x, n as u32, d as u32, m.streams as u32)?;
            } else {
                self.stream.htod_async(self.x, f32_bytes(in_slice))?;
            }
        } else {
            self.stream.htod_async(self.x, f32_bytes(in_slice))?;
        }
        let mut x_host = vec![0.0f32; n * d];
        let mut exp_host = vec![0.0f32; n * d];
        let mut router_host = Vec::new();
        let mut cold_scratch = qwen4::ColdScratch::default();
        let mut batch_cold_scratch = qwen4::BatchColdScratch::default();
        let mut picked_per_tok: Vec<Vec<(u16, f32)>> = Vec::new();
        let mut gpu_vec = Vec::<f32>::new();
        let mut prom_buf = Vec::<u8>::new();
        let mut cold_handles = Handles::default();
        let mut prom_this_tok = 0usize;
        let max_prom_tok: usize = std::env::var("DRAGGY_CUDA_LFU_MAX_PROM").ok().and_then(|s| s.parse().ok()).unwrap_or(4);
        let lfu_hysteresis: u32 = std::env::var("DRAGGY_CUDA_LFU_HYST").ok().and_then(|s| s.parse().ok()).unwrap_or(2);
        let lfu_promote = std::env::var_os("DRAGGY_CUDA_NO_LFU_PROMOTE").is_none();
        let mut out_norm_src = self.norm;
        let is_prof = self.prof.is_some();
        let mut p_hyper = 0.0f64;
        let mut p_ngram = 0.0f64;
        let mut p_mixer = 0.0f64;
        let mut p_shared = 0.0f64;
        let mut p_route = 0.0f64;
        let mut p_cold = 0.0f64;
        let mut p_cb = 0.0f64;
        let mut p_prom = 0.0f64;
        let mut p_mx_dn = 0.0f64;
        let mut p_mx_qnorm = 0.0f64;
        let mut p_mx_idx = 0.0f64;
        let mut p_mx_gqa = 0.0f64;
        let mut p_hits = 0u64;
        let mut p_misses = 0u64;
        let mut p_promotes = 0u64;
        let mut p_hist = [0u64; 9];
        let lap = |on: bool, st: &Stream| -> Option<std::time::Instant> {
            if on {
                let _ = st.sync();
                Some(std::time::Instant::now())
            } else {
                None
            }
        };
        let end_lap = |t: Option<std::time::Instant>, st: &Stream, acc: &mut f64| {
            if let Some(t0) = t {
                let _ = st.sync();
                *acc += t0.elapsed().as_secs_f64() * 1000.0;
            }
        };
        for (li, l) in m.ext_layers.iter().enumerate() {
            // Run n-gram addition on `self.x` BEFORE `mixer_entry`, matching `infer-core/src/model.rs`.
            let t_ng = lap(is_prof, &self.stream);
            if let ExtMixer::Linear(lin) = &l.mixer {
                if let Some(ng) = &lin.ngrams {
                    if let (Some(ng_ops), Some(ds)) = (m.ngram.as_ref(), self.delta_states.get(li).and_then(Option::as_ref)) {
                        if let Some((_, ng_mem)) = ds.ng_mem.as_ref() {
                            let rows_slice =
                                if let Some(p) = self.pinned_rows.as_ref() { &p.as_slice()[..n * d] } else { &self.host_rows[..n * d] };
                            ng_ops.upload_rows(&self.stream, self.gate, rows_slice)?;
                            m.matmul.launch(
                                &self.stream,
                                ng.key.ty,
                                ng.key.ptr,
                                self.gate,
                                self.k,
                                self.q8,
                                ng.key.rows,
                                ng.key.cols,
                                n,
                            )?;
                            m.matmul.launch(
                                &self.stream,
                                ng.value.ty,
                                ng.value.ptr,
                                self.gate,
                                self.v,
                                self.q8,
                                ng.value.rows,
                                ng.value.cols,
                                n,
                            )?;
                            let wide = (m.streams * d) as u32;
                            self.launch_norm_streams(self.k, ng.norm_key, self.k, d, n)?;
                            self.launch_norm_streams(self.x, ng.norm_query, self.q, d, n)?;
                            ng_ops.launch_gate(&self.stream, self.k, self.q, self.v, self.up, n as u32, d as u32, m.streams as u32)?;
                            // `infer-core/src/ngram.rs`: conv & memory take `norm_streams(gated, norm_conv, d, eps)`.
                            self.launch_norm_streams(self.up, ng.norm_conv, self.gate, d, n)?;
                            ng_ops.launch_add(
                                &self.stream,
                                *ng_mem,
                                self.gate,
                                ng.conv,
                                self.up,
                                self.x,
                                n as u32,
                                ng.kernel as u32,
                                ng.apart as u32,
                                wide,
                            )?;
                            ng_ops.launch_keep(
                                &self.stream,
                                *ng_mem,
                                self.gate,
                                *ng_mem,
                                ng.kernel as u32,
                                ng.apart as u32,
                                wide,
                                n as u32,
                            )?;
                        }
                    }
                }
            }
            end_lap(t_ng, &self.stream, &mut p_ngram);
            let delta_leg_eligible = n == 1
                && !is_prof
                && matches!(&l.mixer_entry, DevEntry::Hyper(_))
                && matches!(&l.mixer, ExtMixer::Linear(_))
                && matches!(&l.ffn_entry, DevEntry::Hyper(_))
                && l.attn_post_norm.is_none()
                && matches!(&l.ffn, ExtFfn::Experts)
                && l.moe.is_some()
                && self.moe_cache.is_some()
                && m.hyper.is_some()
                && m.deltanet.is_some();
            if delta_leg_eligible {
                if let Some(g) = self.delta_leg_graphs[li].as_mut() {
                    g.replay(&self.stream)?;
                } else if self.delta_leg_warmed && !self.delta_leg_disabled {
                    if let Some(cap_api) = m.capture_api.clone() {
                        match CapturedDecode::capture(cap_api, &self.stream, || self.launch_delta_leg(li, l)) {
                            Ok(mut g) => {
                                g.replay(&self.stream)?;
                                self.delta_leg_graphs[li] = Some(g);
                            }
                            Err(_) => {
                                self.delta_leg_disabled = true;
                                self.launch_delta_leg(li, l)?;
                            }
                        }
                    } else {
                        self.launch_delta_leg(li, l)?;
                    }
                } else {
                    self.launch_delta_leg(li, l)?;
                }
            }
            let mut router_ready = delta_leg_eligible;
            let mut need_deferred_shared = false;
            let mut ffn_norm = self.norm_mixed;
            let mut ffn_inj: Option<DevPtr> = delta_leg_eligible.then_some(self.inj_buf);
            if !delta_leg_eligible {
                let attn_pre_eligible = n == 1
                    && !is_prof
                    && !self.delta_leg_disabled
                    && matches!(&l.mixer_entry, DevEntry::Hyper(_))
                    && matches!(&l.mixer, ExtMixer::Attention { .. })
                    && m.hyper.is_some();
                let mut mixer_inj: Option<DevPtr> = None;
                let cur_norm = if attn_pre_eligible {
                    if let DevEntry::Hyper(h) = &l.mixer_entry {
                        mixer_inj = h.inject.is_some().then_some(self.inj_buf);
                    }
                    if let Some(g) = self.attn_pre_graphs[li].as_mut() {
                        g.replay(&self.stream)?;
                    } else if self.delta_leg_warmed {
                        if let Some(cap_api) = m.capture_api.clone() {
                            match CapturedDecode::capture(cap_api, &self.stream, || self.launch_attn_pre_leg(l)) {
                                Ok(mut g) => {
                                    g.replay(&self.stream)?;
                                    self.attn_pre_graphs[li] = Some(g);
                                }
                                Err(_) => {
                                    self.delta_leg_disabled = true;
                                    self.launch_attn_pre_leg(l)?;
                                }
                            }
                        } else {
                            self.launch_attn_pre_leg(l)?;
                        }
                    } else {
                        self.launch_attn_pre_leg(l)?;
                    }
                    self.norm_mixed
                } else {
                    let t_hy = lap(is_prof, &self.stream);
                    let ptr = match &l.mixer_entry {
                        DevEntry::Norm(wn) => {
                            m.ops.launch_rmsnorm(&self.stream, self.x, *wn, self.norm, d as u32, m.eps, n as u32)?;
                            self.norm
                        }
                        DevEntry::Hyper(h) => {
                            let dst = if h.inject.is_some() { Some(self.inj_buf) } else { None };
                            let ptr = self.apply_hyper_entry(h, n, dst)?;
                            mixer_inj = dst;
                            ptr
                        }
                    };
                    end_lap(t_hy, &self.stream, &mut p_hyper);
                    ptr
                };
                let t_mx = lap(is_prof, &self.stream);
                let mut attn_post_captured = false;
                match &l.mixer {
                    ExtMixer::Attention { wq, wk, wv, wo, gated, q_norm, k_norm, view, index } => {
                        if !attn_pre_eligible {
                            self.mm_ext(wq.ty, wq.ptr, cur_norm, self.q, wq.rows, wq.cols, n)?;
                            self.mm_ext(wk.ty, wk.ptr, cur_norm, self.k, wk.rows, wk.cols, n)?;
                            self.mm_ext(wv.ty, wv.ptr, cur_norm, self.v, wv.rows, wv.cols, n)?;
                        }
                        let vinfo = &m.views[*view];
                        let (kc, vc) = self.kv.layer(li).ok_or("missing KV cache layer")?;
                        if *gated {
                            // Single-launch batched gated Q norm + RoPE (stride `2 * head_dim`, `[q; gate]`).
                            let t_qn = lap(is_prof, &self.stream);
                            let hd = m.head_dim;
                            if let Some(idx_ops) = m.indexer.as_ref() {
                                idx_ops.launch_gated_q_norm_rope(
                                    &self.stream,
                                    self.q,
                                    q_norm.unwrap_or(0),
                                    vinfo.inv_freq,
                                    m.n_head as u32,
                                    hd as u32,
                                    vinfo.n_rot as u32,
                                    pos as u32,
                                    vinfo.rope_mscale,
                                    m.eps,
                                    m.halves,
                                    n as u32,
                                )?;
                            } else {
                                for t in 0..n {
                                    for h in 0..m.n_head {
                                        let qh = self.q + ((t * m.n_head + h) * 2 * hd * 4) as u64;
                                        if let Some(qn) = q_norm {
                                            m.ops.launch_rmsnorm(&self.stream, qh, *qn, qh, hd as u32, m.eps, 1)?;
                                        }
                                        m.ops.launch_rope(
                                            &self.stream,
                                            qh,
                                            vinfo.inv_freq,
                                            1,
                                            hd as u32,
                                            vinfo.n_rot as u32,
                                            (pos + t) as u32,
                                            vinfo.rope_mscale,
                                            m.halves,
                                            1,
                                        )?;
                                    }
                                }
                            }
                            if let Some(kn) = k_norm {
                                m.ops.launch_rmsnorm(&self.stream, self.k, *kn, self.k, hd as u32, m.eps, (n * m.n_head_kv) as u32)?;
                            }
                            if self.kv.is_q8_0() {
                                m.ops.launch_rope(
                                    &self.stream,
                                    self.k,
                                    vinfo.inv_freq,
                                    m.n_head_kv as u32,
                                    hd as u32,
                                    vinfo.n_rot as u32,
                                    pos as u32,
                                    vinfo.rope_mscale,
                                    m.halves,
                                    n as u32,
                                )?;
                                m.attn.launch_kv_write_q8_0(
                                    &self.stream,
                                    self.k,
                                    self.v,
                                    kc,
                                    vc,
                                    (m.n_head_kv * hd) as u32,
                                    pos as u32,
                                    n as u32,
                                    self.kv.n_ctx() as u32,
                                )?;
                            } else {
                                m.attn.launch_rope_kv_write_with(
                                    &self.stream,
                                    self.k,
                                    self.v,
                                    kc,
                                    vc,
                                    vinfo.inv_freq,
                                    m.n_head_kv as u32,
                                    hd as u32,
                                    vinfo.n_rot as u32,
                                    pos as u32,
                                    vinfo.rope_mscale,
                                    m.halves,
                                    n as u32,
                                    self.kv.n_ctx() as u32,
                                    self.kv.is_f16(),
                                )?;
                            }
                            end_lap(t_qn, &self.stream, &mut p_mx_qnorm);
                        } else {
                            if let Some(qn) = q_norm {
                                m.ops.launch_rmsnorm(&self.stream, self.q, *qn, self.q, m.head_dim as u32, m.eps, (n * m.n_head) as u32)?;
                            }
                            if let Some(kn) = k_norm {
                                m.ops.launch_rmsnorm(
                                    &self.stream,
                                    self.k,
                                    *kn,
                                    self.k,
                                    m.head_dim as u32,
                                    m.eps,
                                    (n * m.n_head_kv) as u32,
                                )?;
                            }
                            m.attn.launch_rope_qkv_kv_write_with(
                                &self.stream,
                                self.q,
                                self.k,
                                self.v,
                                kc,
                                vc,
                                vinfo.inv_freq,
                                m.n_head as u32,
                                m.n_head_kv as u32,
                                m.head_dim as u32,
                                vinfo.n_rot as u32,
                                pos as u32,
                                vinfo.rope_mscale,
                                m.halves,
                                n as u32,
                                self.kv.is_f16(),
                            )?;
                        }
                        let params = AttnParams {
                            n_head: m.n_head as u32,
                            n_head_kv: m.n_head_kv as u32,
                            head_dim: m.head_dim as u32,
                            pos0: pos as u32,
                            n: n as u32,
                            n_ctx: self.kv.n_ctx() as u32,
                            attn_scale: m.attn_scale,
                            attn_softcap: m.attn_softcap,
                            window: vinfo.window,
                            gated: *gated,
                        };
                        if let Some(idx) = index {
                            let t_ix = lap(is_prof, &self.stream);
                            let idx_ops = m.indexer.as_ref().ok_or("missing IndexerOps for sparse attention layer")?;
                            let idx_st = self.idx_states.get(li).and_then(Option::as_ref).ok_or("missing IndexerLayerState")?;
                            let idim = idx.dim as u32;
                            let iheads = idx.heads as u32;
                            let q_buf = self.up;
                            let sc_buf = self.sc_buf;
                            // 1. Always write projected token keys into persistent `idx_st.tok_ptr[pos..pos+n]`.
                            let tok_dst = idx_st.tok_ptr + (pos * idx.dim * 4) as u64;
                            self.mm_ext(idx.k.ty, idx.k.ptr, cur_norm, tok_dst, idx.k.rows, idx.k.cols, n)?;
                            // 2. Mean-pool completed blocks `[pos / block .. (pos + n) / block)`, then apply `k_norm` + RoPE.
                            let b_start = pos / idx.block.max(1);
                            let b_end = (pos + n) / idx.block.max(1);
                            if b_end > b_start && idx.block > 0 {
                                let n_pool = b_end - b_start;
                                idx_ops.launch_pool_blocks(
                                    &self.stream,
                                    idx_st.tok_ptr,
                                    idx_st.blk_ptr,
                                    idim,
                                    idx.block as u32,
                                    b_start as u32,
                                    n_pool as u32,
                                )?;
                                let blk_dst = idx_st.blk_ptr + (b_start * idx.dim * 4) as u64;
                                m.ops.launch_rmsnorm(&self.stream, blk_dst, idx.k_norm, blk_dst, idim, m.eps, n_pool as u32)?;
                                for b in b_start..b_end {
                                    let b_ptr = idx_st.blk_ptr + (b * idx.dim * 4) as u64;
                                    m.ops.launch_rope(
                                        &self.stream,
                                        b_ptr,
                                        idx.turns,
                                        1,
                                        idim,
                                        idim,
                                        (b * idx.block) as u32,
                                        vinfo.rope_mscale,
                                        m.halves,
                                        1,
                                    )?;
                                }
                            }
                            // 3. Score ALL completed blocks `0..b_end` when `b_end > idx.keep`; trailing partial block always attended.
                            let n_blocks = (pos + n).div_ceil(idx.block.max(1));
                            if b_end > idx.keep && idx.block > 0 {
                                let norm_last = cur_norm + ((n - 1) * d * 4) as u64;
                                self.mm_ext(idx.q.ty, idx.q.ptr, norm_last, q_buf, idx.q.rows, idx.q.cols, 1)?;
                                m.ops.launch_rmsnorm(&self.stream, q_buf, idx.q_norm, q_buf, idim, m.eps, iheads)?;
                                m.ops.launch_rope(
                                    &self.stream,
                                    q_buf,
                                    vinfo.inv_freq,
                                    iheads,
                                    idim,
                                    vinfo.n_rot as u32,
                                    (pos + n - 1) as u32,
                                    vinfo.rope_mscale,
                                    m.halves,
                                    1,
                                )?;
                                let scale = 1.0 / (idx.dim as f32).sqrt();
                                idx_ops.launch_scores(&self.stream, q_buf, idx_st.blk_ptr, sc_buf, iheads, idim, b_end as u32, scale)?;
                                let mut scores = vec![0.0f32; n_blocks];
                                self.stream.dtoh_async(f32_bytes_mut(&mut scores[..b_end]), sc_buf)?;
                                self.sync_poll()?;
                                let last_blk = (pos + n - 1) / idx.block;
                                let mut mask = indexer::select_top_blocks(&scores[..b_end], idx.keep, last_blk.min(b_end - 1));
                                mask.resize(n_blocks, 0);
                                mask[last_blk] = 1;
                                // `causal_gqa_sparse_ptx` reads `pmask` as `u8` (`n * n_blocks` bytes).
                                let mut mask_u8: Vec<u8> = Vec::with_capacity(n * n_blocks);
                                for _ in 0..n {
                                    for &mbit in &mask {
                                        mask_u8.push(u8::from(mbit != 0));
                                    }
                                }
                                if mask_u8.len() > self.q8_bytes {
                                    return Err("sparse block mask exceeds q8 scratch buffer".into());
                                }
                                self.stream.htod_async(self.q8, &mask_u8)?;
                                end_lap(t_ix, &self.stream, &mut p_mx_idx);
                                let t_gq = lap(is_prof, &self.stream);
                                if m.head_dim == 256 && m.attn_softcap == 0.0 && vinfo.window == 0 {
                                    if self.kv.is_q8_0() {
                                        let split_k = self.gqa_split_k.min(n_blocks.max(1) as u32);
                                        let split_bytes = (split_k as usize).checked_mul(m.n_head).and_then(|v| v.checked_mul(258 * 4));
                                        let fits = split_bytes.is_some_and(|b| b <= self.ffn_mid_bytes);
                                        if n == 1 && split_k > 1 && fits && idx_ops.has_q8_0_splitk() {
                                            idx_ops.launch_gqa_sparse_d256_q8_0_splitk(
                                                &self.stream,
                                                self.q,
                                                kc,
                                                vc,
                                                self.attn_out,
                                                self.ffn_mid,
                                                self.q8,
                                                idx.block as u32,
                                                n_blocks as u32,
                                                m.n_head as u32,
                                                m.n_head_kv as u32,
                                                pos as u32,
                                                self.kv.n_ctx() as u32,
                                                m.attn_scale,
                                                *gated,
                                                split_k,
                                            )?;
                                        } else {
                                            idx_ops.launch_gqa_sparse_d256_q8_0(
                                                &self.stream,
                                                self.q,
                                                kc,
                                                vc,
                                                self.attn_out,
                                                self.q8,
                                                idx.block as u32,
                                                n_blocks as u32,
                                                m.n_head as u32,
                                                m.n_head_kv as u32,
                                                pos as u32,
                                                n as u32,
                                                self.kv.n_ctx() as u32,
                                                m.attn_scale,
                                                *gated,
                                            )?;
                                        }
                                    } else {
                                        idx_ops.launch_gqa_sparse_d256(
                                            &self.stream,
                                            self.q,
                                            kc,
                                            vc,
                                            self.attn_out,
                                            self.q8,
                                            idx.block as u32,
                                            n_blocks as u32,
                                            m.n_head as u32,
                                            m.n_head_kv as u32,
                                            pos as u32,
                                            n as u32,
                                            self.kv.n_ctx() as u32,
                                            m.attn_scale,
                                            *gated,
                                            self.kv.is_f16(),
                                        )?;
                                    }
                                } else {
                                    m.attn.launch_gqa_sparse_with(
                                        &self.stream,
                                        self.q,
                                        kc,
                                        vc,
                                        self.attn_out,
                                        self.q8,
                                        idx.block as u32,
                                        n_blocks as u32,
                                        params,
                                        self.kv.is_f16(),
                                    )?;
                                }
                                end_lap(t_gq, &self.stream, &mut p_mx_gqa);
                            } else {
                                end_lap(t_ix, &self.stream, &mut p_mx_idx);
                                let t_gq = lap(is_prof, &self.stream);
                                if m.head_dim == 256 && m.attn_softcap == 0.0 && vinfo.window == 0 {
                                    // `block_mask = 0` disables masking; pass `block_size = 16` so block loop advances.
                                    if self.kv.is_q8_0() {
                                        idx_ops.launch_gqa_sparse_d256_q8_0(
                                            &self.stream,
                                            self.q,
                                            kc,
                                            vc,
                                            self.attn_out,
                                            0,
                                            16,
                                            0,
                                            m.n_head as u32,
                                            m.n_head_kv as u32,
                                            pos as u32,
                                            n as u32,
                                            self.kv.n_ctx() as u32,
                                            m.attn_scale,
                                            *gated,
                                        )?;
                                    } else {
                                        idx_ops.launch_gqa_sparse_d256(
                                            &self.stream,
                                            self.q,
                                            kc,
                                            vc,
                                            self.attn_out,
                                            0,
                                            16,
                                            0,
                                            m.n_head as u32,
                                            m.n_head_kv as u32,
                                            pos as u32,
                                            n as u32,
                                            self.kv.n_ctx() as u32,
                                            m.attn_scale,
                                            *gated,
                                            self.kv.is_f16(),
                                        )?;
                                    }
                                } else {
                                    m.attn.launch_gqa_with(&self.stream, self.q, kc, vc, self.attn_out, params, self.kv.is_f16())?;
                                }
                                end_lap(t_gq, &self.stream, &mut p_mx_gqa);
                            }
                        } else {
                            m.attn.launch_gqa_with(&self.stream, self.q, kc, vc, self.attn_out, params, self.kv.is_f16())?;
                        }
                        let post_eligible = n == 1
                            && !is_prof
                            && !self.delta_leg_disabled
                            && mixer_inj.is_some()
                            && l.attn_post_norm.is_none()
                            && matches!(&l.ffn_entry, DevEntry::Hyper(_))
                            && l.moe.is_some()
                            && self.moe_cache.is_some()
                            && m.hyper.is_some();
                        if post_eligible {
                            if let Some(g) = self.attn_post_graphs[li].as_mut() {
                                g.replay(&self.stream)?;
                            } else if self.delta_leg_warmed {
                                if let Some(cap_api) = m.capture_api.clone() {
                                    match CapturedDecode::capture(cap_api, &self.stream, || self.launch_attn_post_leg(l)) {
                                        Ok(mut g) => {
                                            g.replay(&self.stream)?;
                                            self.attn_post_graphs[li] = Some(g);
                                        }
                                        Err(_) => {
                                            self.delta_leg_disabled = true;
                                            self.launch_attn_post_leg(l)?;
                                        }
                                    }
                                } else {
                                    self.launch_attn_post_leg(l)?;
                                }
                            } else {
                                self.launch_attn_post_leg(l)?;
                            }
                            attn_post_captured = true;
                            router_ready = true;
                            need_deferred_shared = true;
                            ffn_norm = self.norm_mixed;
                            ffn_inj = Some(self.inj_buf);
                        } else {
                            self.mm_ext(wo.ty, wo.ptr, self.attn_out, self.proj, wo.rows, wo.cols, n)?;
                        }
                    }
                    ExtMixer::Linear(lin) => {
                        let t_dn = lap(is_prof, &self.stream);
                        let dn = m.deltanet.as_ref().ok_or("missing DeltaNetOps for linear attention layer")?;
                        let ds = self.delta_states.get(li).and_then(Option::as_ref).ok_or("missing DeltaNet state buffer")?;
                        let hd = lin.shape.head_dim;
                        let kh = lin.shape.key_heads;
                        let vh = lin.shape.value_heads;
                        let qk_ch = 2 * kh * hd;
                        let ch = qk_ch + vh * hd;
                        self.mm_ext(lin.qkv.ty, lin.qkv.ptr, cur_norm, self.q, lin.qkv.rows, lin.qkv.cols, n)?;
                        self.mm_ext(lin.gate.ty, lin.gate.ptr, cur_norm, self.gate, lin.gate.rows, lin.gate.cols, n)?;
                        self.mm_ext(lin.beta.ty, lin.beta.ptr, cur_norm, self.k, lin.beta.rows, lin.beta.cols, n)?;
                        self.mm_ext(lin.alpha.ty, lin.alpha.ptr, cur_norm, self.v, lin.alpha.rows, lin.alpha.cols, n)?;
                        let conv_mem = ds.conv_mem.as_ref().map_or(0, |(_, p)| *p);
                        let verify_snaps =
                            self.mtp_state.as_ref().is_some_and(|ms| ms.verify_snaps && n > 1 && n <= 1 + ms.delta_snaps.len());
                        if verify_snaps {
                            let scale = 1.0 / (hd as f32).sqrt();
                            for t in 0..n {
                                let q_t = self.q + (t * ch * 4) as u64;
                                let ao_t = self.attn_out + (t * ch * 4) as u64;
                                let v_t = self.v + (t * vh * 4) as u64;
                                let k_t = self.k + (t * vh * 4) as u64;
                                let u_t = self.up + (t * vh * hd * 4) as u64;
                                dn.launch_conv(
                                    &self.stream,
                                    conv_mem,
                                    q_t,
                                    lin.conv,
                                    ao_t,
                                    1,
                                    lin.shape.kernel as u32,
                                    ch as u32,
                                    qk_ch as u32,
                                    m.eps,
                                )?;
                                if conv_mem != 0 {
                                    dn.launch_keep(&self.stream, conv_mem, q_t, conv_mem, lin.shape.kernel as u32, ch as u32, 1)?;
                                }
                                dn.launch_net(
                                    &self.stream,
                                    ao_t,
                                    v_t,
                                    k_t,
                                    lin.decay,
                                    ds.state_ptr,
                                    ds.state_ptr,
                                    u_t,
                                    vh as u32,
                                    kh as u32,
                                    1,
                                    scale,
                                )?;
                                if t + 1 < n {
                                    if let Some(ms) = self.mtp_state.as_mut() {
                                        ms.delta_snaps[t].save_for_ptr(&self.stream, ds.state_ptr)?;
                                        if conv_mem != 0 {
                                            ms.delta_snaps[t].save_for_ptr(&self.stream, conv_mem)?;
                                        }
                                        if let Some((_, ng_p)) = &ds.ng_mem {
                                            ms.delta_snaps[t].save_for_ptr(&self.stream, *ng_p)?;
                                        }
                                        ms.snap_pos[t] = pos + t + 1;
                                    }
                                }
                            }
                        } else {
                            dn.launch_conv(
                                &self.stream,
                                conv_mem,
                                self.q,
                                lin.conv,
                                self.attn_out,
                                n as u32,
                                lin.shape.kernel as u32,
                                ch as u32,
                                qk_ch as u32,
                                m.eps,
                            )?;
                            if conv_mem != 0 {
                                dn.launch_keep(&self.stream, conv_mem, self.q, conv_mem, lin.shape.kernel as u32, ch as u32, n as u32)?;
                            }
                            let scale = 1.0 / (hd as f32).sqrt();
                            dn.launch_net(
                                &self.stream,
                                self.attn_out,
                                self.v,
                                self.k,
                                lin.decay,
                                ds.state_ptr,
                                ds.state_ptr,
                                self.up,
                                vh as u32,
                                kh as u32,
                                n as u32,
                                scale,
                            )?;
                        }
                        dn.launch_gate(&self.stream, self.up, lin.norm, self.gate, vh as u32, n as u32, 0, m.eps, lin.sigmoid_gate)?;
                        self.mm_ext(lin.out.ty, lin.out.ptr, self.gate, self.proj, lin.out.rows, lin.out.cols, n)?;
                        end_lap(t_dn, &self.stream, &mut p_mx_dn);
                    }
                }
                if !attn_post_captured {
                    if let Some(pn) = l.attn_post_norm {
                        m.ops.launch_rmsnorm(&self.stream, self.proj, pn, self.proj, d as u32, m.eps, n as u32)?;
                    }
                    let fuse_attn_share = matches!(&l.ffn_entry, DevEntry::Hyper(_)) && mixer_inj.is_some() && m.hyper.is_some();
                    if !fuse_attn_share {
                        if let (Some(hp), Some(w_ptr)) = (m.hyper.as_ref(), mixer_inj) {
                            hp.launch_share(&self.stream, self.x, self.proj, w_ptr, self.x, n as u32, d as u32, m.streams as u32)?;
                        }
                    }
                    end_lap(t_mx, &self.stream, &mut p_mixer);
                    let t_hy2 = lap(is_prof, &self.stream);
                    ffn_inj = None;
                    ffn_norm = match &l.ffn_entry {
                        DevEntry::Norm(wn) => {
                            m.ops.launch_add_rmsnorm(&self.stream, self.x, self.proj, *wn, self.norm, d as u32, m.eps, n as u32)?;
                            self.norm
                        }
                        DevEntry::Hyper(h) => {
                            let dst = if h.inject.is_some() { Some(self.inj_buf) } else { None };
                            let ptr = self.apply_hyper_entry_fused(h, n, dst, fuse_attn_share.then_some(mixer_inj).flatten())?;
                            ffn_inj = dst;
                            ptr
                        }
                    };
                    end_lap(t_hy2, &self.stream, &mut p_hyper);
                }
            }
            match &l.ffn {
                ExtFfn::Dense { gate, up, down } => {
                    self.mm_ext(gate.ty, gate.ptr, ffn_norm, self.gate, gate.rows, gate.cols, n)?;
                    self.mm_ext(up.ty, up.ptr, ffn_norm, self.up, up.rows, up.cols, n)?;
                    m.ops.launch_glu(&self.stream, m.gelu, self.gate, self.up, self.ffn_mid, (n * gate.rows) as u32)?;
                    self.mm_ext(down.ty, down.ptr, self.ffn_mid, self.proj, down.rows, down.cols, n)?;
                }
                ExtFfn::Experts => {
                    // Only launch GPU `shared` when the `n == 1` cache split path OR `n > 1` static-resident
                    // layer path can use it; `infer-core`'s `moe_ffn` fallback already includes `shared`.
                    // GPU-resident `n > 1` prefill MoE is opt-in (`DRAGGY_CUDA_GPU_PREFILL_MOE=1`) until the
                    // `step 7+` KL drift (`0.1188` vs `0.0134` default) is root-caused.
                    let mtp_gpu_verify = self.mtp_state.as_ref().is_some_and(|ms| ms.verify_snaps)
                        && std::env::var_os("DRAGGY_CUDA_NO_MTP_GPU_VERIFY").is_none();
                    let is_static_full = li < self.static_full_layers
                        && self.moe_cache.is_some()
                        && (mtp_gpu_verify || std::env::var_os("DRAGGY_CUDA_GPU_PREFILL_MOE").is_some());
                    let defer_shared = n == 1
                        && (!router_ready || need_deferred_shared)
                        && l.shared.is_some()
                        && l.moe.is_some()
                        && self.moe_cache.is_some()
                        && m.hyper.is_some();
                    let t_sh = lap(is_prof, &self.stream);
                    let has_shared = if let Some(sh) =
                        l.shared.as_ref().filter(|_| (n == 1 || is_static_full || mtp_gpu_verify) && self.moe_cache.is_some())
                    {
                        if !router_ready && !defer_shared {
                            self.mm_ext(sh.gate.ty, sh.gate.ptr, ffn_norm, self.gate, sh.gate.rows, sh.gate.cols, n)?;
                            self.mm_ext(sh.up.ty, sh.up.ptr, ffn_norm, self.up, sh.up.rows, sh.up.cols, n)?;
                            m.ops.launch_glu(&self.stream, m.gelu, self.gate, self.up, self.ffn_mid, (n * sh.gate.rows) as u32)?;
                            self.mm_ext(sh.down.ty, sh.down.ptr, self.ffn_mid, self.proj, sh.down.rows, sh.down.cols, n)?;
                            if let Some(gs) = sh.gate_s {
                                if let Some(hp) = m.hyper.as_ref() {
                                    hp.launch_shared_sigmoid_gate(&self.stream, ffn_norm, gs, self.proj, d as u32, n as u32)?;
                                } else {
                                    let mut gs_host = vec![0.0f32; d];
                                    self.stream.dtoh_async(f32_bytes_mut(&mut x_host), ffn_norm)?;
                                    self.stream.dtoh_async(f32_bytes_mut(&mut gs_host), gs)?;
                                    self.sync_poll()?;
                                    for t in 0..n {
                                        let factor = qwen4::sigmoid_dot_gate(&x_host[t * d..(t + 1) * d], &gs_host);
                                        let dst = self.proj + (t * d * 4) as u64;
                                        m.ops.launch_scale(&self.stream, dst, dst, factor, d as u32)?;
                                    }
                                }
                            }
                        }
                        true
                    } else {
                        false
                    };
                    end_lap(t_sh, &self.stream, &mut p_shared);
                    // Partition routed experts via MoeExpertCache when available; compute uncached
                    // experts via host `Experts` callback into `self.attn_out` and SUM with `shared`.
                    if let (Some(moe), Some(cache)) = (&l.moe, self.moe_cache.as_mut()) {
                        if n == 1 {
                            let t_rt = lap(is_prof, &self.stream);
                            if !router_ready {
                                m.matmul.launch(
                                    &self.stream,
                                    moe.router.ty,
                                    moe.router.ptr,
                                    ffn_norm,
                                    self.gate,
                                    self.q8,
                                    moe.router.rows,
                                    moe.router.cols,
                                    1,
                                )?;
                            }
                            let ne = moe.n_expert;
                            let r_slice: &[f32] = if let Some(p) = self.pinned_router.as_mut() {
                                self.stream.dtoh_async(f32_bytes_mut(&mut p.as_mut_slice()[..ne]), self.gate)?;
                                stream_sync_poll(&self.stream, self.use_polling, self.done_event.as_ref())?;
                                &p.as_slice()[..ne]
                            } else {
                                router_host.resize(ne, 0.0);
                                self.stream.dtoh_async(f32_bytes_mut(&mut router_host), self.gate)?;
                                stream_sync_poll(&self.stream, self.use_polling, self.done_event.as_ref())?;
                                &router_host[..ne]
                            };
                            let picked = qwen4::select_top_k_experts(
                                r_slice,
                                ne,
                                moe.n_expert_used,
                                moe.sigmoid,
                                moe.bias_host.as_deref(),
                                moe.norm_w,
                                moe.scale,
                                moe.n_group,
                                moe.group_used,
                            );
                            if self.lfu_mode && ne <= self.lfu_ne {
                                for &(e, _) in &picked {
                                    let idx = li * self.lfu_ne + e as usize;
                                    self.lfu_freq[idx] = self.lfu_freq[idx].saturating_add(1);
                                }
                            }
                            let ids: Vec<u16> = picked.iter().map(|&(e, _)| e).collect();
                            let (hits, misses) = cache.partition(li as u16, &ids);
                            p_hits += hits.len() as u64;
                            p_misses += misses.len() as u64;
                            p_hist[misses.len().min(8)] += 1;
                            end_lap(t_rt, &self.stream, &mut p_route);
                            let host_desc = host_experts.get(li).and_then(Option::as_ref);
                            let can_split = (!hits.is_empty() && misses.is_empty()) || host_desc.is_some();
                            if can_split {
                                let slot_ids: Vec<u32> = hits.iter().map(|h| h.slot).collect();
                                let weights: Vec<f32> =
                                    hits.iter().map(|h| picked.iter().find(|&&(e, _)| e == h.expert).map_or(0.0, |&(_, w)| w)).collect();
                                let id_bytes =
                                    std::slice::from_raw_parts(slot_ids.as_ptr().cast::<u8>(), std::mem::size_of_val(slot_ids.as_slice()));
                                let w_bytes = f32_bytes(&weights);
                                let w_off = align_up(id_bytes.len().max(1), ALIGN).ok_or("MoE weight offset overflow")?;
                                if w_off.checked_add(w_bytes.len()).is_none_or(|end| end > self.q8_bytes) {
                                    return Err("MoE slot/weight staging exceeds q8 scratch buffer".into());
                                }
                                let gpu_hits_out = self.attn_out;
                                let q8_ptr = self.q8;
                                let stream_ref = &self.stream;
                                let model_ref = &*self.model;
                                let cache_base = cache.base_ptr();
                                let cache_stride = cache.table().slot_stride() as u64;
                                let run_deferred_shared = || -> Result<(), String> {
                                    if !defer_shared {
                                        return Ok(());
                                    }
                                    let Some(sh) = l.shared.as_ref() else {
                                        return Ok(());
                                    };
                                    model_ref.matmul.launch_with_f16(
                                        stream_ref,
                                        sh.gate.ty,
                                        sh.gate.ptr,
                                        ffn_norm,
                                        self.gate,
                                        q8_ptr,
                                        self.x_f16,
                                        sh.gate.rows,
                                        sh.gate.cols,
                                        1,
                                    )?;
                                    model_ref.matmul.launch_with_f16(
                                        stream_ref, sh.up.ty, sh.up.ptr, ffn_norm, self.up, q8_ptr, self.x_f16, sh.up.rows, sh.up.cols, 1,
                                    )?;
                                    model_ref.ops.launch_glu(
                                        stream_ref,
                                        model_ref.gelu,
                                        self.gate,
                                        self.up,
                                        self.ffn_mid,
                                        sh.gate.rows as u32,
                                    )?;
                                    model_ref.matmul.launch_with_f16(
                                        stream_ref,
                                        sh.down.ty,
                                        sh.down.ptr,
                                        self.ffn_mid,
                                        self.proj,
                                        q8_ptr,
                                        self.x_f16,
                                        sh.down.rows,
                                        sh.down.cols,
                                        1,
                                    )?;
                                    if let (Some(gs), Some(hp)) = (sh.gate_s, model_ref.hyper.as_ref()) {
                                        hp.launch_shared_sigmoid_gate(stream_ref, ffn_norm, gs, self.proj, d as u32, 1)?;
                                    }
                                    Ok(())
                                };
                                let run_gpu_hits = || -> Result<(), String> {
                                    stream_ref.htod_async(q8_ptr, id_bytes)?;
                                    stream_ref.htod_async(q8_ptr + w_off as u64, w_bytes)?;
                                    // `gemv::launch_moe_gemv` overwrites (`st.global.f32`) every output element.
                                    let l = &moe.layout;
                                    model_ref.gemv_fused.launch_moe_gemv(
                                        stream_ref,
                                        l.gate_ty,
                                        cache_base + l.gate_off as u64,
                                        cache_stride,
                                        q8_ptr,
                                        0,
                                        ffn_norm,
                                        self.gate,
                                        l.expert_rows,
                                        l.embd,
                                        hits.len(),
                                    )?;
                                    model_ref.gemv_fused.launch_moe_gemv(
                                        stream_ref,
                                        l.up_ty,
                                        cache_base + l.up_off as u64,
                                        cache_stride,
                                        q8_ptr,
                                        0,
                                        ffn_norm,
                                        self.up,
                                        l.expert_rows,
                                        l.embd,
                                        hits.len(),
                                    )?;
                                    model_ref.ops.launch_glu(
                                        stream_ref,
                                        model_ref.gelu,
                                        self.gate,
                                        self.up,
                                        self.gate,
                                        (hits.len() * l.expert_rows) as u32,
                                    )?;
                                    for a in 0..hits.len() {
                                        let g_in = self.gate + (a * l.expert_rows * 4) as u64;
                                        let d_out = gpu_hits_out + (a * l.embd * 4) as u64;
                                        let id_a = q8_ptr + (a * 4) as u64;
                                        let w_a = q8_ptr + w_off as u64 + (a * 4) as u64;
                                        model_ref.gemv_fused.launch_moe_gemv(
                                            stream_ref,
                                            l.down_ty,
                                            cache_base + l.down_off as u64,
                                            cache_stride,
                                            id_a,
                                            w_a,
                                            g_in,
                                            d_out,
                                            l.embd,
                                            l.expert_rows,
                                            1,
                                        )?;
                                    }
                                    Ok(())
                                };
                                if misses.is_empty() {
                                    run_deferred_shared()?;
                                    run_gpu_hits()?;
                                    if let Some(hp) = m.hyper.as_ref() {
                                        hp.launch_moe_sum_rows(
                                            &self.stream,
                                            gpu_hits_out,
                                            self.proj,
                                            hits.len() as u32,
                                            d as u32,
                                            has_shared,
                                        )?;
                                    } else {
                                        let n_out = hits.len() * d;
                                        let out_slice: &[f32] = if let Some(p) = self.pinned_cold_out.as_mut() {
                                            self.stream.dtoh_async(f32_bytes_mut(&mut p.as_mut_slice()[..n_out]), gpu_hits_out)?;
                                            stream_sync_poll(&self.stream, self.use_polling, self.done_event.as_ref())?;
                                            &p.as_slice()[..n_out]
                                        } else {
                                            gpu_vec.resize(n_out, 0.0);
                                            self.stream.dtoh_async(f32_bytes_mut(&mut gpu_vec), gpu_hits_out)?;
                                            stream_sync_poll(&self.stream, self.use_polling, self.done_event.as_ref())?;
                                            &gpu_vec[..n_out]
                                        };
                                        exp_host[..d].fill(0.0);
                                        for a in 0..hits.len() {
                                            for (acc, &v) in exp_host[..d].iter_mut().zip(&out_slice[a * d..(a + 1) * d]) {
                                                *acc += v;
                                            }
                                        }
                                        if has_shared {
                                            self.stream.htod_async(gpu_hits_out, f32_bytes(&exp_host[..d]))?;
                                            m.ops.launch_add(&self.stream, self.proj, gpu_hits_out, self.proj, d as u32)?;
                                        } else {
                                            self.stream.htod_async(self.proj, f32_bytes(&exp_host[..d]))?;
                                        }
                                    }
                                } else if let Some(desc) = host_desc {
                                    let miss_pairs: Vec<(u16, f32)> = misses
                                        .iter()
                                        .map(|&e| (e, picked.iter().find(|&&(id, _)| id == e).map_or(0.0, |&(_, w)| w)))
                                        .collect();
                                    let x_slice: &[f32] = if let Some(p) = self.pinned_cold_in.as_mut() {
                                        self.stream.dtoh_async(f32_bytes_mut(&mut p.as_mut_slice()[..d]), ffn_norm)?;
                                        stream_sync_poll(&self.stream, self.use_polling, self.done_event.as_ref())?;
                                        &p.as_slice()[..d]
                                    } else {
                                        self.stream.dtoh_async(f32_bytes_mut(&mut x_host[..d]), ffn_norm)?;
                                        stream_sync_poll(&self.stream, self.use_polling, self.done_event.as_ref())?;
                                        &x_host[..d]
                                    };
                                    let t_cd = lap(is_prof, &self.stream);
                                    if hits.is_empty() {
                                        qwen4::run_cold_experts_beside_with(
                                            desc,
                                            &mut cold_handles,
                                            &moe.layout,
                                            x_slice,
                                            &miss_pairs,
                                            m.gelu,
                                            &mut cold_scratch,
                                            run_deferred_shared,
                                        )?;
                                    } else {
                                        qwen4::run_cold_experts_beside_with(
                                            desc,
                                            &mut cold_handles,
                                            &moe.layout,
                                            x_slice,
                                            &miss_pairs,
                                            m.gelu,
                                            &mut cold_scratch,
                                            || {
                                                run_deferred_shared()?;
                                                run_gpu_hits()
                                            },
                                        )?;
                                    }
                                    end_lap(t_cd, &self.stream, &mut p_cold);
                                    // Sum ALL GPU hit outputs (when any) + CPU cold output (+ shared if present).
                                    if !hits.is_empty() {
                                        let n_out = hits.len() * d;
                                        let out_slice: &[f32] = if let Some(p) = self.pinned_cold_out.as_mut() {
                                            self.stream.dtoh_async(f32_bytes_mut(&mut p.as_mut_slice()[..n_out]), gpu_hits_out)?;
                                            stream_sync_poll(&self.stream, self.use_polling, self.done_event.as_ref())?;
                                            &p.as_slice()[..n_out]
                                        } else {
                                            gpu_vec.resize(n_out, 0.0);
                                            self.stream.dtoh_async(f32_bytes_mut(&mut gpu_vec), gpu_hits_out)?;
                                            stream_sync_poll(&self.stream, self.use_polling, self.done_event.as_ref())?;
                                            &gpu_vec[..n_out]
                                        };
                                        for a in 0..hits.len() {
                                            for (acc, &v) in cold_scratch.sum.iter_mut().zip(&out_slice[a * d..(a + 1) * d]) {
                                                *acc += v;
                                            }
                                        }
                                    }
                                    if has_shared {
                                        self.stream.htod_async(gpu_hits_out, f32_bytes(&cold_scratch.sum))?;
                                        m.ops.launch_add(&self.stream, self.proj, gpu_hits_out, self.proj, d as u32)?;
                                    } else {
                                        self.stream.htod_async(self.proj, f32_bytes(&cold_scratch.sum))?;
                                    }
                                    // Non-blocking LFU promotion (opt-out via `DRAGGY_CUDA_NO_LFU_PROMOTE=1`):
                                    // check `copy_stream` readiness FIRST (zero memcpy when DMA is busy),
                                    // require hysteresis (`miss_freq >= min_freq + hyst`), and cap per token.
                                    let legacy_dyn = std::env::var_os("DRAGGY_CUDA_DYNAMIC_PROMOTE").is_some()
                                        && std::env::var_os("DRAGGY_CUDA_NO_DYNAMIC_PROMOTE").is_none();
                                    if lfu_promote
                                        && prom_this_tok < max_prom_tok
                                        && self.lfu_mode
                                        && self.lfu_seeded
                                        && moe.n_expert <= self.lfu_ne
                                    {
                                        let t_pr = lap(is_prof, &self.stream);
                                        if cache.is_copy_ready() {
                                            let min_freq = cache.min_resident_freq().map_or(0, |(_, f)| f);
                                            for &(expert, _) in &miss_pairs {
                                                let key = moe_cache::ExpertKey::new(li as u16, expert);
                                                let mf = self.lfu_freq[li * self.lfu_ne + expert as usize];
                                                if mf >= min_freq.saturating_add(lfu_hysteresis)
                                                    && qwen4::read_expert_bundle(
                                                        desc,
                                                        &mut cold_handles,
                                                        expert,
                                                        &moe.layout,
                                                        &mut prom_buf,
                                                    )
                                                    .is_ok()
                                                {
                                                    if let Ok(Some(_)) = cache.try_promote_async(key, &prom_buf) {
                                                        cache.set_freq(key, mf);
                                                        p_promotes += 1;
                                                        prom_this_tok += 1;
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                        end_lap(t_pr, &self.stream, &mut p_prom);
                                    } else if legacy_dyn {
                                        let min_seen: u16 =
                                            std::env::var("DRAGGY_CUDA_PROMOTE_HITS").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
                                        let t_pr = lap(is_prof, &self.stream);
                                        let mut prom_buf = Vec::new();
                                        for &(expert, _) in &miss_pairs {
                                            let key = moe_cache::ExpertKey::new(li as u16, expert);
                                            let seen = self.cold_counts.entry(key).or_insert(0);
                                            *seen = seen.saturating_add(1);
                                            if *seen >= min_seen
                                                && qwen4::read_expert_bundle(desc, &mut cold_handles, expert, &moe.layout, &mut prom_buf)
                                                    .is_ok()
                                                && cache.try_promote_async(key, &prom_buf).ok().flatten().is_some()
                                            {
                                                p_promotes += 1;
                                            }
                                        }
                                        end_lap(t_pr, &self.stream, &mut p_prom);
                                    }
                                }
                                if let Some(pn) = l.ffn_post_norm {
                                    m.ops.launch_rmsnorm(&self.stream, self.proj, pn, self.proj, d as u32, m.eps, n as u32)?;
                                }
                                if let (Some(hp), Some(w_ptr)) = (m.hyper.as_ref(), ffn_inj) {
                                    hp.launch_share(&self.stream, self.x, self.proj, w_ptr, self.x, n as u32, d as u32, m.streams as u32)?;
                                }
                                if li + 1 == m.ext_layers.len() {
                                    match &m.ext_out_entry {
                                        Some(DevEntry::Norm(on)) => m.ops.launch_add_rmsnorm(
                                            &self.stream,
                                            self.x,
                                            self.proj,
                                            *on,
                                            self.norm,
                                            d as u32,
                                            m.eps,
                                            n as u32,
                                        )?,
                                        Some(DevEntry::Hyper(h)) => out_norm_src = self.apply_hyper_entry(h, n, None)?,
                                        None => {}
                                    }
                                }
                                continue;
                            }
                        } else if is_static_full {
                            // GPU-resident prefill MoE: route all `n` tokens, group by expert, and execute on GPU
                            // straight out of `MoeExpertCache` VRAM slots (zero CPU fallback on layers `0..K`).
                            let cache_base = cache.base_ptr();
                            let cache_stride = cache.table().slot_stride() as u64;
                            let ne = moe.n_expert;
                            let mut expert_slots = Vec::with_capacity(ne);
                            let mut all_hit = true;
                            for e in 0..ne {
                                if let Some((slot, _)) = cache.table().get_readonly(moe_cache::ExpertKey::new(li as u16, e as u16)) {
                                    expert_slots.push(slot);
                                } else {
                                    all_hit = false;
                                    break;
                                }
                            }
                            if all_hit {
                                let t_rt = lap(is_prof, &self.stream);
                                self.mm_ext(moe.router.ty, moe.router.ptr, ffn_norm, self.gate, moe.router.rows, moe.router.cols, n)?;
                                router_host.resize(n * ne, 0.0);
                                self.stream.dtoh_async(f32_bytes_mut(&mut router_host), self.gate)?;
                                self.sync_poll()?;
                                let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
                                for t in 0..n {
                                    let picked = qwen4::select_top_k_experts(
                                        &router_host[t * ne..(t + 1) * ne],
                                        ne,
                                        moe.n_expert_used,
                                        moe.sigmoid,
                                        moe.bias_host.as_deref(),
                                        moe.norm_w,
                                        moe.scale,
                                        moe.n_group,
                                        moe.group_used,
                                    );
                                    for (e, w) in picked {
                                        buckets[e as usize].push((t, w));
                                    }
                                }
                                end_lap(t_rt, &self.stream, &mut p_route);

                                let t_cd = lap(is_prof, &self.stream);
                                let l_exp = &moe.layout;
                                let hp = m.hyper.as_ref().ok_or("missing HyperOps for GPU-resident MoE prefill")?;
                                if !has_shared {
                                    self.stream.htod_async(self.proj, &vec![0u8; n * d * 4])?;
                                }
                                let total_pairs: usize = buckets.iter().map(Vec::len).sum();
                                let mut all_idx = Vec::with_capacity(total_pairs);
                                let mut all_w = Vec::with_capacity(total_pairs);
                                let mut offsets = Vec::with_capacity(ne + 1);
                                offsets.push(0usize);
                                for toks in &buckets {
                                    for &(t, w) in toks {
                                        all_idx.push(t as u32);
                                        all_w.push(w);
                                    }
                                    offsets.push(all_idx.len());
                                }
                                let idx_bytes =
                                    std::slice::from_raw_parts(all_idx.as_ptr().cast::<u8>(), all_idx.len() * std::mem::size_of::<u32>());
                                self.stream.htod_async(self.moe_idx_buf, idx_bytes)?;
                                self.stream.htod_async(self.moe_w_buf, f32_bytes(&all_w))?;
                                for e in 0..ne {
                                    let start = offsets[e];
                                    let end = offsets[e + 1];
                                    if start == end {
                                        continue;
                                    }
                                    let slot = expert_slots[e];
                                    let m_e = end - start;
                                    let idx_ptr = self.moe_idx_buf + (start * 4) as u64;
                                    let w_ptr = self.moe_w_buf + (start * 4) as u64;
                                    hp.launch_moe_gather(&self.stream, ffn_norm, self.attn_out, idx_ptr, m_e as u32, d as u32)?;
                                    let slot_base = cache_base + slot as u64 * cache_stride;
                                    self.mm_ext(
                                        l_exp.gate_ty,
                                        slot_base + l_exp.gate_off as u64,
                                        self.attn_out,
                                        self.gate,
                                        l_exp.expert_rows,
                                        l_exp.embd,
                                        m_e,
                                    )?;
                                    self.mm_ext(
                                        l_exp.up_ty,
                                        slot_base + l_exp.up_off as u64,
                                        self.attn_out,
                                        self.up,
                                        l_exp.expert_rows,
                                        l_exp.embd,
                                        m_e,
                                    )?;
                                    m.ops.launch_glu(
                                        &self.stream,
                                        m.gelu,
                                        self.gate,
                                        self.up,
                                        self.ffn_mid,
                                        (m_e * l_exp.expert_rows) as u32,
                                    )?;
                                    self.mm_ext(
                                        l_exp.down_ty,
                                        slot_base + l_exp.down_off as u64,
                                        self.ffn_mid,
                                        self.attn_out,
                                        l_exp.embd,
                                        l_exp.expert_rows,
                                        m_e,
                                    )?;
                                    hp.launch_moe_scatter_add(
                                        &self.stream,
                                        self.attn_out,
                                        self.proj,
                                        idx_ptr,
                                        w_ptr,
                                        m_e as u32,
                                        d as u32,
                                    )?;
                                    p_hits += m_e as u64;
                                }
                                end_lap(t_cd, &self.stream, &mut p_cold);
                                if let Some(pn) = l.ffn_post_norm {
                                    m.ops.launch_rmsnorm(&self.stream, self.proj, pn, self.proj, d as u32, m.eps, n as u32)?;
                                }
                                if let (Some(hp), Some(w_ptr)) = (m.hyper.as_ref(), ffn_inj) {
                                    hp.launch_share(&self.stream, self.x, self.proj, w_ptr, self.x, n as u32, d as u32, m.streams as u32)?;
                                }
                                if li + 1 == m.ext_layers.len() {
                                    match &m.ext_out_entry {
                                        Some(DevEntry::Norm(on)) => m.ops.launch_add_rmsnorm(
                                            &self.stream,
                                            self.x,
                                            self.proj,
                                            *on,
                                            self.norm,
                                            d as u32,
                                            m.eps,
                                            n as u32,
                                        )?,
                                        Some(DevEntry::Hyper(h)) => out_norm_src = self.apply_hyper_entry(h, n, None)?,
                                        None => {}
                                    }
                                }
                                continue;
                            }
                        } else if mtp_gpu_verify && std::env::var_os("DRAGGY_CUDA_MTP_DEDUP").is_some() {
                            if let Some(desc) = host_experts.get(li).and_then(Option::as_ref) {
                                let t_rt = lap(is_prof, &self.stream);
                                let ne = moe.n_expert;
                                self.mm_ext(moe.router.ty, moe.router.ptr, ffn_norm, self.gate, moe.router.rows, moe.router.cols, n)?;
                                router_host.resize(n * ne, 0.0);
                                self.stream.dtoh_async(f32_bytes_mut(&mut router_host), self.gate)?;
                                self.stream.dtoh_async(f32_bytes_mut(&mut x_host), ffn_norm)?;
                                self.sync_poll()?;
                                picked_per_tok.clear();
                                for t in 0..n {
                                    picked_per_tok.push(qwen4::select_top_k_experts(
                                        &router_host[t * ne..(t + 1) * ne],
                                        ne,
                                        moe.n_expert_used,
                                        moe.sigmoid,
                                        moe.bias_host.as_deref(),
                                        moe.norm_w,
                                        moe.scale,
                                        moe.n_group,
                                        moe.group_used,
                                    ));
                                }
                                end_lap(t_rt, &self.stream, &mut p_route);
                                let t_cd = lap(is_prof, &self.stream);
                                let mut handles = Handles::default();
                                qwen4::run_cold_batch_dedup_with(
                                    desc,
                                    &mut handles,
                                    &moe.layout,
                                    &x_host,
                                    &picked_per_tok,
                                    m.gelu,
                                    &mut exp_host,
                                    &mut batch_cold_scratch,
                                    || Ok(()),
                                )?;
                                end_lap(t_cd, &self.stream, &mut p_cold);
                                if has_shared {
                                    self.stream.htod_async(self.attn_out, f32_bytes(&exp_host))?;
                                    m.ops.launch_add(&self.stream, self.proj, self.attn_out, self.proj, (n * d) as u32)?;
                                } else {
                                    self.stream.htod_async(self.proj, f32_bytes(&exp_host))?;
                                }
                                p_misses += (n * moe.n_expert_used) as u64;
                                if let Some(pn) = l.ffn_post_norm {
                                    m.ops.launch_rmsnorm(&self.stream, self.proj, pn, self.proj, d as u32, m.eps, n as u32)?;
                                }
                                if let (Some(hp), Some(w_ptr)) = (m.hyper.as_ref(), ffn_inj) {
                                    hp.launch_share(&self.stream, self.x, self.proj, w_ptr, self.x, n as u32, d as u32, m.streams as u32)?;
                                }
                                if li + 1 == m.ext_layers.len() {
                                    if let Some(ms) = self.mtp_state.as_mut() {
                                        let hc = m.streams.max(1);
                                        let src = self.x + ((n - 1) * hc * d * 4) as u64;
                                        self.stream.dtod_async(ms.h_nextn, src, hc * d * 4)?;
                                        ms.h_ready = true;
                                    }
                                    match &m.ext_out_entry {
                                        Some(DevEntry::Norm(on)) => m.ops.launch_add_rmsnorm(
                                            &self.stream,
                                            self.x,
                                            self.proj,
                                            *on,
                                            self.norm,
                                            d as u32,
                                            m.eps,
                                            n as u32,
                                        )?,
                                        Some(DevEntry::Hyper(h)) => out_norm_src = self.apply_hyper_entry(h, n, None)?,
                                        None => {}
                                    }
                                }
                                continue;
                            }
                        }
                    }
                    let t_cb = lap(is_prof, &self.stream);
                    // When LFU warm-seeding is active and hasn't seeded yet, record `pp` router frequencies
                    // across all 40 layers so decode begins with the global top-`max_slots` hot experts in VRAM.
                    if self.lfu_mode && !self.lfu_seeded && n > 1 && self.moe_cache.is_some() {
                        if let Some(moe) = l.moe.as_ref().filter(|mo| mo.n_expert <= self.lfu_ne) {
                            let ne = moe.n_expert;
                            self.mm_ext(moe.router.ty, moe.router.ptr, ffn_norm, self.gate, moe.router.rows, moe.router.cols, n)?;
                            router_host.resize(n * ne, 0.0);
                            self.stream.dtoh_async(f32_bytes_mut(&mut router_host), self.gate)?;
                            stream_sync_poll(&self.stream, self.use_polling, self.done_event.as_ref())?;
                            for t in 0..n {
                                let picked = qwen4::select_top_k_experts(
                                    &router_host[t * ne..(t + 1) * ne],
                                    ne,
                                    moe.n_expert_used,
                                    moe.sigmoid,
                                    moe.bias_host.as_deref(),
                                    moe.norm_w,
                                    moe.scale,
                                    moe.n_group,
                                    moe.group_used,
                                );
                                for (e, _) in picked {
                                    let idx = li * self.lfu_ne + e as usize;
                                    self.lfu_freq[idx] = self.lfu_freq[idx].saturating_add(1);
                                }
                            }
                        }
                    }
                    self.stream.dtoh_async(f32_bytes_mut(&mut x_host), ffn_norm)?;
                    self.stream.sync()?;
                    exp_host.fill(0.0);
                    experts(li, &x_host, &mut exp_host)?;
                    // `infer-core`'s `moe_ffn` callback already includes `shared`, so overwrite `self.proj`.
                    self.stream.htod_async(self.proj, f32_bytes(&exp_host))?;
                    end_lap(t_cb, &self.stream, &mut p_cb);
                }
            }
            if let Some(pn) = l.ffn_post_norm {
                m.ops.launch_rmsnorm(&self.stream, self.proj, pn, self.proj, d as u32, m.eps, n as u32)?;
            }
            if let (Some(hp), Some(w_ptr)) = (m.hyper.as_ref(), ffn_inj) {
                hp.launch_share(&self.stream, self.x, self.proj, w_ptr, self.x, n as u32, d as u32, m.streams as u32)?;
            }
            if li + 1 == m.ext_layers.len() {
                if let Some(ms) = self.mtp_state.as_mut() {
                    let hc = m.streams.max(1);
                    let src = self.x + ((n - 1) * hc * d * 4) as u64;
                    self.stream.dtod_async(ms.h_nextn, src, hc * d * 4)?;
                    ms.h_ready = true;
                }
                match &m.ext_out_entry {
                    Some(DevEntry::Norm(on)) => {
                        m.ops.launch_add_rmsnorm(&self.stream, self.x, self.proj, *on, self.norm, d as u32, m.eps, n as u32)?
                    }
                    Some(DevEntry::Hyper(h)) => out_norm_src = self.apply_hyper_entry(h, n, None)?,
                    None => {}
                }
            }
        }
        let (out_n, norm_ptr) = if all { (n, out_norm_src) } else { (1, out_norm_src + ((n - 1) * d * 4) as u64) };
        let t_lm = lap(is_prof, &self.stream);
        self.mm_ext(m.out.ty, m.out.ptr, norm_ptr, self.logits, m.out.rows, m.out.cols, out_n)?;
        let start = logits.len();
        logits.resize(start + out_n * m.n_vocab, 0.0);
        if out_n == 1 {
            if let Some(p) = self.pinned_logits.as_mut() {
                self.stream.dtoh_async(f32_bytes_mut(&mut p.as_mut_slice()[..m.n_vocab]), self.logits)?;
                stream_sync_poll(&self.stream, self.use_polling, self.done_event.as_ref())?;
                logits[start..].copy_from_slice(&p.as_slice()[..m.n_vocab]);
            } else {
                self.stream.dtoh_async(f32_bytes_mut(&mut logits[start..]), self.logits)?;
                self.sync_poll()?;
            }
        } else {
            self.stream.dtoh_async(f32_bytes_mut(&mut logits[start..]), self.logits)?;
            self.sync_poll()?;
        }
        let mut p_lm = 0.0f64;
        end_lap(t_lm, &self.stream, &mut p_lm);
        if let Some(prof) = self.prof.as_mut() {
            let ph = if n > 1 { &mut prof.pp_ms } else { &mut prof.tg_ms };
            ph.calls += 1;
            ph.tokens += n as u64;
            ph.hyper_ms += p_hyper;
            ph.ngram_ms += p_ngram;
            ph.mixer_ms += p_mixer;
            ph.moe_shared_ms += p_shared;
            ph.moe_route_ms += p_route;
            ph.moe_cold_ms += p_cold;
            ph.moe_cb_ms += p_cb;
            ph.moe_promote_ms += p_prom;
            ph.lm_head_ms += p_lm;
            ph.mx_dn_ms += p_mx_dn;
            ph.mx_qnorm_ms += p_mx_qnorm;
            ph.mx_idx_ms += p_mx_idx;
            ph.mx_gqa_ms += p_mx_gqa;
            ph.hits += p_hits;
            ph.misses += p_misses;
            ph.promotes += p_promotes;
            for (dst, &s) in ph.miss_hist.iter_mut().zip(&p_hist) {
                *dst += s;
            }
        }
        if self.lfu_mode && !self.lfu_seeded && n > 1 && !host_experts.is_empty() {
            if let Some(cache) = self.moe_cache.as_mut() {
                let max_slots = cache.table().max_slots();
                let mut ranked: Vec<(u32, usize, u16)> = Vec::new();
                for (li, l) in m.ext_layers.iter().enumerate() {
                    let (Some(moe), Some(_)) = (&l.moe, host_experts.get(li).and_then(Option::as_ref)) else {
                        continue;
                    };
                    if moe.n_expert > self.lfu_ne {
                        continue;
                    }
                    for e in 0..moe.n_expert {
                        let f = self.lfu_freq[li * self.lfu_ne + e];
                        if f > 0 {
                            ranked.push((f, li, e as u16));
                        }
                    }
                }
                if !ranked.is_empty() {
                    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
                    ranked.truncate(max_slots);
                    let mut target = std::collections::HashSet::with_capacity(ranked.len());
                    for &(_, li, e) in &ranked {
                        target.insert(moe_cache::ExpertKey::new(li as u16, e));
                    }
                    for key in cache.resident_keys() {
                        if target.contains(&key) {
                            let f = self.lfu_freq[key.layer as usize * self.lfu_ne + key.expert as usize];
                            cache.set_freq(key, f.max(1));
                        } else {
                            cache.set_freq(key, 0);
                        }
                    }
                    let mut prom_buf = Vec::new();
                    let mut uploaded = 0usize;
                    let mut kept = 0usize;
                    for &(f, li, e) in &ranked {
                        let key = moe_cache::ExpertKey::new(li as u16, e);
                        if cache.table().get_readonly(key).is_some() {
                            kept += 1;
                            continue;
                        }
                        if let (Some(moe), Some(desc)) = (&m.ext_layers[li].moe, host_experts.get(li).and_then(Option::as_ref)) {
                            if qwen4::read_expert_bundle(desc, &mut cold_handles, e, &moe.layout, &mut prom_buf).is_ok()
                                && cache.promote_async(key, &prom_buf).ok().flatten().is_some()
                            {
                                cache.set_freq(key, f.max(1));
                                uploaded += 1;
                            }
                        }
                    }
                    if uploaded > 0 {
                        let _ = cache.finish_promotions();
                    }
                    self.static_full_layers = 0;
                    self.lfu_seeded = true;
                    if is_prof {
                        eprintln!("[qwen4-prof] lfu_reseed: target={} kept={kept} uploaded={uploaded}", ranked.len());
                    }
                }
            }
        }
        if n == 1 && !is_prof {
            self.delta_leg_warmed = true;
        }
        self.cur_pos = pos + n;
        self.stats.submits += 1;
        Ok(())
    }
}

impl GraphSession for CudaGraphSession {
    fn max_batch(&self, all: bool) -> usize {
        if all {
            self.max_batch.min(MAX_ALL_BATCH)
        } else {
            self.max_batch
        }
    }

    fn input(&mut self, n: usize) -> &mut [f32] {
        let len = n * self.model.n_embd;
        if let Some(p) = self.pinned_in.as_mut() {
            &mut p.as_mut_slice()[..len]
        } else {
            &mut self.host_in[..len]
        }
    }

    fn rows(&mut self, n: usize) -> &mut [f32] {
        if !self.model.has_ngrams {
            return &mut [];
        }
        let len = n * self.model.n_embd;
        if let Some(p) = self.pinned_rows.as_mut() {
            &mut p.as_mut_slice()[..len]
        } else {
            &mut self.host_rows[..len]
        }
    }

    fn forward_with_experts(
        &mut self,
        n: usize,
        pos: usize,
        all: bool,
        logits: &mut Vec<f32>,
        experts: &mut Experts,
        host_experts: &[Option<DecoderExperts<'_>>],
    ) -> Result<(), String> {
        // SAFETY: `self.model` (`Arc<LoadedModel>`) keeps context and weights alive; serialized by `m.lock`.
        unsafe {
            if n == 0 {
                return Ok(());
            }
            if n > self.max_batch(all) {
                return Err(format!("batch {n} exceeds max_batch {} (all={all})", self.max_batch(all)));
            }
            if pos + n > self.kv.n_ctx() {
                return Err(format!("position {} exceeds n_ctx {}", pos + n, self.kv.n_ctx()));
            }
            if !self.model.ext_layers.is_empty() {
                let model = self.model.clone();
                let _guard = model.lock.lock().map_err(|_| "CUDA model lock poisoned".to_string())?;
                if (model.api.ctx_set_current)(model.ctx.raw) != 0 {
                    return Err("cuCtxSetCurrent failed".into());
                }
                return self.forward_extended(n, pos, all, logits, experts, host_experts);
            }
            self.forward(n, pos, all, logits, experts)
        }
    }

    fn forward(&mut self, n: usize, pos: usize, all: bool, logits: &mut Vec<f32>, experts: &mut Experts) -> Result<(), String> {
        // SAFETY: `self.model` (`Arc<LoadedModel>`) keeps context and weights alive; serialized by `m.lock`.
        unsafe {
            if n == 0 {
                return Ok(());
            }
            if n > self.max_batch(all) {
                return Err(format!("batch {n} exceeds max_batch {} (all={all})", self.max_batch(all)));
            }
            if pos + n > self.kv.n_ctx() {
                return Err(format!("position {} exceeds n_ctx {}", pos + n, self.kv.n_ctx()));
            }
            if !self.model.ext_layers.is_empty() {
                let model = self.model.clone();
                let _guard = model.lock.lock().map_err(|_| "CUDA model lock poisoned".to_string())?;
                if (model.api.ctx_set_current)(model.ctx.raw) != 0 {
                    return Err("cuCtxSetCurrent failed".into());
                }
                return self.forward_extended(n, pos, all, logits, experts, &[]);
            }
            let m = &*self.model;
            let _guard = m.lock.lock().map_err(|_| "CUDA model lock poisoned".to_string())?;
            if (m.api.ctx_set_current)(m.ctx.raw) != 0 {
                return Err("cuCtxSetCurrent failed".into());
            }
            let (d, qd, kvd) = (m.n_embd, m.n_head * m.head_dim, m.n_head_kv * m.head_dim);
            let timing = self.times.timing;
            if timing != Timing::Off && self.timer.is_none() {
                if let Some(ev_api) = EventApi::load() {
                    self.timer = Some(EventTimer::new(Arc::new(ev_api))?);
                }
            }
            let whole = timing == Timing::Whole;
            if let Some(cap_api) =
                m.capture_api.as_ref().filter(|_| n == 1 && !all && self.decode_warmed && !self.capture_disabled && timing != Timing::Each)
            {
                let out_buf = self.logits;
                let stream = &self.stream;
                let kv = &self.kv;
                let d_pos_ptr = self.d_pos.ptr();
                let (x, norm, q, k, v, attn_out, proj, gate, up, ffn_mid, q8) =
                    (self.x, self.norm, self.q, self.k, self.v, self.attn_out, self.proj, self.gate, self.up, self.ffn_mid, self.q8);
                let (norm_ctr, norm_ss) = (self.norm_ctr, self.norm_ss);
                let pin_logits = self.pinned_logits.as_mut().map(|p| p.as_mut_slice());
                let want_cap_dtoh = pin_logits.is_some();
                let want_cap_htod =
                    std::env::var_os("DRAGGY_CUDA_NO_GRAPH_HTOD").is_none() && self.pinned_pos.is_some() && self.pinned_in.is_some();
                if self.captured.is_none() {
                    let cap_api = cap_api.clone();
                    let pin_pos_ref = self.pinned_pos.as_ref().filter(|_| want_cap_htod);
                    let pin_in_ref = self.pinned_in.as_ref().filter(|_| want_cap_htod);
                    match CapturedDecode::capture(cap_api, stream, || {
                        if let (Some(pp), Some(pi)) = (pin_pos_ref, pin_in_ref) {
                            let pos_bytes = std::slice::from_raw_parts(pp.as_slice().as_ptr().cast::<u8>(), size_of::<u32>());
                            stream.htod_async(d_pos_ptr, pos_bytes)?;
                            stream.htod_async(x, f32_bytes(&pi.as_slice()[..d]))?;
                        }
                        m.ops.launch_rmsnorm(stream, x, m.layers[0].attn_norm, norm, d as u32, m.eps, 1)?;
                        for (li, l) in m.layers.iter().enumerate() {
                            let qkv_fused_gemv = m.use_fused_gemv
                                && l.wk.ty == l.wq.ty
                                && l.wv.ty == l.wq.ty
                                && l.wk.cols == l.wq.cols
                                && l.wv.cols == l.wq.cols
                                && ((l.wq.ty == GgmlType::Q4K && l.wq.cols % 256 == 0)
                                    || (l.wq.ty == GgmlType::Q8_0 && l.wq.cols % 32 == 0));
                            if qkv_fused_gemv {
                                m.gemv_fused.launch_qkv(
                                    stream, l.wq.ty, l.wq.ptr, l.wk.ptr, l.wv.ptr, norm, q, k, v, l.wq.rows, l.wk.rows, l.wv.rows,
                                    l.wq.cols,
                                )?;
                            } else {
                                m.matmul.launch(stream, l.wq.ty, l.wq.ptr, norm, q, q8, l.wq.rows, l.wq.cols, 1)?;
                                m.matmul.launch(stream, l.wk.ty, l.wk.ptr, norm, k, q8, l.wk.rows, l.wk.cols, 1)?;
                                m.matmul.launch(stream, l.wv.ty, l.wv.ptr, norm, v, q8, l.wv.rows, l.wv.cols, 1)?;
                            }
                            if let Some(qn) = l.q_norm {
                                m.ops.launch_rmsnorm(stream, q, qn, q, m.head_dim as u32, m.eps, m.n_head as u32)?;
                            }
                            if let Some(kn) = l.k_norm {
                                m.ops.launch_rmsnorm(stream, k, kn, k, m.head_dim as u32, m.eps, m.n_head_kv as u32)?;
                            }
                            let view = &m.views[l.view];
                            let (kc, vc) = kv.layer(li).ok_or("missing KV cache layer")?;
                            if kv.is_q8_0() {
                                m.ops.launch_rope_dpos(
                                    stream,
                                    q,
                                    view.inv_freq,
                                    m.n_head as u32,
                                    m.head_dim as u32,
                                    view.n_rot as u32,
                                    d_pos_ptr,
                                    view.rope_mscale,
                                    m.halves,
                                    1,
                                )?;
                                m.ops.launch_rope_dpos(
                                    stream,
                                    k,
                                    view.inv_freq,
                                    m.n_head_kv as u32,
                                    m.head_dim as u32,
                                    view.n_rot as u32,
                                    d_pos_ptr,
                                    view.rope_mscale,
                                    m.halves,
                                    1,
                                )?;
                                m.attn.launch_kv_write_q8_0_dpos(stream, k, v, kc, vc, kvd as u32, d_pos_ptr, 1, kv.n_ctx() as u32)?;
                            } else if m.use_fused_rope {
                                m.attn.launch_rope_qkv_kv_write_dpos_with(
                                    stream,
                                    q,
                                    k,
                                    v,
                                    kc,
                                    vc,
                                    view.inv_freq,
                                    m.n_head as u32,
                                    m.n_head_kv as u32,
                                    m.head_dim as u32,
                                    view.n_rot as u32,
                                    d_pos_ptr,
                                    view.rope_mscale,
                                    m.halves,
                                    kv.is_f16(),
                                )?;
                            } else {
                                m.ops.launch_rope_dpos(
                                    stream,
                                    q,
                                    view.inv_freq,
                                    m.n_head as u32,
                                    m.head_dim as u32,
                                    view.n_rot as u32,
                                    d_pos_ptr,
                                    view.rope_mscale,
                                    m.halves,
                                    1,
                                )?;
                                m.attn.launch_rope_kv_write_dpos_with(
                                    stream,
                                    k,
                                    v,
                                    kc,
                                    vc,
                                    view.inv_freq,
                                    m.n_head_kv as u32,
                                    m.head_dim as u32,
                                    view.n_rot as u32,
                                    d_pos_ptr,
                                    view.rope_mscale,
                                    m.halves,
                                    1,
                                    kv.is_f16(),
                                )?;
                            }
                            let attn_params = AttnParams {
                                n_head: m.n_head as u32,
                                n_head_kv: m.n_head_kv as u32,
                                head_dim: m.head_dim as u32,
                                pos0: 0,
                                n: 1,
                                n_ctx: kv.n_ctx() as u32,
                                attn_scale: m.attn_scale,
                                attn_softcap: m.attn_softcap,
                                window: view.window,
                                gated: false,
                            };
                            if kv.is_q8_0() {
                                m.attn.launch_causal_gqa_q8_0_dpos(stream, q, kc, vc, attn_out, d_pos_ptr, attn_params)?;
                            } else {
                                m.attn.launch_gqa_dpos_with(stream, q, kc, vc, attn_out, d_pos_ptr, attn_params, kv.is_f16())?;
                            }
                            let wo_add = m.use_gemv_add
                                && l.attn_post_norm.is_none()
                                && gemv::supports(l.wo.ty)
                                && ptx::kernel(l.wo.ty).is_some_and(|k| l.wo.cols % k.be == 0);
                            if wo_add && m.use_fused_add_norm {
                                m.gemv_fused.launch_add_rmsnorm(
                                    stream, l.wo.ty, l.wo.ptr, attn_out, x, l.wo.rows, l.wo.cols, l.ffn_norm, norm, norm_ctr, norm_ss,
                                    m.eps,
                                )?;
                            } else if wo_add {
                                m.gemv_fused.launch_add(stream, l.wo.ty, l.wo.ptr, attn_out, x, l.wo.rows, l.wo.cols)?;
                                m.ops.launch_rmsnorm(stream, x, l.ffn_norm, norm, d as u32, m.eps, 1)?;
                            } else {
                                m.matmul.launch(stream, l.wo.ty, l.wo.ptr, attn_out, proj, q8, l.wo.rows, l.wo.cols, 1)?;
                                if let Some(pn) = l.attn_post_norm {
                                    m.ops.launch_rmsnorm(stream, proj, pn, proj, d as u32, m.eps, 1)?;
                                }
                                m.ops.launch_add_rmsnorm(stream, x, proj, l.ffn_norm, norm, d as u32, m.eps, 1)?;
                            }
                            let gu_fused = m.use_fused_gemv
                                && l.gate.ty == l.up.ty
                                && l.gate.rows == l.up.rows
                                && l.gate.cols == l.up.cols
                                && ((l.gate.ty == GgmlType::Q4K && l.gate.cols % 256 == 0)
                                    || (l.gate.ty == GgmlType::Q8_0 && l.gate.cols % 32 == 0));
                            if gu_fused {
                                m.gemv_fused.launch_gate_up_glu(
                                    stream,
                                    l.gate.ty,
                                    l.gate.ptr,
                                    l.up.ptr,
                                    norm,
                                    ffn_mid,
                                    l.gate.rows,
                                    l.gate.cols,
                                    m.gelu,
                                )?;
                            } else {
                                m.matmul.launch(stream, l.gate.ty, l.gate.ptr, norm, gate, q8, l.gate.rows, l.gate.cols, 1)?;
                                m.matmul.launch(stream, l.up.ty, l.up.ptr, norm, up, q8, l.up.rows, l.up.cols, 1)?;
                                m.ops.launch_glu(stream, m.gelu, gate, up, ffn_mid, m.n_ff as u32)?;
                            }
                            let next_norm = m.layers.get(li + 1).map_or(m.out_norm, |nl| nl.attn_norm);
                            let down_add = m.use_gemv_add
                                && l.ffn_post_norm.is_none()
                                && gemv::supports(l.down.ty)
                                && ptx::kernel(l.down.ty).is_some_and(|k| l.down.cols % k.be == 0);
                            if down_add && m.use_fused_add_norm {
                                m.gemv_fused.launch_add_rmsnorm(
                                    stream,
                                    l.down.ty,
                                    l.down.ptr,
                                    ffn_mid,
                                    x,
                                    l.down.rows,
                                    l.down.cols,
                                    next_norm,
                                    norm,
                                    norm_ctr,
                                    norm_ss,
                                    m.eps,
                                )?;
                            } else if down_add {
                                m.gemv_fused.launch_add(stream, l.down.ty, l.down.ptr, ffn_mid, x, l.down.rows, l.down.cols)?;
                                m.ops.launch_rmsnorm(stream, x, next_norm, norm, d as u32, m.eps, 1)?;
                            } else {
                                m.matmul.launch(stream, l.down.ty, l.down.ptr, ffn_mid, proj, q8, l.down.rows, l.down.cols, 1)?;
                                if let Some(pn) = l.ffn_post_norm {
                                    m.ops.launch_rmsnorm(stream, proj, pn, proj, d as u32, m.eps, 1)?;
                                }
                                m.ops.launch_add_rmsnorm(stream, x, proj, next_norm, norm, d as u32, m.eps, 1)?;
                            }
                        }
                        m.matmul.launch(stream, m.out.ty, m.out.ptr, norm, out_buf, q8, m.out.rows, m.out.cols, 1)?;
                        if let Some(dst) = pin_logits {
                            stream.dtoh_async(f32_bytes_mut(dst), out_buf)?;
                        }
                        Ok(())
                    }) {
                        Ok(cap) => {
                            self.captured = Some(cap);
                            self.captured_htod = want_cap_htod;
                            self.captured_dtoh = want_cap_dtoh;
                        }
                        Err(_) => {
                            self.capture_disabled = true;
                            self.captured_htod = false;
                            self.captured_dtoh = false;
                        }
                    }
                }
                if let Some(cap) = self.captured.as_mut() {
                    if self.captured_htod {
                        if let Some(pp) = self.pinned_pos.as_mut() {
                            pp.as_mut_slice()[0] = pos as u32;
                        }
                    } else {
                        self.d_pos.write_async(&self.stream, pos as u32)?;
                        let in_slice = if let Some(p) = self.pinned_in.as_ref() { &p.as_slice()[..d] } else { &self.host_in[..d] };
                        self.stream.htod_async(self.x, f32_bytes(in_slice))?;
                    }
                    if whole {
                        if let Some(t) = self.timer.as_ref() {
                            t.begin(&self.stream)?;
                        }
                    }
                    cap.replay(&self.stream)?;
                    if whole {
                        if let Some(t) = self.timer.as_ref() {
                            let ms = t.finish_ms(&self.stream)?;
                            self.times.add(part::GPU, ms);
                        }
                    }
                    if self.captured_dtoh {
                        if let Some(ev) = self.done_event.as_ref().filter(|_| self.use_polling) {
                            ev.record(&self.stream)?;
                            ev.wait_poll()?;
                        } else {
                            self.stream.sync()?;
                        }
                        let src = self.pinned_logits.as_ref().ok_or("missing pinned_logits")?;
                        logits.extend_from_slice(&src.as_slice()[..m.n_vocab]);
                    } else {
                        let start = logits.len();
                        logits.resize(start + m.n_vocab, 0.0);
                        self.stream.dtoh_async(f32_bytes_mut(&mut logits[start..]), self.logits)?;
                        self.stream.sync()?;
                    }
                    self.stats.submits += 1;
                    return Ok(());
                }
            }
            let in_slice = if let Some(p) = self.pinned_in.as_ref() { &p.as_slice()[..n * d] } else { &self.host_in[..n * d] };
            self.stream.htod_async(self.x, f32_bytes(in_slice))?;
            if whole {
                if let Some(t) = self.timer.as_ref() {
                    t.begin(&self.stream)?;
                }
            }
            let timer = self.timer.as_ref();
            let stream = &self.stream;
            let times = &mut self.times;
            let _ = kvd;
            let l0 = &m.layers[0];
            let l0_qkv_f16 = m.matmul.will_use_f16_mma(l0.wq.ty, l0.wq.cols, n)
                && m.matmul.will_use_f16_mma(l0.wk.ty, l0.wk.cols, n)
                && m.matmul.will_use_f16_mma(l0.wv.ty, l0.wv.cols, n);
            time_op(timer, stream, times, "rmsnorm", || {
                if l0_qkv_f16 {
                    m.ops.launch_rmsnorm_f16(stream, self.x, l0.attn_norm, self.norm, self.x_f16, d as u32, m.eps, n as u32)
                } else {
                    m.ops.launch_rmsnorm(stream, self.x, l0.attn_norm, self.norm, d as u32, m.eps, n as u32)
                }
            })?;

            for (li, l) in m.layers.iter().enumerate() {
                let qkv_fused_gemv = n == 1
                    && m.use_fused_gemv
                    && l.wk.ty == l.wq.ty
                    && l.wv.ty == l.wq.ty
                    && l.wk.cols == l.wq.cols
                    && l.wv.cols == l.wq.cols
                    && ((l.wq.ty == GgmlType::Q4K && l.wq.cols % 256 == 0) || (l.wq.ty == GgmlType::Q8_0 && l.wq.cols % 32 == 0));
                let qkv_shared_f16 = m.matmul.will_use_f16_mma(l.wq.ty, l.wq.cols, n)
                    && m.matmul.will_use_f16_mma(l.wk.ty, l.wk.cols, n)
                    && m.matmul.will_use_f16_mma(l.wv.ty, l.wv.cols, n);
                let qkv_shared_q8 = m.matmul.will_use_q8(l.wq.ty, l.wq.cols, n)
                    && m.matmul.will_use_q8(l.wk.ty, l.wk.cols, n)
                    && m.matmul.will_use_q8(l.wv.ty, l.wv.cols, n);
                time_op(timer, stream, times, "qkv", || {
                    if qkv_fused_gemv {
                        m.gemv_fused.launch_qkv(
                            stream, l.wq.ty, l.wq.ptr, l.wk.ptr, l.wv.ptr, self.norm, self.q, self.k, self.v, l.wq.rows, l.wk.rows,
                            l.wv.rows, l.wq.cols,
                        )
                    } else if qkv_shared_f16 {
                        m.matmul.launch_f16(stream, l.wq.ty, l.wq.ptr, self.x_f16, self.q, l.wq.rows, l.wq.cols, n)?;
                        m.matmul.launch_f16(stream, l.wk.ty, l.wk.ptr, self.x_f16, self.k, l.wk.rows, l.wk.cols, n)?;
                        m.matmul.launch_f16(stream, l.wv.ty, l.wv.ptr, self.x_f16, self.v, l.wv.rows, l.wv.cols, n)
                    } else if qkv_shared_q8 {
                        m.matmul.quantize_q8_1(stream, self.norm, self.q8, d, n)?;
                        m.matmul.launch_q8(stream, l.wq.ty, l.wq.ptr, self.q8, self.q, l.wq.rows, l.wq.cols, n)?;
                        m.matmul.launch_q8(stream, l.wk.ty, l.wk.ptr, self.q8, self.k, l.wk.rows, l.wk.cols, n)?;
                        m.matmul.launch_q8(stream, l.wv.ty, l.wv.ptr, self.q8, self.v, l.wv.rows, l.wv.cols, n)
                    } else {
                        m.matmul
                            .launch_with_f16(stream, l.wq.ty, l.wq.ptr, self.norm, self.q, self.q8, self.x_f16, l.wq.rows, l.wq.cols, n)?;
                        m.matmul
                            .launch_with_f16(stream, l.wk.ty, l.wk.ptr, self.norm, self.k, self.q8, self.x_f16, l.wk.rows, l.wk.cols, n)?;
                        m.matmul.launch_with_f16(stream, l.wv.ty, l.wv.ptr, self.norm, self.v, self.q8, self.x_f16, l.wv.rows, l.wv.cols, n)
                    }
                })?;
                if let Some(qn) = l.q_norm {
                    time_op(timer, stream, times, "rmsnorm", || {
                        m.ops.launch_rmsnorm(stream, self.q, qn, self.q, m.head_dim as u32, m.eps, (n * m.n_head) as u32)
                    })?;
                }
                if let Some(kn) = l.k_norm {
                    time_op(timer, stream, times, "rmsnorm", || {
                        m.ops.launch_rmsnorm(stream, self.k, kn, self.k, m.head_dim as u32, m.eps, (n * m.n_head_kv) as u32)
                    })?;
                }
                let view = &m.views[l.view];
                let (kc, vc) = self.kv.layer(li).ok_or("missing KV cache layer")?;
                let kv_f16 = self.kv.is_f16();
                let kv_q8 = self.kv.is_q8_0();
                if kv_q8 {
                    time_op(timer, stream, times, "rope", || {
                        m.ops.launch_rope(
                            stream,
                            self.q,
                            view.inv_freq,
                            m.n_head as u32,
                            m.head_dim as u32,
                            view.n_rot as u32,
                            pos as u32,
                            view.rope_mscale,
                            m.halves,
                            n as u32,
                        )?;
                        m.ops.launch_rope(
                            stream,
                            self.k,
                            view.inv_freq,
                            m.n_head_kv as u32,
                            m.head_dim as u32,
                            view.n_rot as u32,
                            pos as u32,
                            view.rope_mscale,
                            m.halves,
                            n as u32,
                        )
                    })?;
                    if let Some(qg) = m.query_growth {
                        let f = qg.at(pos);
                        if (f - 1.0).abs() > f32::EPSILON {
                            m.ops.launch_scale(stream, self.q, self.q, f, (n * qd) as u32)?;
                        }
                    }
                    time_op(timer, stream, times, "kv_write_q8_0", || {
                        m.attn.launch_kv_write_q8_0(
                            stream,
                            self.k,
                            self.v,
                            kc,
                            vc,
                            kvd as u32,
                            pos as u32,
                            n as u32,
                            self.kv.n_ctx() as u32,
                        )
                    })?;
                } else if m.use_fused_rope {
                    time_op(timer, stream, times, "rope_qkv_kv_write", || {
                        m.attn.launch_rope_qkv_kv_write_with(
                            stream,
                            self.q,
                            self.k,
                            self.v,
                            kc,
                            vc,
                            view.inv_freq,
                            m.n_head as u32,
                            m.n_head_kv as u32,
                            m.head_dim as u32,
                            view.n_rot as u32,
                            pos as u32,
                            view.rope_mscale,
                            m.halves,
                            n as u32,
                            kv_f16,
                        )
                    })?;
                    if let Some(qg) = m.query_growth {
                        let f = qg.at(pos);
                        if (f - 1.0).abs() > f32::EPSILON {
                            m.ops.launch_scale(stream, self.q, self.q, f, (n * qd) as u32)?;
                        }
                    }
                } else {
                    time_op(timer, stream, times, "rope", || {
                        m.ops.launch_rope(
                            stream,
                            self.q,
                            view.inv_freq,
                            m.n_head as u32,
                            m.head_dim as u32,
                            view.n_rot as u32,
                            pos as u32,
                            view.rope_mscale,
                            m.halves,
                            n as u32,
                        )
                    })?;
                    if let Some(qg) = m.query_growth {
                        let f = qg.at(pos);
                        if (f - 1.0).abs() > f32::EPSILON {
                            m.ops.launch_scale(stream, self.q, self.q, f, (n * qd) as u32)?;
                        }
                    }
                    time_op(timer, stream, times, "rope_kv_write", || {
                        m.attn.launch_rope_kv_write_with(
                            stream,
                            self.k,
                            self.v,
                            kc,
                            vc,
                            view.inv_freq,
                            m.n_head_kv as u32,
                            m.head_dim as u32,
                            view.n_rot as u32,
                            pos as u32,
                            view.rope_mscale,
                            m.halves,
                            n as u32,
                            self.kv.n_ctx() as u32,
                            kv_f16,
                        )
                    })?;
                }
                time_op(timer, stream, times, "gqa", || {
                    let params = AttnParams {
                        n_head: m.n_head as u32,
                        n_head_kv: m.n_head_kv as u32,
                        head_dim: m.head_dim as u32,
                        pos0: pos as u32,
                        n: n as u32,
                        n_ctx: self.kv.n_ctx() as u32,
                        attn_scale: m.attn_scale,
                        attn_softcap: m.attn_softcap,
                        window: view.window,
                        gated: false,
                    };
                    if kv_q8 {
                        m.attn.launch_causal_gqa_q8_0(stream, self.q, kc, vc, self.attn_out, params)
                    } else {
                        m.attn.launch_gqa_with(stream, self.q, kc, vc, self.attn_out, params, kv_f16)
                    }
                })?;
                let wo_fused_add = n == 1
                    && m.use_gemv_add
                    && l.attn_post_norm.is_none()
                    && gemv::supports(l.wo.ty)
                    && ptx::kernel(l.wo.ty).is_some_and(|k| l.wo.cols % k.be == 0);
                let gate_up_shared_f16 =
                    m.matmul.will_use_f16_mma(l.gate.ty, l.gate.cols, n) && m.matmul.will_use_f16_mma(l.up.ty, l.up.cols, n);
                if wo_fused_add && m.use_fused_add_norm {
                    time_op(timer, stream, times, "wo_add_norm", || {
                        m.gemv_fused.launch_add_rmsnorm(
                            stream,
                            l.wo.ty,
                            l.wo.ptr,
                            self.attn_out,
                            self.x,
                            l.wo.rows,
                            l.wo.cols,
                            l.ffn_norm,
                            self.norm,
                            self.norm_ctr,
                            self.norm_ss,
                            m.eps,
                        )
                    })?;
                } else if wo_fused_add {
                    time_op(timer, stream, times, "wo_add", || {
                        m.gemv_fused.launch_add(stream, l.wo.ty, l.wo.ptr, self.attn_out, self.x, l.wo.rows, l.wo.cols)
                    })?;
                    time_op(timer, stream, times, "rmsnorm", || {
                        m.ops.launch_rmsnorm(stream, self.x, l.ffn_norm, self.norm, d as u32, m.eps, 1)
                    })?;
                } else {
                    time_op(timer, stream, times, "wo", || {
                        m.matmul.launch_with_f16(
                            stream,
                            l.wo.ty,
                            l.wo.ptr,
                            self.attn_out,
                            self.proj,
                            self.q8,
                            self.x_f16,
                            l.wo.rows,
                            l.wo.cols,
                            n,
                        )
                    })?;
                    if let Some(pn) = l.attn_post_norm {
                        time_op(timer, stream, times, "rmsnorm", || {
                            m.ops.launch_rmsnorm(stream, self.proj, pn, self.proj, d as u32, m.eps, n as u32)
                        })?;
                    }
                    time_op(timer, stream, times, "add_rmsnorm", || {
                        if gate_up_shared_f16 {
                            m.ops.launch_add_rmsnorm_f16(
                                stream, self.x, self.proj, l.ffn_norm, self.norm, self.x_f16, d as u32, m.eps, n as u32,
                            )
                        } else {
                            m.ops.launch_add_rmsnorm(stream, self.x, self.proj, l.ffn_norm, self.norm, d as u32, m.eps, n as u32)
                        }
                    })?;
                }
                let down_f16 = m.matmul.will_use_f16_mma(l.down.ty, l.down.cols, n);
                let gate_up_fused_prefill = n >= 64
                    && gate_up_shared_f16
                    && down_f16
                    && m.use_fused_prefill_glu
                    && l.gate.ty == GgmlType::Q4K
                    && l.up.ty == GgmlType::Q4K
                    && l.gate.rows == l.up.rows
                    && l.gate.cols == l.up.cols
                    && l.gate.cols % 256 == 0;
                let gate_up_fused_gemv = n == 1
                    && m.use_fused_gemv
                    && !down_f16
                    && l.gate.ty == l.up.ty
                    && l.gate.rows == l.up.rows
                    && l.gate.cols == l.up.cols
                    && ((l.gate.ty == GgmlType::Q4K && l.gate.cols % 256 == 0) || (l.gate.ty == GgmlType::Q8_0 && l.gate.cols % 32 == 0));
                let mut down_x_f16 = self.x_f16;
                if gate_up_fused_prefill {
                    // Write f16 GLU output into unused `self.gate` (4B/elem >= 2B/elem) to avoid aliasing `self.x_f16`.
                    time_op(timer, stream, times, "gate_up_glu_f16", || {
                        m.f16_mma_glu.gemm_f16_gate_up_glu_f16(
                            stream,
                            l.gate.ptr,
                            l.up.ptr,
                            self.x_f16,
                            self.gate,
                            l.gate.rows,
                            l.gate.cols,
                            n,
                            m.gelu,
                        )
                    })?;
                    down_x_f16 = self.gate;
                } else if gate_up_fused_gemv {
                    time_op(timer, stream, times, "gate_up_glu", || {
                        m.gemv_fused.launch_gate_up_glu(
                            stream,
                            l.gate.ty,
                            l.gate.ptr,
                            l.up.ptr,
                            self.norm,
                            self.ffn_mid,
                            l.gate.rows,
                            l.gate.cols,
                            m.gelu,
                        )
                    })?;
                } else {
                    let gate_up_shared = m.matmul.will_use_q8(l.gate.ty, l.gate.cols, n) && m.matmul.will_use_q8(l.up.ty, l.up.cols, n);
                    time_op(timer, stream, times, "gate_up", || {
                        if gate_up_shared_f16 {
                            m.matmul.launch_f16(stream, l.gate.ty, l.gate.ptr, self.x_f16, self.gate, l.gate.rows, l.gate.cols, n)?;
                            m.matmul.launch_f16(stream, l.up.ty, l.up.ptr, self.x_f16, self.up, l.up.rows, l.up.cols, n)
                        } else if gate_up_shared {
                            m.matmul.quantize_q8_1(stream, self.norm, self.q8, d, n)?;
                            m.matmul.launch_q8(stream, l.gate.ty, l.gate.ptr, self.q8, self.gate, l.gate.rows, l.gate.cols, n)?;
                            m.matmul.launch_q8(stream, l.up.ty, l.up.ptr, self.q8, self.up, l.up.rows, l.up.cols, n)
                        } else {
                            m.matmul.launch_with_f16(
                                stream,
                                l.gate.ty,
                                l.gate.ptr,
                                self.norm,
                                self.gate,
                                self.q8,
                                self.x_f16,
                                l.gate.rows,
                                l.gate.cols,
                                n,
                            )?;
                            m.matmul.launch_with_f16(
                                stream, l.up.ty, l.up.ptr, self.norm, self.up, self.q8, self.x_f16, l.up.rows, l.up.cols, n,
                            )
                        }
                    })?;
                    let glu_name = if m.gelu { "geglu" } else { "swiglu" };
                    time_op(timer, stream, times, glu_name, || {
                        if down_f16 {
                            m.ops.launch_glu_f16(stream, m.gelu, self.gate, self.up, self.x_f16, (n * m.n_ff) as u32)
                        } else {
                            m.ops.launch_glu(stream, m.gelu, self.gate, self.up, self.ffn_mid, (n * m.n_ff) as u32)
                        }
                    })?;
                }
                let next_norm = m.layers.get(li + 1).map_or(m.out_norm, |nl| nl.attn_norm);
                let down_fused_add = n == 1
                    && m.use_gemv_add
                    && !down_f16
                    && l.ffn_post_norm.is_none()
                    && gemv::supports(l.down.ty)
                    && ptx::kernel(l.down.ty).is_some_and(|k| l.down.cols % k.be == 0);
                if down_fused_add && m.use_fused_add_norm {
                    let label = if li + 1 == m.layers.len() { "out_add_norm" } else { "down_add_norm" };
                    time_op(timer, stream, times, label, || {
                        m.gemv_fused.launch_add_rmsnorm(
                            stream,
                            l.down.ty,
                            l.down.ptr,
                            self.ffn_mid,
                            self.x,
                            l.down.rows,
                            l.down.cols,
                            next_norm,
                            self.norm,
                            self.norm_ctr,
                            self.norm_ss,
                            m.eps,
                        )
                    })?;
                } else if down_fused_add {
                    time_op(timer, stream, times, "down_add", || {
                        m.gemv_fused.launch_add(stream, l.down.ty, l.down.ptr, self.ffn_mid, self.x, l.down.rows, l.down.cols)
                    })?;
                    let label = if li + 1 == m.layers.len() { "out_norm" } else { "rmsnorm" };
                    time_op(timer, stream, times, label, || {
                        m.ops.launch_rmsnorm(stream, self.x, next_norm, self.norm, d as u32, m.eps, 1)
                    })?;
                } else {
                    time_op(timer, stream, times, "down", || {
                        if down_f16 {
                            m.matmul.launch_f16(stream, l.down.ty, l.down.ptr, down_x_f16, self.proj, l.down.rows, l.down.cols, n)
                        } else {
                            m.matmul.launch_with_f16(
                                stream,
                                l.down.ty,
                                l.down.ptr,
                                self.ffn_mid,
                                self.proj,
                                self.q8,
                                self.x_f16,
                                l.down.rows,
                                l.down.cols,
                                n,
                            )
                        }
                    })?;
                    if let Some(pn) = l.ffn_post_norm {
                        time_op(timer, stream, times, "rmsnorm", || {
                            m.ops.launch_rmsnorm(stream, self.proj, pn, self.proj, d as u32, m.eps, n as u32)
                        })?;
                    }
                    let next_qkv_f16 = m.layers.get(li + 1).is_some_and(|nl| {
                        m.matmul.will_use_f16_mma(nl.wq.ty, nl.wq.cols, n)
                            && m.matmul.will_use_f16_mma(nl.wk.ty, nl.wk.cols, n)
                            && m.matmul.will_use_f16_mma(nl.wv.ty, nl.wv.cols, n)
                    });
                    let label = if li + 1 == m.layers.len() { "add_out_norm" } else { "add_rmsnorm" };
                    time_op(timer, stream, times, label, || {
                        if next_qkv_f16 {
                            m.ops.launch_add_rmsnorm_f16(
                                stream, self.x, self.proj, next_norm, self.norm, self.x_f16, d as u32, m.eps, n as u32,
                            )
                        } else {
                            m.ops.launch_add_rmsnorm(stream, self.x, self.proj, next_norm, self.norm, d as u32, m.eps, n as u32)
                        }
                    })?;
                }
            }
            let (out_n, norm_ptr) = if all { (n, self.norm) } else { (1, self.norm + ((n - 1) * d * 4) as u64) };
            time_op(timer, stream, times, "lm_head", || {
                m.matmul.launch_with_f16(
                    stream,
                    m.out.ty,
                    m.out.ptr,
                    norm_ptr,
                    self.logits,
                    self.q8,
                    self.x_f16,
                    m.out.rows,
                    m.out.cols,
                    out_n,
                )
            })?;
            if whole {
                if let Some(t) = self.timer.as_ref() {
                    let ms = t.finish_ms(stream)?;
                    times.add(part::GPU, ms);
                }
            }
            let start = logits.len();
            logits.resize(start + out_n * m.n_vocab, 0.0);
            self.stream.dtoh_async(f32_bytes_mut(&mut logits[start..]), self.logits)?;
            self.stream.sync()?;
            if n == 1 && !all {
                self.decode_warmed = true;
            }
            self.stats.submits += 1;
            let _ = m.pool.capacity();
            Ok(())
        }
    }

    fn commit(&mut self, n: usize) {
        self.cur_pos = n;
    }

    fn has_mtp(&self) -> bool {
        self.model.mtp.is_some() && self.mtp_state.as_ref().is_some_and(|ms| ms.h_ready)
    }

    fn mtp_set_verify_snaps(&mut self, enabled: bool) {
        if let Some(ms) = self.mtp_state.as_mut() {
            ms.verify_snaps = enabled;
        }
    }

    fn mtp_restore_snap(&mut self, acc: usize) -> Result<(), String> {
        let Some(ms) = self.mtp_state.as_ref() else {
            return Err("MTP state missing".into());
        };
        let Some(snap) = ms.delta_snaps.get(acc) else {
            return Err(format!("MTP snapshot index {acc} out of range {}", ms.delta_snaps.len()));
        };
        let new_pos = ms.snap_pos.get(acc).copied().unwrap_or(self.cur_pos);
        let _guard = self.model.lock.lock().map_err(|_| "CUDA lock poisoned".to_string())?;
        // SAFETY: context is made current and live DeltaNet spans are valid for the session lifetime.
        unsafe {
            let _ = (self.model.api.ctx_set_current)(self.model.ctx.raw);
            snap.restore(&self.stream)?;
        }
        self.cur_pos = new_pos;
        Ok(())
    }

    fn mtp_draft(&mut self, pos: usize, tok_embd: &[f32], chain: bool) -> Result<Option<u32>, String> {
        let m = self.model.clone();
        let (Some(dm), Some(mo), Some(hp)) = (m.mtp.as_ref(), m.mtp_ops.as_ref(), m.hyper.as_ref()) else {
            return Ok(None);
        };
        let (ms_h_ready, ms_e_buf, ms_h_src, ms_hnorm_buf, ms_eh_buf, ms_h_draft, ms_kv_ptrs, ms_n_ctx, ms_f16, ms_idx_ptrs) = {
            let Some(ms) = self.mtp_state.as_ref() else {
                return Ok(None);
            };
            (
                ms.h_ready,
                ms.e_buf,
                if chain { ms.h_draft } else { ms.h_nextn },
                ms.hnorm_buf,
                ms.eh_buf,
                ms.h_draft,
                ms.kv.layer(0),
                ms.kv.n_ctx() as u32,
                ms.kv.is_f16(),
                ms.idx_state.as_ref().map(|s| (s.tok_ptr, s.blk_ptr)),
            )
        };
        if !ms_h_ready {
            return Ok(None);
        }
        let d = m.n_embd;
        let hc = m.streams.max(1);
        if tok_embd.len() != d {
            return Err(format!("mtp_draft embd len {} != {d}", tok_embd.len()));
        }
        let hd = dm.head_dim;
        let nh = dm.n_head;
        let nkv = dm.n_head_kv;
        let qd = nh * hd;
        let kvd = nkv * hd;
        let vinfo = &m.views[0];
        let _guard = m.lock.lock().map_err(|_| "CUDA lock poisoned".to_string())?;
        // SAFETY: all pointers live on `m.ctx` for the session lifetime; `m.lock` serializes launches.
        unsafe {
            let _ = (m.api.ctx_set_current)(m.ctx.raw);
            // 1. Copy tok_embd, normalize h (single RMS over hc*d) and e (RMS over d), concat, eh_proj -> self.x.
            self.stream.htod_async(ms_e_buf, f32_bytes(tok_embd))?;
            m.ops.launch_rmsnorm(&self.stream, ms_h_src, dm.hnorm, ms_hnorm_buf, (hc * d) as u32, m.eps, 1)?;
            m.ops.launch_rmsnorm(&self.stream, ms_e_buf, dm.enorm, ms_e_buf, d as u32, m.eps, 1)?;
            mo.launch_concat_eh(&self.stream, ms_e_buf, ms_hnorm_buf, ms_eh_buf, d as u32, hc as u32, 1)?;
            self.mm_ext(dm.eh_proj.ty, dm.eh_proj.ptr, ms_eh_buf, self.x, dm.eh_proj.rows, dm.eh_proj.cols, hc)?;

            // 2. Attention hyper entry -> cur_norm (self.norm_mixed).
            let cur_norm = self.apply_hyper_entry_fused(&dm.attn_entry, 1, Some(self.inj_buf), None)?;

            // 3. Sparse gated-Q full attention (`blk.40`: 16Q / 2KV, d=256, BF16 indexer).
            self.mm_ext(dm.wq.ty, dm.wq.ptr, cur_norm, self.q, dm.wq.rows, dm.wq.cols, 1)?;
            self.mm_ext(dm.wk.ty, dm.wk.ptr, cur_norm, self.k, dm.wk.rows, dm.wk.cols, 1)?;
            self.mm_ext(dm.wv.ty, dm.wv.ptr, cur_norm, self.v, dm.wv.rows, dm.wv.cols, 1)?;
            let (kc, vc) = ms_kv_ptrs.ok_or("missing MTP KV layer 0")?;
            if dm.gated {
                if let (Some(qn), Some(idx_ops)) = (dm.q_norm, m.indexer.as_ref()) {
                    idx_ops.launch_gated_q_norm_rope(
                        &self.stream,
                        self.q,
                        qn,
                        vinfo.inv_freq,
                        nh as u32,
                        hd as u32,
                        vinfo.n_rot as u32,
                        pos as u32,
                        vinfo.rope_mscale,
                        m.eps,
                        m.halves,
                        1,
                    )?;
                }
                if let Some(kn) = dm.k_norm {
                    m.ops.launch_rmsnorm(&self.stream, self.k, kn, self.k, hd as u32, m.eps, nkv as u32)?;
                }
                m.attn.launch_rope_kv_write_with(
                    &self.stream,
                    self.k,
                    self.v,
                    kc,
                    vc,
                    vinfo.inv_freq,
                    nkv as u32,
                    hd as u32,
                    vinfo.n_rot as u32,
                    pos as u32,
                    vinfo.rope_mscale,
                    m.halves,
                    1,
                    ms_n_ctx,
                    ms_f16,
                )?;
            } else {
                if let Some(qn) = dm.q_norm {
                    m.ops.launch_rmsnorm(&self.stream, self.q, qn, self.q, hd as u32, m.eps, nh as u32)?;
                }
                if let Some(kn) = dm.k_norm {
                    m.ops.launch_rmsnorm(&self.stream, self.k, kn, self.k, hd as u32, m.eps, nkv as u32)?;
                }
                m.attn.launch_rope_qkv_kv_write_with(
                    &self.stream,
                    self.q,
                    self.k,
                    self.v,
                    kc,
                    vc,
                    vinfo.inv_freq,
                    nh as u32,
                    nkv as u32,
                    hd as u32,
                    vinfo.n_rot as u32,
                    pos as u32,
                    vinfo.rope_mscale,
                    m.halves,
                    1,
                    ms_f16,
                )?;
            }
            let params = AttnParams {
                n_head: nh as u32,
                n_head_kv: nkv as u32,
                head_dim: hd as u32,
                pos0: pos as u32,
                n: 1,
                n_ctx: ms_n_ctx,
                attn_scale: m.attn_scale,
                attn_softcap: m.attn_softcap,
                window: vinfo.window,
                gated: dm.gated,
            };
            if let (Some(idx), Some(idx_ops), Some((tok_ptr, blk_ptr))) = (&dm.index, m.indexer.as_ref(), ms_idx_ptrs) {
                let idim = idx.dim as u32;
                let iheads = idx.heads as u32;
                let tok_dst = tok_ptr + (pos * idx.dim * 4) as u64;
                self.mm_ext(idx.k.ty, idx.k.ptr, cur_norm, tok_dst, idx.k.rows, idx.k.cols, 1)?;
                let b_start = pos / idx.block.max(1);
                let b_end = (pos + 1) / idx.block.max(1);
                if b_end > b_start && idx.block > 0 {
                    idx_ops.launch_pool_blocks(
                        &self.stream,
                        tok_ptr,
                        blk_ptr,
                        idim,
                        idx.block as u32,
                        b_start as u32,
                        (b_end - b_start) as u32,
                    )?;
                    let blk_dst = blk_ptr + (b_start * idx.dim * 4) as u64;
                    m.ops.launch_rmsnorm(&self.stream, blk_dst, idx.k_norm, blk_dst, idim, m.eps, (b_end - b_start) as u32)?;
                    for b in b_start..b_end {
                        let b_ptr = blk_ptr + (b * idx.dim * 4) as u64;
                        m.ops.launch_rope(
                            &self.stream,
                            b_ptr,
                            idx.turns,
                            1,
                            idim,
                            idim,
                            (b * idx.block) as u32,
                            vinfo.rope_mscale,
                            m.halves,
                            1,
                        )?;
                    }
                }
                let n_blocks = (pos + 1).div_ceil(idx.block.max(1));
                if b_end > idx.keep && idx.block > 0 {
                    self.mm_ext(idx.q.ty, idx.q.ptr, cur_norm, self.up, idx.q.rows, idx.q.cols, 1)?;
                    m.ops.launch_rmsnorm(&self.stream, self.up, idx.q_norm, self.up, idim, m.eps, iheads)?;
                    m.ops.launch_rope(
                        &self.stream,
                        self.up,
                        vinfo.inv_freq,
                        iheads,
                        idim,
                        vinfo.n_rot as u32,
                        pos as u32,
                        vinfo.rope_mscale,
                        m.halves,
                        1,
                    )?;
                    let scale = 1.0 / (idx.dim as f32).sqrt();
                    idx_ops.launch_scores(&self.stream, self.up, blk_ptr, self.sc_buf, iheads, idim, b_end as u32, scale)?;
                    let mut scores = vec![0.0f32; n_blocks];
                    self.stream.dtoh_async(f32_bytes_mut(&mut scores[..b_end]), self.sc_buf)?;
                    self.stream.sync()?;
                    let last_blk = pos / idx.block;
                    let mut mask = indexer::select_top_blocks(&scores[..b_end], idx.keep, last_blk.min(b_end - 1));
                    mask.resize(n_blocks, 0);
                    mask[last_blk] = 1;
                    let mask_u8: Vec<u8> = mask.iter().map(|&mbit| u8::from(mbit != 0)).collect();
                    self.stream.htod_async(self.q8, &mask_u8)?;
                    idx_ops.launch_gqa_sparse_d256(
                        &self.stream,
                        self.q,
                        kc,
                        vc,
                        self.attn_out,
                        self.q8,
                        idx.block as u32,
                        n_blocks as u32,
                        nh as u32,
                        nkv as u32,
                        pos as u32,
                        1,
                        ms_n_ctx,
                        m.attn_scale,
                        dm.gated,
                        ms_f16,
                    )?;
                } else {
                    idx_ops.launch_gqa_sparse_d256(
                        &self.stream,
                        self.q,
                        kc,
                        vc,
                        self.attn_out,
                        0,
                        16,
                        0,
                        nh as u32,
                        nkv as u32,
                        pos as u32,
                        1,
                        ms_n_ctx,
                        m.attn_scale,
                        dm.gated,
                        ms_f16,
                    )?;
                }
            } else {
                m.attn.launch_gqa_with(&self.stream, self.q, kc, vc, self.attn_out, params, ms_f16)?;
            }
            self.mm_ext(dm.wo.ty, dm.wo.ptr, self.attn_out, self.proj, dm.wo.rows, dm.wo.cols, 1)?;
            let _ = (qd, kvd);

            // 4. Fused attn share + FFN hyper entry -> ffn_norm.
            let ffn_norm = self.apply_hyper_entry_fused(&dm.ffn_entry, 1, Some(self.inj_buf), Some(self.inj_buf))?;

            // 5. Shared + 100%-resident `Q4_K` MoE experts (`launch_moe_gemv`, zero CPU fallback!).
            let has_shared = if let Some(sh) = &dm.shared {
                self.mm_ext(sh.gate.ty, sh.gate.ptr, ffn_norm, self.gate, sh.gate.rows, sh.gate.cols, 1)?;
                self.mm_ext(sh.up.ty, sh.up.ptr, ffn_norm, self.up, sh.up.rows, sh.up.cols, 1)?;
                m.ops.launch_glu(&self.stream, m.gelu, self.gate, self.up, self.ffn_mid, sh.gate.rows as u32)?;
                self.mm_ext(sh.down.ty, sh.down.ptr, self.ffn_mid, self.proj, sh.down.rows, sh.down.cols, 1)?;
                if let Some(gs) = sh.gate_s {
                    let mut x_host = vec![0.0f32; d];
                    let mut gs_host = vec![0.0f32; d];
                    self.stream.dtoh_async(f32_bytes_mut(&mut x_host), ffn_norm)?;
                    self.stream.dtoh_async(f32_bytes_mut(&mut gs_host), gs)?;
                    self.stream.sync()?;
                    let factor = qwen4::sigmoid_dot_gate(&x_host, &gs_host);
                    m.ops.launch_scale(&self.stream, self.proj, self.proj, factor, d as u32)?;
                }
                true
            } else {
                false
            };
            let moe = &dm.moe;
            let ne = moe.n_expert;
            m.matmul.launch(
                &self.stream,
                moe.router.ty,
                moe.router.ptr,
                ffn_norm,
                self.gate,
                self.q8,
                moe.router.rows,
                moe.router.cols,
                1,
            )?;
            let mut router_host = vec![0.0f32; ne];
            self.stream.dtoh_async(f32_bytes_mut(&mut router_host), self.gate)?;
            self.sync_poll()?;
            let picked = qwen4::select_top_k_experts(
                &router_host,
                ne,
                moe.n_expert_used,
                moe.sigmoid,
                moe.bias_host.as_deref(),
                moe.norm_w,
                moe.scale,
                moe.n_group,
                moe.group_used,
            );
            let n_active = picked.len();
            let out_g = self.gate;
            let out_u = self.up;
            let out_d = self.attn_out;
            for (a, &(e, _)) in picked.iter().enumerate() {
                let slot_base = dm.experts_base + (e as usize * dm.expert_stride) as u64;
                self.mm_ext(
                    moe.layout.gate_ty,
                    slot_base + moe.layout.gate_off as u64,
                    ffn_norm,
                    out_g + (a * moe.layout.expert_rows * 4) as u64,
                    moe.layout.expert_rows,
                    moe.layout.embd,
                    1,
                )?;
                self.mm_ext(
                    moe.layout.up_ty,
                    slot_base + moe.layout.up_off as u64,
                    ffn_norm,
                    out_u + (a * moe.layout.expert_rows * 4) as u64,
                    moe.layout.expert_rows,
                    moe.layout.embd,
                    1,
                )?;
            }
            m.ops.launch_glu(&self.stream, m.gelu, out_g, out_u, out_g, (n_active * moe.layout.expert_rows) as u32)?;
            for (a, &(e, _)) in picked.iter().enumerate() {
                let slot_base = dm.experts_base + (e as usize * dm.expert_stride) as u64;
                self.mm_ext(
                    moe.layout.down_ty,
                    slot_base + moe.layout.down_off as u64,
                    out_g + (a * moe.layout.expert_rows * 4) as u64,
                    out_d + (a * d * 4) as u64,
                    moe.layout.embd,
                    moe.layout.expert_rows,
                    1,
                )?;
            }
            let mut gpu_vec = vec![0.0f32; n_active * d];
            self.stream.dtoh_async(f32_bytes_mut(&mut gpu_vec), out_d)?;
            self.stream.sync()?;
            let mut sum = vec![0.0f32; d];
            for (a, &(_, w)) in picked.iter().enumerate() {
                for (acc, &v) in sum.iter_mut().zip(&gpu_vec[a * d..(a + 1) * d]) {
                    *acc += w * v;
                }
            }
            if has_shared {
                self.stream.htod_async(out_d, f32_bytes(&sum))?;
                m.ops.launch_add(&self.stream, self.proj, out_d, self.proj, d as u32)?;
            } else {
                self.stream.htod_async(self.proj, f32_bytes(&sum))?;
            }
            hp.launch_share(&self.stream, self.x, self.proj, self.inj_buf, self.x, 1, d as u32, hc as u32)?;

            // 6. Save `res_hc` for chained draft steps, run `hc_head` -> `output.weight` -> argmax!
            self.stream.dtod_async(ms_h_draft, self.x, hc * d * 4)?;
            let head_norm = self.apply_hyper_entry_fused(&dm.hc_head, 1, None, None)?;
            self.mm_ext(m.out.ty, m.out.ptr, head_norm, self.logits, m.out.rows, m.out.cols, 1)?;
            let mut logits = vec![0.0f32; m.n_vocab];
            self.stream.dtoh_async(f32_bytes_mut(&mut logits), self.logits)?;
            self.stream.sync()?;
            let mut best_id = 0u32;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_id = i as u32;
                }
            }
            Ok(Some(best_id))
        }
    }

    fn stats(&self) -> GraphStats {
        self.stats
    }

    fn set_timing(&mut self, timing: Timing) {
        self.times = Times::new(timing);
    }

    fn take_times(&mut self) -> Vec<StepTime> {
        drain_times(&mut self.times)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cache_that_the_kernels_can_not_have_is_f16() {
        assert_eq!(kv_format(256, true, false), (true, false));
        assert_eq!(kv_format(256, false, false), (false, false));
        for head_dim in [48, 288] {
            assert_eq!(kv_format(head_dim, true, false), (false, true), "{head_dim}");
            assert_eq!(kv_format(head_dim, false, false), (false, false), "{head_dim}");
        }
    }

    #[test]
    fn supported_weights_match_mvp_list() {
        for ty in [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::Bf16,
            GgmlType::Q4_0,
            GgmlType::Q4_1,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q8_0,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::Iq4Xs,
            GgmlType::Iq2Xxs,
            GgmlType::Iq2Xs,
            GgmlType::Iq2S,
            GgmlType::Iq3Xxs,
            GgmlType::Iq3S,
            GgmlType::Iq1M,
        ] {
            assert!(is_supported_weight(ty), "{ty:?}");
        }
        assert!(!is_supported_weight(GgmlType::Iq4Nl));
        assert!(!is_supported_weight(GgmlType::Mxfp4));
    }

    #[test]
    fn max_batch_respects_budget_and_override() {
        assert_eq!(parse_max_batch(None), 1024);
        assert_eq!(parse_max_batch(Some("64")), 64);
        assert_eq!(parse_max_batch(Some("2048")), 1024);
        assert_eq!(parse_max_batch(Some("0")), 1024);
        assert_eq!(parse_max_batch(Some("invalid")), 1024);

        let (b_big, scratch_big, _) = choose_max_batch(2 << 30, 64 << 20, 2048, 2048, 512, 8192, 128256, None).unwrap();
        assert_eq!(b_big, 1024);
        assert_eq!(scratch_big[10], MAX_ALL_BATCH * 128256 * 4);

        let (_, need_128) = session_scratch(128, 2048, 2048, 512, 8192, 128256).unwrap();
        let (b_tight, _, _) = choose_max_batch(need_128, 0, 2048, 2048, 512, 8192, 128256, None).unwrap();
        assert_eq!(b_tight, 128);

        let (b_ov, _, _) = choose_max_batch(2 << 30, 64 << 20, 2048, 2048, 512, 8192, 128256, Some("64")).unwrap();
        assert_eq!(b_ov, 64);

        assert!(choose_max_batch(1 << 20, 0, 2048, 2048, 512, 8192, 128256, None).is_err());
    }
}
