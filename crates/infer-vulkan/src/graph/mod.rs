//! Runs a whole token on the GPU. Every layer becomes a list of steps over GPU buffers, the list
//! is recorded once per batch size and cache length, and each token is one submit. The key/value
//! cache stays on the card. The kernels are llama.cpp's Vulkan shaders (see `shaders/`).

macro_rules! spv {
    ($name:literal) => {
        ($name, include_bytes!(concat!("../../shaders/spv/", $name, ".spv")).as_slice())
    };
}

mod attention;
mod check;
mod emulate;
mod few;
mod hyper;
mod late;
mod linear;
mod measure;
mod ngrams;
mod spirv;
mod vk;
mod widen;

use attention::{attention_bytes, Attention, Heads, View};
use check::Wrong;
use few::Few;
use infer_core::graph::{
    part, Decoder, DecoderFfn, DecoderLayer, DecoderMixer, DecoderView, Experts, GraphDevice, GraphModel, GraphSession, GraphStats,
    Handles, LinearShape, LoadError, QueryGrowth, StepTime, Times, Timing, Weight,
};
use infer_core::loading;
use infer_core::quant::GgmlType;
use infer_core::threads::{both, on_threads};
use late::Late;
use linear::Linear;
use std::cell::RefCell;
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
pub use vk::Without;
use vk::{Buffer, Gpu, Input, Kernel, Pipeline, Place, Recording, Slice, Step, Traits, Uploader, Use};
use widen::{stored, stored_bytes};

/// Tokens per submit, the micro-batch size llama.cpp uses by default.
const BATCH: usize = 512;
/// The same when every token needs its logits, which take `n_vocab` floats each.
const BATCH_ALL: usize = 32;
/// Attention looks at the cache in steps of this many rows, so a recording serves that many tokens.
const KV_STEP: usize = 256;

/// Most weight bytes in one buffer.
const WEIGHT_BUFFER: u64 = 1 << 30;
/// Bytes of a weight that a thread copies at a time. Without direct access to the card's memory each is one submit.
const PIECE: usize = 16 << 20;
/// Threads that copy weights. More of them compete for the memory.
const COPIERS: usize = 4;
/// Recordings of single tokens kept per session. One serves `KV_STEP` positions.
const RECORDINGS: usize = 32;

/// Opens the whole-token backend. `sel` is empty or "auto", or the index or a part of the name of a Vulkan device.
/// `DRAGGY_VULKAN_WITHOUT` lists card features to leave out, to compare the kernels on one card.
pub fn open(sel: &str) -> Result<Arc<dyn GraphDevice>, String> {
    let off = std::env::var("DRAGGY_VULKAN_WITHOUT").unwrap_or_default();
    let mut without = Without::default();
    for f in off.split(',').map(str::trim).filter(|f| !f.is_empty()) {
        match f {
            "subgroup-64" => without.subgroup_64 = true,
            "float-matrix" => without.float_matrix = true,
            "wide-attention" => without.wide_attention = true,
            "int-matrix" => without.int_matrix = true,
            "nv-matrix" => without.nv_matrix = true,
            "decode-vector" => without.decode_vector = true,
            "half-sums" => without.half_sums = true,
            "half-modes" => without.half_modes = true,
            "nv-hardware" => without.nv_hardware = true,
            "background" => without.background = true,
            "driver-cache" => without.driver_cache = true,
            "own-handles" => without.own_handles = true,
            "direct-reads" => without.direct_reads = true,
            "mapping" => without.mapping = true,
            "int-vectors" => without.int_vectors = true,
            "float-vectors" => without.float_vectors = true,
            "wide-vectors" => without.wide_vectors = true,
            "large-groups" => without.large_groups = true,
            "few-tokens" => without.few_tokens = true,
            "host-inputs" => without.host_inputs = true,
            "host-logits" => without.host_logits = true,
            "tile-limit" => without.tile_limit = true,
            "polling" => without.polling = true,
            _ => return Err(format!("DRAGGY_VULKAN_WITHOUT has no feature '{f}'")),
        }
    }
    open_without(sel, without)
}

/// `open` as if the card lacked some features.
pub fn open_without(sel: &str, without: Without) -> Result<Arc<dyn GraphDevice>, String> {
    let start = Instant::now();
    let gpu = Gpu::open(sel, without)?;
    log::debug!("load: {} ms to open the card", start.elapsed().as_millis());
    Ok(Arc::new(Device(gpu)))
}

struct Device(Arc<Gpu>);

impl GraphDevice for Device {
    fn load(&self, dec: &Decoder) -> Result<Arc<dyn GraphModel>, LoadError> {
        match Net::load(&self.0, dec) {
            Ok(loaded) => Ok(Arc::new(loaded)),
            Err(e) if self.0.lost() => Err(LoadError::Lost(e)),
            Err(e) => Err(LoadError::Unsupported(e)),
        }
    }
}

/// The form in which a kernel reads activations.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reads {
    Floats,
    /// 16-bit floats.
    Halves,
    /// 8-bit numbers with a scale for every 32.
    Bytes,
}

/// A matrix kernel whose workgroups each compute `rows` rows for `tokens` tokens.
struct Tile {
    rows: usize,
    tokens: usize,
    reads: Reads,
    /// Floats a workgroup needs when the kernel is emulated.
    scratch: usize,
    mul: Arc<Pipeline>,
    mul_add: Arc<Pipeline>,
    mul_kv: Arc<Pipeline>,
}

/// The kernels for many tokens.
struct Tiles {
    /// What they were made for.
    traits: Traits,
    /// From the fewest tokens to the most. A batch uses the first that holds it, or the last.
    by_type: HashMap<GgmlType, Vec<Tile>>,
}

impl Tiles {
    /// Compiles the tiles for weights of these types.
    fn new(gpu: &Arc<Gpu>, t: &Traits, types: &[GgmlType], q8_nv: bool, threads: usize, stop: &AtomicBool) -> Result<Tiles, String> {
        let list = List::new(gpu, t);
        let tiles = Tiles::listed(&list, types, q8_nv)?;
        // The largest tiles first, as they take longest to compile.
        list.kernels.borrow_mut().sort_by_key(|(k, _)| std::cmp::Reverse(k.consts[1] * k.consts[2]));
        list.compile(threads, stop)?;
        Ok(tiles)
    }

    fn listed(list: &List, types: &[GgmlType], q8_nv: bool) -> Result<Tiles, String> {
        let make: &Make = &|spv, bindings, push, subgroup, consts| list.add(spv, bindings, push, subgroup, consts);
        let by_type = types.iter().map(|ty| Ok((*ty, Kernels::tiles(list.t, *ty, q8_nv, make)?))).collect::<Result<_, String>>()?;
        Ok(Tiles { traits: list.t.clone(), by_type })
    }

    /// The tile for products of `m` tokens with `rows` rows. The first tiles take up to as many tokens as they have.
    /// Of the `mat_nv` kernels there are five, and llama.cpp's rule picks from the last three so that the tiles keep
    /// all cores busy.
    fn pick(&self, ty: GgmlType, rows: usize, m: usize) -> &Tile {
        let tiles = &self.by_type[&ty];
        let last = &tiles[tiles.len() - 1];
        if last.reads != Reads::Halves || m <= tiles[1].tokens {
            return tiles.iter().find(|t| t.tokens >= m).unwrap_or(last);
        }
        let (small, medium, cores) = (&tiles[2], &tiles[3], self.traits.cores as usize);
        let count = |t: &Tile| rows.div_ceil(t.rows) * m.div_ceil(t.tokens);
        let (few, many) = (count(last), count(medium));
        if m > medium.tokens && (many > cores || few <= cores / 3 && many > cores / 2) {
            last
        } else if rows > small.rows && m > small.tokens {
            medium
        } else {
            small
        }
    }
}

/// Kernels that are not compiled yet.
struct List<'a> {
    gpu: &'a Arc<Gpu>,
    t: &'a Traits,
    kernels: RefCell<Vec<(Kernel, Arc<Pipeline>)>>,
}

impl<'a> List<'a> {
    fn new(gpu: &'a Arc<Gpu>, t: &'a Traits) -> List<'a> {
        List { gpu, t, kernels: RefCell::default() }
    }

    fn add(
        &self,
        (name, spv): (&'static str, &[u8]),
        mut bindings: usize,
        push: usize,
        subgroup: u32,
        consts: &[u32],
    ) -> Result<Arc<Pipeline>, String> {
        let t = self.t;
        let mut code = spirv::words(spv);
        if name.starts_with("mat_nv") {
            if !t.decode_vector {
                code = spirv::without_decode_vector(&code);
            }
            if t.emulate {
                code = emulate::emulate(&code, bindings as u32, t.wrong_order);
                bindings += 1;
            }
        }
        code = spirv::with_half_modes(&code, t.half_modes);
        if let Some(mark) = t.mark {
            code = spirv::marked(&code, mark);
        }
        let kernel = Kernel { name, code, bindings, push, consts: consts.to_vec(), subgroup };
        let pipe = self.gpu.pipeline(&kernel)?;
        self.kernels.borrow_mut().push((kernel, pipe.clone()));
        Ok(pipe)
    }

    fn compile(self, threads: usize, stop: &AtomicBool) -> Result<(), String> {
        self.gpu.compile(&self.kernels.into_inner(), threads, stop)
    }
}

/// A kernel for one token.
struct Vector {
    mul: Arc<Pipeline>,
    mul_kv: Arc<Pipeline>,
    /// Rows one workgroup computes.
    rows: usize,
    reads: Reads,
}

/// Which `Vector` a matrix uses: its type, float activations, and a workgroup of four subgroups.
type VectorKind = (GgmlType, bool, bool);

fn vector_kind(t: &Traits, ty: GgmlType, rows: usize, cols: usize) -> VectorKind {
    // The limits are llama.cpp's for NVIDIA cards. On a Radeon 780M, where it uses one subgroup, four made
    // generation 4% faster.
    let few = if ty == GgmlType::Q6K { rows < 4096 } else { rows <= 8192 };
    let wide = t.wide_vectors && few && cols >= 1024;
    // The kernels need workgroups of 16 or more, which one small subgroup is not.
    let floats = match ty {
        GgmlType::Q4K => t.float_vectors && cols <= 4096,
        GgmlType::Q5K | GgmlType::Q8_0 => false,
        _ => true,
    };
    (ty, floats, wide || t.subgroup < 32)
}

/// Whether there are `mat_nv` kernels for weights of this type.
fn has_nv_tiles(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0)
}

/// Whether `ty` uses `mat_nv` for the current model (`Q8_0` stays on non-NV tiles for hyper-connections and linear attention).
fn uses_nv_tiles(ty: GgmlType, q8_nv: bool) -> bool {
    has_nv_tiles(ty) && (ty != GgmlType::Q8_0 || q8_nv)
}

/// The kernels of a kind for `n` tokens: a product, and one that goes to the cache.
fn vector_kernels(list: &List, kind: VectorKind, n: u32) -> Result<(Arc<Pipeline>, Arc<Pipeline>), String> {
    let (mul, mul_kv) = match kind {
        (GgmlType::Q4K, false, false) => (spv!("mat_vec_q4_k"), spv!("mat_vec_q4_k_kv")),
        (GgmlType::Q4K, false, true) => (spv!("mat_vec_q4_k_wide"), spv!("mat_vec_q4_k_wide_kv")),
        (GgmlType::Q4K, true, false) => (spv!("mat_vec_q4_k_float"), spv!("mat_vec_q4_k_float_kv")),
        (GgmlType::Q4K, true, true) => (spv!("mat_vec_q4_k_float_wide"), spv!("mat_vec_q4_k_float_wide_kv")),
        (GgmlType::Q6K, _, false) => (spv!("mat_vec_q6_k"), spv!("mat_vec_q6_k_kv")),
        (GgmlType::Q6K, _, true) => (spv!("mat_vec_q6_k_wide"), spv!("mat_vec_q6_k_wide_kv")),
        (GgmlType::Q5K, _, false) => (spv!("mat_vec_q5_k"), spv!("mat_vec_q5_k_kv")),
        (GgmlType::Q5K, _, true) => (spv!("mat_vec_q5_k_wide"), spv!("mat_vec_q5_k_wide_kv")),
        (GgmlType::Q8_0, _, false) => (spv!("mat_vec_q8_0"), spv!("mat_vec_q8_0_kv")),
        (GgmlType::Q8_0, _, true) => (spv!("mat_vec_q8_0_wide"), spv!("mat_vec_q8_0_wide_kv")),
        (GgmlType::Bf16, _, false) => (spv!("mat_vec_bf16"), spv!("mat_vec_bf16_kv")),
        (GgmlType::Bf16, _, true) => (spv!("mat_vec_bf16_wide"), spv!("mat_vec_bf16_wide_kv")),
        (GgmlType::F32, _, false) => (spv!("mat_vec_f32"), spv!("mat_vec_f32_kv")),
        (GgmlType::F32, _, true) => (spv!("mat_vec_f32_wide"), spv!("mat_vec_f32_wide_kv")),
        (o, ..) => return Err(format!("the whole-token graph has no kernels for {} weights", o.name())),
    };
    let sub = list.t.subgroup;
    let c = [if kind.2 { sub * 4 } else { sub }, vector_rows(kind) as u32, n];
    Ok((list.add(mul, 5, 13, sub, &c)?, list.add(mul_kv, 5, 13, sub, &c)?))
}

/// Rows one workgroup of those kernels computes.
fn vector_rows(kind: VectorKind) -> usize {
    match kind {
        (GgmlType::Q4K, true, _) | (GgmlType::Q6K | GgmlType::Bf16, ..) => 2,
        _ => 1,
    }
}

/// Makes a pipeline from a kernel, its bindings, push constants in words, subgroup size and constants.
type Make<'a> = dyn Fn((&'static str, &'static [u8]), usize, usize, u32, &[u32]) -> Result<Arc<Pipeline>, String> + 'a;

/// What some models have and a Llama model hasn't.
#[derive(Clone, Copy)]
struct Extras {
    /// The rotated pairs are split halves.
    halves: bool,
    /// Some queries or keys are normed.
    head_norms: bool,
    /// Some heads have gates.
    gated: bool,
    /// Sizes of linear attention, when a layer has it.
    linear: Option<LinearShape>,
    /// Vectors that a token has between the layers.
    streams: usize,
    /// Some layers norm what they add to the text.
    post_norms: bool,
    gelu: bool,
    /// There is a soft cap on the scores inside the attention.
    capped: bool,
    /// A layer reads rows of an n-gram table.
    ngrams: bool,
}

struct Kernels {
    norm: Arc<Pipeline>,
    /// The same, with something added to the result.
    norm_add: Option<Arc<Pipeline>>,
    quantize: Arc<Pipeline>,
    /// Rounds floats to 16 bits.
    halve: Arc<Pipeline>,
    rope: Arc<Pipeline>,
    rope_kv: Arc<Pipeline>,
    /// One for each of `Net::views`.
    attention: Vec<attention::Kernels>,
    attention_reduce: Arc<Pipeline>,
    /// The norm of a head.
    head_norm: Option<Arc<Pipeline>>,
    attention_gate: Option<Arc<Pipeline>>,
    linear: Option<linear::Kernels>,
    hyper: Option<hyper::Kernels>,
    /// Multiplies by the SiLU or the GELU of the gate.
    glu: Arc<Pipeline>,
    ngrams: Option<ngrams::Kernels>,
    add: Arc<Pipeline>,
    tiles: Tiles,
    vectors: HashMap<VectorKind, Vector>,
}

impl Kernels {
    /// Kernels for matrices of these types, rows and columns, and heads of `head_dim` of which `share` use the
    /// same keys.
    fn new(
        gpu: &Arc<Gpu>,
        t: &Traits,
        head_dim: u32,
        share: u32,
        extras: Extras,
        views: &[DecoderView],
        mats: &[(GgmlType, usize, usize)],
    ) -> Result<Kernels, String> {
        let list = List::new(gpu, t);
        let make: &Make = &|spv, bindings, push, subgroup, consts| list.add(spv, bindings, push, subgroup, consts);
        let sub = t.subgroup;
        let mut vectors = HashMap::new();
        for &(ty, rows, cols) in mats {
            let kind = vector_kind(t, ty, rows, cols);
            if let Entry::Vacant(e) = vectors.entry(kind) {
                let (mul, mul_kv) = vector_kernels(&list, kind, 1)?;
                let rows = vector_rows(kind) * if t.half_wide && kind.2 { 2 } else { 1 };
                e.insert(Vector { mul, mul_kv, rows, reads: if kind.1 { Reads::Floats } else { Reads::Bytes } });
            }
        }
        let made = Kernels {
            norm: make(spv!("rms_norm"), 3, 29, sub, &[0, 1, 0, 512, 1])?,
            norm_add: match extras.post_norms {
                true => Some(make(spv!("rms_norm_add"), 5, 29, sub, &[0, 1, 0, 512, 1])?),
                false => None,
            },
            quantize: make(spv!("quantize"), 2, 2, sub, &[sub])?,
            halve: make(spv!("halve"), 2, 30, 0, &[])?,
            rope: make(if extras.halves { spv!("rope_halves") } else { spv!("rope") }, 5, 32, 0, &[])?,
            rope_kv: make(if extras.halves { spv!("rope_halves_kv") } else { spv!("rope_kv") }, 5, 32, 0, &[])?,
            attention: views
                .iter()
                .map(|v| attention::Kernels::new(t, head_dim, share, extras.capped, v, make))
                .collect::<Result<_, _>>()?,
            attention_reduce: make(spv!("attention_reduce"), 3, 6, 0, &[64, 8])?,
            head_norm: match extras.head_norms {
                true => Some(make(spv!("rms_norm"), 3, 29, sub, &[0, 1, 0, head_dim.next_multiple_of(sub), 1])?),
                false => None,
            },
            attention_gate: if extras.gated { Some(make(spv!("attention_gate"), 2, 1, 0, &[head_dim])?) } else { None },
            linear: extras.linear.map(|s| linear::Kernels::new(s, sub, make)).transpose()?,
            hyper: if extras.streams > 1 { Some(hyper::Kernels::new(extras.streams, make)?) } else { None },
            glu: make(if extras.gelu { spv!("geglu") } else { spv!("swiglu") }, 3, 27, 0, &[])?,
            ngrams: if extras.ngrams { Some(ngrams::Kernels::new(make)?) } else { None },
            add: make(spv!("add"), 3, 29, 0, &[1])?,
            tiles: Tiles::listed(&list, &types(mats), extras.streams <= 1 && extras.linear.is_none())?,
            vectors,
        };
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        list.compile(threads, &AtomicBool::new(false))?;
        Ok(made)
    }

    /// The tiles of `mat_nv` kernels, with llama.cpp's sizes.
    fn nv_tiles(t: &Traits, ty: GgmlType, make: &Make) -> Result<Vec<Tile>, String> {
        let [mul, mul_add, mul_kv] = match (ty, t.half_sums) {
            (GgmlType::Q4K, true) => [spv!("mat_nv_q4_k_half"), spv!("mat_nv_q4_k_half_add"), spv!("mat_nv_q4_k_half_kv")],
            (GgmlType::Q5K, true) => [spv!("mat_nv_q5_k_half"), spv!("mat_nv_q5_k_half_add"), spv!("mat_nv_q5_k_half_kv")],
            (GgmlType::Q6K, true) => [spv!("mat_nv_q6_k_half"), spv!("mat_nv_q6_k_half_add"), spv!("mat_nv_q6_k_half_kv")],
            (GgmlType::Q8_0, true) => [spv!("mat_nv_q8_0_half"), spv!("mat_nv_q8_0_half_add"), spv!("mat_nv_q8_0_half_kv")],
            (GgmlType::Q4K, false) => [spv!("mat_nv_q4_k"), spv!("mat_nv_q4_k_add"), spv!("mat_nv_q4_k_kv")],
            (GgmlType::Q5K, false) => [spv!("mat_nv_q5_k"), spv!("mat_nv_q5_k_add"), spv!("mat_nv_q5_k_kv")],
            (GgmlType::Q6K, false) => [spv!("mat_nv_q6_k"), spv!("mat_nv_q6_k_add"), spv!("mat_nv_q6_k_kv")],
            (GgmlType::Q8_0, false) => [spv!("mat_nv_q8_0"), spv!("mat_nv_q8_0_add"), spv!("mat_nv_q8_0_kv")],
            (o, _) => return Err(format!("the whole-token graph has no mat_nv kernels for {} weights", o.name())),
        };
        // Invocations, rows, tokens, depth, and whether a last column of few tokens uses smaller matrices. After those,
        // the activations are aligned to 16 bytes, and the subgroup size.
        [[128, 32, 16, 64, 0], [128, 32, 32, 128, 0], [256, 32, 64, 128, 0], [256, 128, 128, 64, 1], [256, 128, 256, 64, 1]]
            .iter()
            .map(|c| {
                let consts = [c.as_slice(), &[1, 32]].concat();
                Ok(Tile {
                    rows: c[1] as usize,
                    tokens: c[2] as usize,
                    reads: Reads::Halves,
                    scratch: emulate::scratch_len(c[1] as usize, c[2] as usize, c[3] as usize),
                    mul: make(mul, 3, 30, 0, &consts)?,
                    mul_add: make(mul_add, 4, 30, 0, &consts)?,
                    mul_kv: make(mul_kv, 4, 30, 0, &consts)?,
                })
            })
            .collect()
    }

    fn tiles(t: &Traits, ty: GgmlType, q8_nv: bool, make: &Make) -> Result<Vec<Tile>, String> {
        if t.nv_matrix && uses_nv_tiles(ty, q8_nv) {
            return Kernels::nv_tiles(t, ty, make);
        }
        let floats = matches!(ty, GgmlType::F32 | GgmlType::Bf16);
        let q6 = ty == GgmlType::Q6K;
        let spv = match (ty, t.int_matrix) {
            (GgmlType::Q4K, true) => [spv!("mat_mul_q4_k"), spv!("mat_mul_q4_k_add"), spv!("mat_mul_q4_k_kv")],
            (GgmlType::Q5K, true) => [spv!("mat_mul_q5_k"), spv!("mat_mul_q5_k_add"), spv!("mat_mul_q5_k_kv")],
            (GgmlType::Q6K, true) => [spv!("mat_mul_q6_k"), spv!("mat_mul_q6_k_add"), spv!("mat_mul_q6_k_kv")],
            (GgmlType::Q8_0, true) => [spv!("mat_mul_q8_0"), spv!("mat_mul_q8_0_add"), spv!("mat_mul_q8_0_kv")],
            (GgmlType::Q4K, false) => [spv!("mat_dot_q4_k"), spv!("mat_dot_q4_k_add"), spv!("mat_dot_q4_k_kv")],
            (GgmlType::Q5K, false) => [spv!("mat_dot_q5_k"), spv!("mat_dot_q5_k_add"), spv!("mat_dot_q5_k_kv")],
            (GgmlType::Q6K, false) => [spv!("mat_dot_q6_k"), spv!("mat_dot_q6_k_add"), spv!("mat_dot_q6_k_kv")],
            (GgmlType::Q8_0, false) => [spv!("mat_dot_q8_0"), spv!("mat_dot_q8_0_add"), spv!("mat_dot_q8_0_kv")],
            (GgmlType::Bf16, _) => [spv!("mat_float_bf16"), spv!("mat_float_bf16_add"), spv!("mat_float_bf16_kv")],
            (GgmlType::F32, _) => [spv!("mat_float_f32"), spv!("mat_float_f32_add"), spv!("mat_float_f32_kv")],
            (o, _) => return Err(format!("the whole-token graph has no kernels for {} weights", o.name())),
        };
        // Workgroup size, rows, tokens, depth, rows and tokens per subgroup of 32, passes, then the split of those
        // into registers or matrices.
        let consts: Vec<Vec<u32>> = if floats {
            vec![vec![32, 32, 32, 16, 32, 32, 2, 2, 2, 1, 32, 0], vec![128, 64, 64, 16, 32, 32, 2, 4, 2, 1, 32, 0]]
        } else if t.int_matrix {
            let order = if t.wrong_order { 5 } else { 0 };
            let rows = if q6 { 64 } else { 128 };
            [(16, 16, 16), (64, 32, 16), (64, 64, 32), (rows, 128, 32), (rows, 256, 32)]
                .iter()
                .filter(|size| t.long_tiles || size.1 <= 128)
                .map(|&(rows, tokens, part)| {
                    let size = rows / part * (tokens / part) * 32;
                    vec![size, rows, tokens, 32, part, part, 2, 16, 16, 16, 32, order, t.offset_sums as u32]
                })
                .collect()
        } else {
            vec![
                vec![32, 32, 32, 32, 32, 32, 1, 2, 1, 1, 32, 0, 0],
                vec![128, 64, 64, 32, 32, 32, 1, 2, 2, 1, 32, 0, 0],
                vec![128, 128, 128, 32, 64, 64, 1, 4, 4, 1, 32, 0, 0],
            ]
        };
        // Bytes of shared memory per row and per token: values, scales, and what removes offsets.
        let (per_row, per_token) = match (ty, t.int_matrix) {
            (GgmlType::F32, _) => (136, 136),
            (GgmlType::Bf16, _) => (72, 72),
            (_, true) => (176, 176),
            (GgmlType::Q4K, false) => (80, 144),
            _ => (144, 144),
        };
        let (reads, push) = if floats { (Reads::Floats, 30) } else { (Reads::Bytes, 18) };
        // The integer matrices for 256 tokens keep half as many columns in shared memory at once, so that these fit.
        let short = match ty {
            _ if !t.int_matrix => None,
            GgmlType::Q4K => Some([spv!("mat_mul_q4_k_short"), spv!("mat_mul_q4_k_short_add"), spv!("mat_mul_q4_k_short_kv")]),
            GgmlType::Q5K => Some([spv!("mat_mul_q5_k_short"), spv!("mat_mul_q5_k_short_add"), spv!("mat_mul_q5_k_short_kv")]),
            GgmlType::Q8_0 => Some([spv!("mat_mul_q8_0_short"), spv!("mat_mul_q8_0_short_add"), spv!("mat_mul_q8_0_short_kv")]),
            _ => None,
        };
        let short = |c: &Vec<u32>| short.filter(|_| c[2] == 256);
        let fits = |c: &&Vec<u32>| {
            let (per_row, per_token) = if short(c).is_some() { (96, 96) } else { (per_row, per_token) };
            c[0] <= t.invocations && c[1] * per_row + c[2] * per_token + 64 <= t.shared_bytes
        };
        let sub = t.subgroup.min(32);
        let tile = |c: &Vec<u32>| {
            let [mul, mul_add, mul_kv] = short(c).unwrap_or(spv);
            Ok(Tile {
                rows: c[1] as usize,
                tokens: c[2] as usize,
                reads,
                scratch: 0,
                mul: make(mul, 3, push, sub, c)?,
                mul_add: make(mul_add, 4, push, sub, c)?,
                mul_kv: make(mul_kv, 4, push, sub, c)?,
            })
        };
        consts.iter().filter(fits).map(tile).collect()
    }
}

/// The weight types among the matrices, each once.
fn types(mats: &[(GgmlType, usize, usize)]) -> Vec<GgmlType> {
    let mut types: Vec<_> = mats.iter().map(|m| m.0).collect();
    types.sort_by_key(|t| t.name());
    types.dedup();
    types
}

/// A weight matrix on the card.
struct Mat {
    ty: GgmlType,
    rows: usize,
    cols: usize,
    kind: VectorKind,
    at: Slice,
}

struct Layer {
    mixer_entry: hyper::Entry,
    mixer: Mixer,
    attn_post_norm: Option<Slice>,
    ffn_entry: hyper::Entry,
    ffn: Ffn,
    ffn_post_norm: Option<Slice>,
}

enum Mixer {
    Attention(Attention),
    Linear(Linear),
}

enum Ffn {
    Dense {
        gate: Mat,
        up: Mat,
        down: Mat,
    },
    /// The CPU computes them.
    Experts,
}

impl Layer {
    fn mats(&self) -> impl Iterator<Item = &Mat> {
        let mixer = match &self.mixer {
            Mixer::Attention(a) => vec![&a.wq, &a.wk, &a.wv, &a.wo],
            Mixer::Linear(l) => l.mats(),
        };
        let ffn = match &self.ffn {
            Ffn::Dense { gate, up, down } => vec![gate, up, down],
            Ffn::Experts => vec![],
        };
        self.mixer_entry.mats().chain(self.ffn_entry.mats()).chain(mixer).chain(ffn)
    }

    fn mats_mut(&mut self) -> impl Iterator<Item = &mut Mat> {
        let mixer = match &mut self.mixer {
            Mixer::Attention(a) => vec![&mut a.wq, &mut a.wk, &mut a.wv, &mut a.wo],
            Mixer::Linear(l) => l.mats_mut(),
        };
        let ffn = match &mut self.ffn {
            Ffn::Dense { gate, up, down } => vec![gate, up, down],
            Ffn::Experts => vec![],
        };
        self.mixer_entry.mats_mut().chain(self.ffn_entry.mats_mut()).chain(mixer).chain(ffn)
    }
}

/// The matrices of a layer that go to the card.
fn weights<'a>(l: &DecoderLayer<'a>) -> Vec<Weight<'a>> {
    let mut all = match &l.mixer {
        DecoderMixer::Attention(a) => vec![a.wq, a.wk, a.wv, a.wo],
        DecoderMixer::Linear(l) => linear::weights(l),
    };
    if let DecoderFfn::Dense { gate, up, down } = &l.ffn {
        all.extend([*gate, *up, *down]);
    }
    all.extend([&l.mixer_entry, &l.ffn_entry].into_iter().flat_map(hyper::weights));
    all
}

/// Weights, kernels and shape of a loaded model.
struct Net {
    gpu: Arc<Gpu>,
    /// Those of the GPU, less what computed wrongly in the check and what `late` is for.
    traits: Traits,
    kernels: Kernels,
    /// Better kernels for many tokens, which may come later.
    late: Option<late::Slot>,
    extras: Extras,
    layers: Vec<Layer>,
    out_entry: hyper::Entry,
    out: Mat,
    views: Vec<View>,
    query_growth: Option<QueryGrowth>,
    n_embd: usize,
    /// 0 if every layer has experts.
    n_ff: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_vocab: usize,
    eps: f32,
    attn_scale: f32,
    attn_softcap: f32,
    /// Memory of the matrices in kernels with `Traits::emulate`, as large as any of them needed so far.
    scratch: Mutex<Option<Slice>>,
}

/// Packs tensors into large buffers.
struct Packer<'a> {
    gpu: &'a Arc<Gpu>,
    /// Bytes still to place, which sizes the next buffer.
    left: u64,
    buf: Option<(Arc<Buffer>, u64)>,
    /// What still has to be copied.
    weights: Vec<(Slice, Weight<'a>)>,
}

impl<'a> Packer<'a> {
    fn padded(&self, len: usize) -> u64 {
        (len as u64).next_multiple_of(self.gpu.offset_align().max(16))
    }

    /// Room for `len` bytes.
    fn place(&mut self, len: usize) -> Result<Slice, String> {
        let len = self.padded(len);
        if len > self.gpu.max_range() {
            return Err(format!("a tensor of {} MiB is more than {} can bind", len >> 20, self.gpu.name()));
        }
        let (buf, at) = match self.buf.take() {
            Some((b, at)) if at + len <= b.size => (b, at),
            _ => (self.gpu.buffer(self.left.min(WEIGHT_BUFFER).max(len), Place::Upload)?, 0),
        };
        let out = buf.at(at, len);
        self.left = self.left.saturating_sub(len);
        self.buf = Some((buf, at + len));
        Ok(out)
    }

    fn floats(&mut self, v: &[f32]) -> Result<Slice, String> {
        let at = self.place(v.len() * 4)?;
        self.gpu.upload(&at, 0, &v.iter().flat_map(|e| e.to_le_bytes()).collect::<Vec<u8>>())?;
        Ok(at)
    }

    fn mat(&mut self, w: &Weight<'a>) -> Result<Mat, String> {
        let (at, ty) = (self.place(stored_bytes(w))?, stored(w.ty));
        self.weights.push((at.clone(), *w));
        Ok(Mat { ty, rows: w.rows, cols: w.cols, kind: vector_kind(&self.gpu.traits, ty, w.rows, w.cols), at })
    }
}

/// Does `work` with every number below `n` on several threads, each with its own state from `start`. Ends early when one
/// fails or `stop` is set.
fn share_out<T>(
    n: usize,
    stop: &AtomicBool,
    start: impl Fn() -> T + Sync,
    work: impl Fn(&mut T, usize) -> Result<(), String> + Sync,
) -> Result<(), String> {
    let next = AtomicUsize::new(0);
    let each = || {
        let mut state = start();
        while !stop.load(Ordering::Relaxed) {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            work(&mut state, i).inspect_err(|_| stop.store(true, Ordering::Relaxed))?;
        }
        Ok(())
    };
    on_threads(COPIERS.min(n), "copy weights", each).into_iter().collect()
}

/// Runs `check` beside `copy`, which gets a flag that says when to stop: weights are of no use after a failed check.
fn copy_beside_check(
    copy: impl FnOnce(&AtomicBool) -> Result<(), String> + Send,
    check: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    let stop = AtomicBool::new(false);
    let check = || {
        let checked = catch_unwind(AssertUnwindSafe(check));
        if !matches!(checked, Ok(Ok(()))) {
            stop.store(true, Ordering::Relaxed);
        }
        checked.unwrap_or_else(|e| resume_unwind(e))
    };
    let (copied, checked) = both("copy weights", || copy(&stop), check);
    checked.and(copied)
}

/// Copies weights from the model file to the card, until `stop` is set.
fn copy_weights(gpu: &Arc<Gpu>, weights: &[(Slice, Weight)], stop: &AtomicBool) -> Result<(), String> {
    let start = Instant::now();
    let pieces: Vec<_> = weights.iter().flat_map(|(to, w)| (0..stored_bytes(w)).step_by(PIECE).map(move |at| (to, w, at))).collect();
    let (copied, reading) = (AtomicUsize::new(0), AtomicU64::new(0));
    loading::expect(weights.iter().map(|(_, w)| stored_bytes(w) as u64).sum());
    let copy = |(up, handles): &mut (Uploader, Handles), i: usize| {
        let (to, w, at) = &pieces[i];
        let len = PIECE.min(stored_bytes(w) - at);
        let own = if gpu.traits.own_handles { handles.of(w) } else { None };
        up.copy(to, *at as u64, len, |off, out| {
            let start = Instant::now();
            let read = widen::read(w, own, at + off, out).map_err(|e| format!("cannot read the model: {e}"));
            reading.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            read
        })?;
        copied.fetch_add(1, Ordering::Relaxed);
        loading::add(len as u64);
        Ok(())
    };
    let done = share_out(pieces.len(), stop, || (Uploader::new(gpu), Handles::default()), copy);
    let (copied, took) = (copied.into_inner(), start.elapsed().as_millis());
    if copied < pieces.len() {
        log::debug!("load: stopped after {took} ms with {copied} of {} pieces of the weights copied", pieces.len());
    } else {
        let through = if gpu.traits.own_handles { "a file handle per thread" } else { "one file handle" };
        log::debug!("load: {took} ms to copy the weights to the card through {through}");
        log::debug!("load: {} ms to read them through {through}, summed over the threads", reading.into_inner() / 1_000_000);
    }
    done
}

impl Net {
    fn load(gpu: &Arc<Gpu>, d: &Decoder) -> Result<Loaded, String> {
        if d.layers.iter().any(|l| matches!(&l.mixer, DecoderMixer::Attention(a) if a.index.is_some())) {
            return Err("the model uses sparse attention, which the whole-token graph does not support".into());
        }
        if d.streams > 1 && d.layers.iter().any(|l| matches!(&l.mixer, DecoderMixer::Attention(_))) {
            return Err("the model uses full attention with hyper-connections, which the whole-token graph does not support".into());
        }
        if d.layers.iter().any(|l| l.shared.is_some()) {
            return Err("the model uses shared experts, which the whole-token graph does not support".into());
        }
        let mut t = gpu.traits.clone();
        t.float_matrix &= attention_bytes(d.head_dim as u32, !t.direct_reads) <= t.shared_bytes;
        // Without float matrices attention works in pieces of 32.
        let shape_ok = d.head_dim % if t.float_matrix { 16 } else { 32 } == 0
            && (32..=256).contains(&d.head_dim)
            && d.n_head % d.n_head_kv == 0
            && (2..=16).contains(&(d.n_head / d.n_head_kv));
        if !shape_ok {
            return Err(format!(
                "the whole-token graph does not support {} heads of size {} over {} key heads",
                d.n_head, d.head_dim, d.n_head_kv
            ));
        }
        // The last layer binds its one remaining row where it lies among the rows of the batch.
        if !rows_bind(d.n_embd, gpu.offset_align()) {
            return Err(format!("the whole-token graph does not support embeddings of {} values", d.n_embd));
        }
        // Every layer has the same.
        let linear = d.layers.iter().find_map(|l| if let DecoderMixer::Linear(l) = &l.mixer { Some(l.shape) } else { None });
        if let Some(s) = linear.filter(|s| !linear::supports(*s, t.subgroup)) {
            return Err(format!(
                "the whole-token graph does not support linear attention with {} heads of size {} over {} tokens",
                s.value_heads, s.head_dim, s.kernel
            ));
        }
        // It keeps nothing for the next batch, and Vulkan has no empty buffers.
        let one = |l: &DecoderLayer| matches!(&l.mixer, DecoderMixer::Linear(l) if l.ngrams.as_ref().is_some_and(|n| n.kernel < 2));
        if d.layers.iter().any(one) {
            return Err("the whole-token graph does not support an n-gram convolution over one token".into());
        }
        let mut mats: Vec<_> = d
            .layers
            .iter()
            .flat_map(weights)
            .chain(hyper::weights(&d.out_entry))
            .chain([d.out])
            .map(|w| (stored(w.ty), w.rows, w.cols))
            .collect();
        mats.sort_by_key(|(ty, rows, cols)| (ty.name(), *rows, *cols));
        mats.dedup();
        // The smallest kernels compute 16 rows per workgroup, and Vulkan promises 65535 workgroups.
        if let Some((_, rows, _)) = mats.iter().find(|m| m.1 > 65535 * 16) {
            return Err(format!("the whole-token graph does not support a matrix of {rows} rows"));
        }
        let share = (d.n_head / d.n_head_kv) as u32;
        let full = || d.layers.iter().filter_map(|l| if let DecoderMixer::Attention(a) = &l.mixer { Some(a) } else { None });
        let extras = Extras {
            halves: d.halves,
            head_norms: full().any(|a| a.q_norm.is_some() || a.k_norm.is_some()),
            gated: full().any(|a| a.gated),
            linear,
            streams: d.streams,
            post_norms: d.layers.iter().any(|l| l.attn_post_norm.is_some() || l.ffn_post_norm.is_some()),
            gelu: d.gelu,
            capped: d.attn_softcap != 0.0,
            ngrams: d.layers.iter().any(|l| matches!(&l.mixer, DecoderMixer::Linear(l) if l.ngrams.is_some())),
        };
        let start = Instant::now();
        // Q8_0 mat_nv rounds weights to f16 (hurting hyper-connections) and caps small vector passes at 4 (linear tests 5).
        let q8_nv = extras.streams <= 1 && extras.linear.is_none();
        let special = (std::mem::take(&mut t.nv_matrix) && mats.iter().any(|m| uses_nv_tiles(m.0, q8_nv)))
            .then(|| Traits { nv_matrix: true, ..t.clone() });
        let kernels = Kernels::new(gpu, &t, d.head_dim as u32, share, extras, &d.views, &mats)?;
        log::debug!("kernels: {} ms to compile with {}", start.elapsed().as_millis(), t.matrices());
        let late = special.map(|t| Late::start(gpu, &t, types(&mats), q8_nv)).transpose()?;

        let mut p = Packer { gpu, left: 0, buf: None, weights: Vec::new() };
        let sizes = d.layers.iter().flat_map(|l| {
            let more = match &l.mixer {
                DecoderMixer::Linear(l) => linear::vectors(l),
                DecoderMixer::Attention(a) => [a.q_norm, a.k_norm].into_iter().flatten().map(|v| v.len()).collect(),
            };
            let post = [l.attn_post_norm, l.ffn_post_norm].into_iter().flatten().map(|v| v.len());
            let floats = more.into_iter().chain([d.streams * d.n_embd; 2]).chain(post).map(|n| n * 4);
            weights(l).into_iter().map(|w| stored_bytes(&w)).chain(floats)
        });
        let at_the_end = hyper::weights(&d.out_entry).into_iter().chain([d.out]).map(|w| stored_bytes(&w));
        let views = d.views.iter().map(|v| v.inv_freq.len() * 4);
        p.left = sizes.chain(at_the_end).chain([d.streams * d.n_embd * 4]).chain(views).map(|n| p.padded(n)).sum();
        let mut layers = Vec::with_capacity(d.layers.len());
        for l in &d.layers {
            layers.push(Layer {
                mixer_entry: hyper::Entry::load(&mut p, &l.mixer_entry)?,
                mixer: match &l.mixer {
                    DecoderMixer::Attention(a) => Mixer::Attention(Attention::load(&mut p, a)?),
                    DecoderMixer::Linear(l) => Mixer::Linear(Linear::load(&mut p, l)?),
                },
                attn_post_norm: l.attn_post_norm.map(|v| p.floats(v)).transpose()?,
                ffn_entry: hyper::Entry::load(&mut p, &l.ffn_entry)?,
                ffn_post_norm: l.ffn_post_norm.map(|v| p.floats(v)).transpose()?,
                ffn: match &l.ffn {
                    DecoderFfn::Dense { gate, up, down } => Ffn::Dense { gate: p.mat(gate)?, up: p.mat(up)?, down: p.mat(down)? },
                    DecoderFfn::Experts => Ffn::Experts,
                },
            });
        }
        let mut net = Arc::new(Net {
            traits: t,
            out_entry: hyper::Entry::load(&mut p, &d.out_entry)?,
            out: p.mat(&d.out)?,
            views: d.views.iter().map(|v| View::load(&mut p, v)).collect::<Result<_, _>>()?,
            gpu: gpu.clone(),
            kernels,
            extras,
            late: late.as_ref().map(Late::slot),
            n_ff: if layers.iter().any(|l| matches!(l.ffn, Ffn::Dense { .. })) { d.n_ff } else { 0 },
            layers,
            query_growth: d.query_growth,
            n_embd: d.n_embd,
            n_head: d.n_head,
            n_head_kv: d.n_head_kv,
            head_dim: d.head_dim,
            n_vocab: d.n_vocab,
            eps: d.eps,
            attn_scale: d.attn_scale,
            attn_softcap: d.attn_softcap,
            scratch: Mutex::new(None),
        });
        // The check brings its own numbers, so it need not wait for the weights.
        copy_beside_check(|stop| copy_weights(gpu, &p.weights, stop), || net.check(late.as_ref(), share, &d.views, &mats))?;
        Ok(Loaded { net, late: late.map(Arc::new), few: Arc::default() })
    }

    /// Checks the kernels and replaces those that compute something wrongly.
    fn check(
        self: &mut Arc<Self>,
        late: Option<&Late>,
        share: u32,
        views: &[DecoderView],
        mats: &[(GgmlType, usize, usize)],
    ) -> Result<(), String> {
        let (gpu, start) = (self.gpu.clone(), Instant::now());
        let net = self;
        while let Some(wrong) = check::usual(net, late.is_none())? {
            net.leave_out(wrong, share, views, mats)?;
        }
        if let Some(l) = late {
            l.settle(net, !gpu.traits.background);
            if gpu.lost() {
                return Err(format!("{} stopped working", gpu.name()));
            }
            if net.late_tiles().is_none() {
                while let Some(wrong) = check::batches(net, &net.kernels.tiles)? {
                    net.leave_out(wrong, share, views, mats)?;
                }
                l.give(net);
            }
        }
        log::debug!("kernels: {} ms to check with {}", start.elapsed().as_millis(), net.tiles().traits.matrices());
        Ok(())
    }

    /// Replaces the kernels that computed something wrongly.
    fn leave_out(
        self: &mut Arc<Self>,
        wrong: Wrong,
        share: u32,
        views: &[DecoderView],
        mats: &[(GgmlType, usize, usize)],
    ) -> Result<(), String> {
        let n = Arc::get_mut(self).expect("the check keeps nothing");
        let (t, what) = (&mut n.traits, wrong.what());
        if !wrong.leave_out(t) {
            return Err(format!("{} computes {what} wrongly", t.name));
        }
        log::warn!("{} computes {what} wrongly; using other kernels", t.name);
        if !t.float_matrix && n.head_dim % 32 != 0 {
            return Err(format!("{} has no working attention kernel for heads of size {}", t.name, n.head_dim));
        }
        n.kernels = Kernels::new(&n.gpu, t, n.head_dim as u32, share, n.extras, views, mats)?;
        for l in &mut n.layers {
            for m in l.mats_mut() {
                m.kind = vector_kind(t, m.ty, m.rows, m.cols);
            }
        }
        for m in n.out_entry.mats_mut().chain([&mut n.out]) {
            m.kind = vector_kind(t, m.ty, m.rows, m.cols);
        }
        Ok(())
    }

    fn late_tiles(&self) -> Option<&Tiles> {
        self.late.as_ref().and_then(|l| l.get())
    }

    /// The best kernels for many tokens so far.
    fn tiles(&self) -> &Tiles {
        self.late_tiles().unwrap_or(&self.kernels.tiles)
    }

    /// Memory for an emulated kernel that needs `floats` in all.
    fn scratch_for(&self, floats: usize) -> Slice {
        let mut held = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if !held.as_ref().is_some_and(|s| s.buffer().size >= floats as u64 * 4) {
            *held = Some(self.gpu.buffer(floats as u64 * 4, Place::Device).expect("memory for emulated matrices").all());
        }
        held.clone().expect("made above")
    }

    fn mats(&self) -> impl Iterator<Item = &Mat> {
        self.layers.iter().flat_map(Layer::mats).chain(self.out_entry.mats()).chain([&self.out])
    }

    /// How many of `n` tokens leave a layer. With `all` every token gets logits, otherwise the last layer drops the
    /// others as soon as their keys and values are stored.
    fn leaving(&self, layer: usize, n: usize, all: bool) -> usize {
        if layer + 1 == self.layers.len() && !all {
            1
        } else {
            n
        }
    }
}

/// Whether every row of `n_embd` floats starts at a multiple of `align` bytes, as the card needs to bind it.
fn rows_bind(n_embd: usize, align: u64) -> bool {
    (n_embd as u64 * 4).is_multiple_of(align)
}

struct Loaded {
    net: Arc<Net>,
    late: Option<Arc<Late>>,
    few: Arc<few::Maker>,
}

impl GraphModel for Loaded {
    fn name(&self) -> String {
        let t = &self.net.traits;
        let mut how = vec![format!("{} cores", t.cores), format!("subgroups of {}", t.subgroup)];
        how.push(match &self.late {
            Some(l) if self.net.late_tiles().is_none() && l.pending() => {
                format!("{} until {} are compiled", t.matrices(), l.what)
            }
            _ => self.net.tiles().traits.matrices(),
        });
        how.push(if t.float_matrix { "float matrices" } else { "plain attention" }.into());
        how.push(if t.direct_reads { "direct cache reads" } else { "staged cache reads" }.into());
        how.push(if t.mapped { "mapped weights" } else { "copied weights" }.into());
        let rare = [
            (t.float_matrix && !t.wide_attention, "narrow attention"),
            (t.float_vectors, "float vectors"),
            (!t.wide_vectors && t.subgroup >= 32, "narrow vectors"),
            (t.card_inputs, "inputs in card memory"),
            (t.card_logits, "logits in card memory"),
            (self.net.extras.linear.is_some(), "linear attention"),
            (self.net.layers.iter().any(|l| matches!(l.ffn, Ffn::Experts)), "experts on the CPU"),
        ];
        how.extend(rare.iter().filter(|(on, _)| *on).map(|(_, what)| what.to_string()));
        format!("{}, {}", t.name, how.join(", "))
    }

    fn session(&self, n_ctx: usize) -> Result<Box<dyn GraphSession>, String> {
        Ok(Box::new(State::new(self, n_ctx)?))
    }

    fn measure_kernels(&self) -> Result<Vec<StepTime>, String> {
        let mut times = measure::kernels(&self.net)?;
        times.extend(measure::copies(&self.net.gpu)?);
        Ok(times)
    }
}

/// What the card does in one go: up to the next experts, or up to the logits.
struct Leg {
    steps: Vec<Step>,
    copy: Option<(Slice, Slice)>,
}

/// How the experts that the CPU computes get their inputs and return their results.
struct Exchange {
    /// The layers with experts.
    layers: Vec<usize>,
    /// Their normalized inputs, which the card writes.
    down: Arc<Buffer>,
    up: Input,
    /// The same in memory that the CPU reads and writes fast.
    inputs: Vec<f32>,
    sums: Vec<f32>,
}

/// Buffers of one session. Those with a row per token hold `BATCH` rows.
struct State {
    net: Arc<Net>,
    /// Keeps the kernels coming.
    _late: Option<Arc<Late>>,
    few: Arc<few::Maker>,
    n_kv: usize,
    /// Position of the last token, then the position of every token from `POSITIONS` on.
    pos: Arc<Buffer>,
    input: Input,
    x: Arc<Buffer>,
    /// Normalized activations, and the same in 8 bits and as 16-bit floats.
    xn: Arc<Buffer>,
    xq: Arc<Buffer>,
    xh: Arc<Buffer>,
    /// Queries and gates as the matrix gives them, if there are gates.
    asked: Option<Arc<Buffer>>,
    q: Arc<Buffer>,
    k: Arc<Buffer>,
    attn: Arc<Buffer>,
    splits: Arc<Buffer>,
    gate: Arc<Buffer>,
    up: Arc<Buffer>,
    logits: Arc<Buffer>,
    /// Where the kernel writes the logits when it does not write to `logits` itself.
    card_logits: Option<Arc<Buffer>>,
    /// Keys, then values, of each layer with full attention.
    cache: Vec<(Arc<Buffer>, Arc<Buffer>)>,
    /// Room for linear attention, and what it remembers.
    linear: Option<(linear::Rooms, linear::Memory)>,
    /// Room for hyper-connections.
    hyper: Option<hyper::Rooms>,
    /// Room for the n-gram input.
    ngrams: Option<ngrams::Rooms>,
    experts: Option<Exchange>,
    /// Of single tokens. There is one recording for each leg.
    recordings: HashMap<Reach, Vec<Recording>>,
    /// The last batch and its legs. Few prompts have the length of an earlier one, so the next batch is recorded into the
    /// same memory.
    batch: (Option<Batch>, Vec<Recording>),
    stats: GraphStats,
    times: Times,
}

/// What a run reads of earlier tokens: the cache rows, and which of the two memories of linear attention. The third number
/// is the memory that it writes, and the last has the bits of the factor on the scores of attention.
type Reach = (usize, usize, usize, u32);

/// What the recordings of a batch are for: its tokens, what they see, whether all of them get logits, whether the kernels
/// are the late ones and whether it could use those for few tokens.
type Batch = (usize, Reach, bool, bool, bool);

/// Byte offset of the per-token positions, past any binding alignment Vulkan allows.
const POSITIONS: u64 = 256;

impl State {
    fn new(Loaded { net, late, few }: &Loaded, n_ctx: usize) -> Result<State, String> {
        let g = &net.gpu;
        let n_kv = n_ctx.next_multiple_of(KV_STEP);
        let rows = |n: usize| g.buffer((BATCH * n * 4) as u64, Place::Device);
        let (qd, kvd) = (net.n_head * net.head_dim, net.n_head_kv * net.head_dim);
        let wide = net.extras.streams * net.n_embd;
        let widest = wide.max(qd).max(net.n_ff).max(net.extras.linear.map_or(0, |s| s.value_dim()));
        let kv_bytes = (n_kv * kvd * 2) as u64;
        if kv_bytes > g.max_range() {
            return Err(format!("a context of {n_ctx} tokens is more than {} can bind", g.name()));
        }
        let splits = (1..=n_kv / KV_STEP).map(|i| net.split(i * KV_STEP).0).max().unwrap_or(1);
        let cache = net
            .layers
            .iter()
            .filter(|l| matches!(l.mixer, Mixer::Attention(_)))
            .map(|_| Ok((g.buffer(kv_bytes, Place::Device)?, g.buffer(kv_bytes, Place::Device)?)))
            .collect::<Result<Vec<_>, String>>()?;
        // The mask of attention adds a large negative number to the scores of empty rows, which leaves a NaN there
        // a NaN, so rows must not hold what another program left in the memory.
        g.clear(&cache.iter().flat_map(|(k, v)| [k, v]).collect::<Vec<_>>())?;
        let layers: Vec<usize> = (0..net.layers.len()).filter(|i| matches!(net.layers[*i].ffn, Ffn::Experts)).collect();
        Ok(State {
            n_kv,
            pos: g.buffer(POSITIONS + BATCH as u64 * 4, Place::Input)?,
            input: Input::new(g, BATCH * net.n_embd)?,
            x: rows(wide)?,
            xn: rows(net.n_embd)?,
            // 144 bytes for every 128 values.
            xq: g.buffer(((BATCH * widest).div_ceil(128) * 144) as u64, Place::Device)?,
            xh: g.buffer(if late.is_some() { (BATCH * widest * 2) as u64 } else { 0 }, Place::Device)?,
            asked: if net.extras.gated { Some(rows(2 * qd)?) } else { None },
            q: rows(qd)?,
            k: rows(kvd)?,
            attn: rows(qd)?,
            splits: g.buffer(((qd + net.n_head * 2) * splits * 4) as u64, Place::Device)?,
            gate: rows(net.n_ff)?,
            up: rows(net.n_ff)?,
            logits: g.buffer((BATCH_ALL * net.n_vocab * 4) as u64, Place::Host)?,
            card_logits: match net.traits.card_logits {
                true => Some(g.buffer((BATCH_ALL * net.n_vocab * 4) as u64, Place::Device)?),
                false => None,
            },
            cache,
            linear: net.extras.linear.map(|s| Ok::<_, String>((linear::Rooms::new(s, rows)?, linear::Memory::new(net, s)?))).transpose()?,
            hyper: match net.extras.streams {
                1 => None,
                streams => {
                    let entries = net.layers.iter().flat_map(|l| [&l.mixer_entry, &l.ffn_entry]).chain([&net.out_entry]);
                    Some(hyper::Rooms::new(net.n_embd, streams, hyper::rank(entries), rows)?)
                }
            },
            ngrams: match net.extras.ngrams {
                true => Some(ngrams::Rooms::new(Input::new(g, BATCH * net.n_embd)?, net.n_embd, net.extras.streams, rows)?),
                false => None,
            },
            recordings: HashMap::new(),
            batch: (None, (0..=layers.len()).map(|_| Recording::new(g)).collect::<Result<_, _>>()?),
            experts: match layers.is_empty() {
                true => None,
                false => Some(Exchange {
                    layers,
                    down: g.buffer((BATCH * net.n_embd * 4) as u64, Place::Host)?,
                    up: Input::new(g, BATCH * net.n_embd)?,
                    inputs: Vec::new(),
                    sums: Vec::new(),
                }),
            },
            stats: GraphStats::default(),
            times: Times::default(),
            net: net.clone(),
            _late: late.clone(),
            few: few.clone(),
        })
    }

    /// The steps for `n` tokens.
    fn legs(&self, tiles: &Tiles, few: Option<&Few>, n: usize, (n_kv, before, after, scale): Reach, all: bool) -> Vec<Leg> {
        let net = &*self.net;
        let mut b = Builder { net, tiles, few, steps: Vec::new(), tile: None };
        let acts = |f: Slice, n: usize| Acts { f, q: self.xq.all(), h: self.xh.all(), n };
        let row = (net.n_embd * 4) as u64;
        // Of the text between the layers.
        let wide = net.extras.streams as u64 * row;
        let rooms = self.hyper.as_ref();
        let mut x = self.input.all().part(0, n as u64 * row);
        if rooms.is_some() {
            let to = self.x.at(0, n as u64 * wide);
            b.repeat(&x, &to, n);
            x = to;
        }
        let last_pos = self.pos.at(0, 4);
        let every_pos = self.pos.at(POSITIONS, n as u64 * 4);
        let heads = Heads { q: self.q.all(), out: self.attn.all(), splits: self.splits.all() };
        let mut legs = Vec::new();
        let mut m = n;
        let (mut cache, mut memories) = (self.cache.iter(), 0..);
        for (i, l) in net.layers.iter().enumerate() {
            m = net.leaving(i, n, all);
            let pos = if m == 1 { &last_pos } else { &every_pos };

            if let Mixer::Linear(Linear { ngrams: Some(g), .. }) = &l.mixer {
                let (_, memory) = self.linear.as_ref().expect("made for models with linear attention");
                let r = self.ngrams.as_ref().expect("made for models with an n-gram table");
                b.ngrams(g, &x, r, &[before, after].map(|which| memory.ngrams(which)), n, acts);
            }
            let xn = self.xn.at(0, n as u64 * row);
            b.enter(&l.mixer_entry, &x, &xn, (n, m), rooms, acts);
            let xq = acts(xn, n);
            let left = self.row_of(&x, n - m, m);
            let to = self.x.at(0, m as u64 * wide);
            // A norm on what a layer adds needs room first, and so do the weights of hyper-connections. Nothing reads the
            // normalized inputs of the layer any more by then.
            let branch = rooms.map_or(&self.xn, |r| &r.block).at(0, m as u64 * row);
            let waits = |norm: &Option<Slice>| norm.is_some() || rooms.is_some();
            let out = if waits(&l.attn_post_norm) { Out::Plain(&branch) } else { Out::Add(&to, &left) };
            match &l.mixer {
                Mixer::Attention(a) => {
                    let (kc, vc) = cache.next().expect("one for each layer with full attention");
                    let (asked, q, k) = (if a.gated { &self.asked } else { &None }, self.q.all(), self.k.all());
                    let asked = asked.as_ref().map(|b| b.all());
                    b.convert(&xq, &[(&a.wq, m), (&a.wk, n), (&a.wv, n)]);
                    b.mat(&a.wq, &xq, m, Out::Plain(asked.as_ref().unwrap_or(&q)));
                    b.mat(&a.wk, &xq, n, Out::Plain(&k));
                    let stored = if n == 1 { &last_pos } else { &every_pos };
                    b.mat(&a.wv, &xq, n, Out::Cache(&vc.all(), stored));
                    let view = &net.views[a.view];
                    b.turned(asked.as_ref(), a.q_norm.as_ref(), view, &q, &q, pos, net.n_head, m, false);
                    b.turned(None, a.k_norm.as_ref(), view, &k, &kc.all(), stored, net.n_head_kv, n, true);
                    b.attention(a.view, view.window, &heads, (&kc.all(), &vc.all()), pos, m, n_kv, f32::from_bits(scale));
                    if let Some(asked) = &asked {
                        b.attention_gate(asked, &heads.out, m);
                    }

                    let seen = acts(self.attn.all(), m);
                    b.convert(&seen, &[(&a.wo, m)]);
                    b.mat(&a.wo, &seen, m, out);
                }
                Mixer::Linear(l) => {
                    let (rooms, memory) = self.linear.as_ref().expect("made for models with linear attention");
                    let past = memories.next().map(|i| [before, after].map(|which| memory.layer(which, i, l.rest.shape))).expect("endless");
                    b.linear(l, &xq, rooms, &past, m, acts, out);
                }
            }
            match &l.attn_post_norm {
                Some(w) => b.norm_add(&branch, w, &left, &to, m),
                None if rooms.is_some() => b.share(&left, &branch, rooms, &to, m),
                None => {}
            }

            let xn = self.xn.at(0, m as u64 * row);
            b.enter(&l.ffn_entry, &to, &xn, (m, m), rooms, acts);
            match &l.ffn {
                Ffn::Dense { gate, up, down } => {
                    let xq = acts(xn, m);
                    b.convert(&xq, &[(gate, m), (up, m)]);
                    b.mat(gate, &xq, m, Out::Plain(&self.gate.all()));
                    b.mat(up, &xq, m, Out::Plain(&self.up.all()));
                    b.glu(&self.gate.all(), &self.up.all(), m * net.n_ff);
                    let g = acts(self.gate.all(), m);
                    b.convert(&g, &[(down, m)]);
                    b.mat(down, &g, m, if waits(&l.ffn_post_norm) { Out::Plain(&branch) } else { Out::Add(&to, &to) });
                    match &l.ffn_post_norm {
                        Some(w) => b.norm_add(&branch, w, &to, &to, m),
                        None if rooms.is_some() => b.share(&to, &branch, rooms, &to, m),
                        None => {}
                    }
                }
                Ffn::Experts => {
                    let e = self.experts.as_ref().expect("made for models with experts");
                    let copy = Some((xn, e.down.at(0, m as u64 * row)));
                    legs.push(Leg { steps: std::mem::take(&mut b.steps), copy });
                    let sums = e.up.all().part(0, m as u64 * row);
                    match &l.ffn_post_norm {
                        Some(w) => b.norm_add(&sums, w, &to, &to, m),
                        None if rooms.is_some() => b.share(&to, &sums, rooms, &to, m),
                        None => b.add(&to, &sums, m * net.n_embd),
                    }
                }
            }
            x = to;
        }
        let xn = self.xn.at(0, m as u64 * row);
        b.enter(&net.out_entry, &x, &xn, (m, m), rooms, acts);
        let xq = acts(xn, m);
        b.convert(&xq, &[(&net.out, m)]);
        b.mat(&net.out, &xq, m, Out::Plain(&self.card_logits.as_ref().unwrap_or(&self.logits).all()));
        let bytes = (m * net.n_vocab * 4) as u64;
        let copy = self.card_logits.as_ref().map(|c| (c.at(0, bytes), self.logits.at(0, bytes)));
        legs.push(Leg { steps: b.steps, copy });
        legs
    }

    /// Rows `first` to `first + m` of the residual stream `x`.
    fn row_of(&self, x: &Slice, first: usize, m: usize) -> Slice {
        let row = (self.net.extras.streams * self.net.n_embd * 4) as u64;
        x.part(first as u64 * row, m as u64 * row)
    }
}

impl GraphSession for State {
    fn max_batch(&self, all: bool) -> usize {
        if all {
            BATCH_ALL
        } else {
            BATCH
        }
    }

    fn input(&mut self, n: usize) -> &mut [f32] {
        self.input.floats(n * self.net.n_embd)
    }

    fn rows(&mut self, n: usize) -> &mut [f32] {
        self.ngrams.as_mut().map_or(&mut [], |r| r.found.floats(n * self.net.n_embd))
    }

    fn forward(&mut self, n: usize, pos: usize, all: bool, logits: &mut Vec<f32>, experts: &mut Experts) -> Result<(), String> {
        assert!((1..=self.max_batch(all)).contains(&n) && pos + n <= self.n_kv, "batch does not fit the session");
        self.times.lap(None);
        self.pos.write(0, &((pos + n - 1) as u32).to_le_bytes());
        self.pos.write(POSITIONS, &(pos..pos + n).flat_map(|p| (p as u32).to_le_bytes()).collect::<Vec<u8>>());
        self.times.lap(Some(part::INPUTS));
        let all = all && n > 1;
        let n_logits = if all { n } else { 1 } * self.net.n_vocab;
        let rows = (pos + n).next_multiple_of(KV_STEP);
        let timing = self.times.timing;
        let mut start = Instant::now();
        let mut new = Vec::new();
        let net = self.net.clone();
        let tiles = net.tiles();
        let maker = self.few.clone();
        let few = maker.get(&net, tiles, n);
        let (from, to) = self.linear.as_ref().map_or((0, 0), |(_, m)| (m.from(pos), m.to()));
        let growth = net.query_growth.map_or(1.0, |q| q.at(pos));
        debug_assert!(net.query_growth.is_none_or(|q| q.same(pos) >= n), "the queries of a batch have one factor");
        let reach = (rows, from, to, (net.attn_scale * growth).to_bits());
        let batch = (n, reach, all, tiles.traits.nv_matrix, few.is_some());
        if n > 1 && self.batch.0 != Some(batch) {
            self.batch.0 = None;
            new = self.legs(tiles, few, n, reach, all);
        } else if n == 1 && !self.recordings.contains_key(&reach) {
            if self.recordings.len() >= RECORDINGS {
                self.recordings.clear();
            }
            let legs = self.legs(tiles, few, n, reach, all).into_iter();
            let made = legs.map(|l| self.net.gpu.record(l.steps, l.copy, timing)).collect::<Result<_, _>>()?;
            self.recordings.insert(reach, made);
            if timing == Timing::Whole {
                self.times.add(part::RECORD, start.elapsed().as_secs_f64() * 1e3);
            }
        }
        let recordings = if n > 1 { &mut self.batch.1 } else { self.recordings.get_mut(&reach).expect("inserted above") };
        let mut new = new.into_iter();
        for (i, r) in recordings.iter_mut().enumerate() {
            if let Some(leg) = new.next() {
                r.record(leg.steps, leg.copy, timing, true)?;
                if timing == Timing::Whole {
                    self.times.add(part::RECORD, (r.began - start).as_secs_f64() * 1e3);
                }
            }
            r.run()?;
            self.stats.submits += r.submits() as u64;
            self.stats.dispatches += r.dispatches() as u64;
            for (label, ns) in r.times()? {
                self.times.add(label, ns / 1e6);
            }
            let Some((e, layer)) = self.experts.as_mut().and_then(|e| e.layers.get(i).copied().map(|l| (e, l))) else { continue };
            self.times.lap(None);
            let floats = net.leaving(layer, n, all) * net.n_embd;
            e.inputs.clear();
            e.down.read_f32(floats, &mut e.inputs);
            e.sums.resize(floats, 0.0);
            experts(layer, &e.inputs, &mut e.sums)?;
            e.up.floats(floats).copy_from_slice(&e.sums);
            self.times.lap(Some(part::EXPERTS));
            start = Instant::now();
        }
        if n > 1 {
            self.batch.0 = Some(batch);
        }
        self.times.lap(None);
        self.logits.read_f32(n_logits, logits);
        self.times.lap(Some(part::LOGITS));
        Ok(())
    }

    fn commit(&mut self, n: usize) {
        if let Some((_, m)) = &mut self.linear {
            m.commit(n);
        }
    }

    fn checkpoint(&mut self) -> Result<(), String> {
        self.linear.as_mut().map_or(Ok(()), |(_, m)| m.save())
    }

    fn rewind(&mut self, n: usize) -> Result<usize, String> {
        self.linear.as_mut().map_or(Ok(n), |(_, m)| m.rewind(n))
    }

    fn stats(&self) -> GraphStats {
        self.stats
    }

    fn set_timing(&mut self, timing: Timing) {
        self.times = Times::new(timing);
        self.recordings.clear();
        self.batch.0 = None;
    }

    fn take_times(&mut self) -> Vec<StepTime> {
        self.times.take()
    }
}

/// `n` rows of activations as floats, with room for the same rows in 8 bits and as 16-bit floats.
struct Acts {
    f: Slice,
    q: Slice,
    h: Slice,
    n: usize,
}

impl Acts {
    fn read_as(&self, r: Reads) -> &Slice {
        match r {
            Reads::Floats => &self.f,
            Reads::Halves => &self.h,
            Reads::Bytes => &self.q,
        }
    }
}

/// Where a matrix product goes.
enum Out<'a> {
    Plain(&'a Slice),
    /// To the first slice, with the second one added.
    Add(&'a Slice, &'a Slice),
    /// To the cache rows given by a position buffer, as f16.
    Cache(&'a Slice, &'a Slice),
}

/// Writes steps with the push constants ggml's kernels expect. The comments name their fields.
struct Builder<'a> {
    net: &'a Net,
    /// For products with many tokens.
    tiles: &'a Tiles,
    /// For products with as many tokens as these take.
    few: Option<&'a Few>,
    steps: Vec<Step>,
    /// The tile to use instead of the best one, for the check of all kernels.
    tile: Option<usize>,
}

/// Workgroup counts for `n` groups in a row, spread over x and z when x cannot hold them.
fn spread(n: usize) -> [u32; 3] {
    let z = n.div_ceil(65535);
    [n.div_ceil(z) as u32, 1, z as u32]
}

/// Workgroup counts for `n` values, 512 per workgroup and 512 workgroups in a layer.
fn by_512(n: usize) -> [u32; 3] {
    [1, n.div_ceil(512).min(512) as u32, n.div_ceil(262144) as u32]
}

impl Builder<'_> {
    fn push(&mut self, label: impl Into<String>, pipe: &Arc<Pipeline>, bind: Vec<(Slice, Use)>, push: Vec<u32>, groups: [u32; 3]) {
        self.steps.push(Step { pipe: pipe.clone(), bind, push, groups, work: 0, label: label.into() });
    }

    fn norm(&mut self, x: &Slice, w: &Slice, out: &Slice, n: usize) {
        self.norm_rows((x, 1), w, out, n);
    }

    /// Norms the `parts` vectors that each of `n` tokens has in `x`. `w` holds scales for each of the parts.
    fn norm_rows(&mut self, (x, parts): (&Slice, usize), w: &Slice, out: &Slice, n: usize) {
        let bind = vec![(x.clone(), Use::Read), (w.clone(), Use::Read), (out.clone(), Use::Write)];
        self.push("norm", &self.net.kernels.norm, bind, self.norm_push(parts, n), [parts as u32, n as u32, 1]);
    }

    /// Norms `n` rows of `x` and adds `residual`.
    fn norm_add(&mut self, x: &Slice, w: &Slice, residual: &Slice, out: &Slice, n: usize) {
        let mut bind = vec![(x.clone(), Use::Read), (w.clone(), Use::Read), (out.clone(), Use::Write), (residual.clone(), Use::Read)];
        // The kernel can also scale the sum, which nothing here asks for.
        bind.push((w.clone(), Use::Read));
        let pipe = self.net.kernels.norm_add.as_ref().expect("made for models that norm what they add");
        self.push("norm plus residual", pipe, bind, self.norm_push(1, n), [1, n as u32, 1]);
    }

    fn norm_push(&self, parts: usize, n: usize) -> Vec<u32> {
        let (d, s, t) = (self.net.n_embd as u32, parts as u32, n as u32);
        let full = [d, s, t, 1, 1, d, d * s, d * s * t];
        let mut p = vec![d * s * t];
        p.extend(full); // src0: ne00 to ne03, nb00 to nb03
        p.extend([d, s, 1, 1, 1, d, d * s, d * s]); // src1, the same for all tokens
        p.extend(full); // dst
        p.extend([0, self.net.eps.to_bits(), 0, 0]); // misalign_offsets, param1 to param3
        p
    }

    /// Whether products with `m` tokens use the kernels for vectors.
    fn as_vectors(&self, m: usize) -> bool {
        m == 1 || self.few.is_some_and(|f| f.tokens == m)
    }

    /// Converts `a` to what the products of `mats` with that many tokens read.
    fn convert(&mut self, a: &Acts, mats: &[(&Mat, usize)]) {
        let k = &self.net.kernels;
        let ne = a.n * mats[0].0.cols;
        let form = |w: &Mat, m: usize| if self.as_vectors(m) { k.vectors[&w.kind].reads } else { self.tiles.by_type[&w.ty][0].reads };
        let read = |r| mats.iter().any(|(w, m)| form(w, *m) == r);
        let (bytes, halves) = (read(Reads::Bytes), read(Reads::Halves));
        if bytes {
            let groups = ne.div_ceil(self.net.traits.subgroup as usize * 4);
            let bind = vec![(a.f.clone(), Use::Read), (a.q.clone(), Use::Write)];
            self.push("quantize", &k.quantize, bind, vec![ne as u32, groups as u32], [groups.min(65535) as u32, 1, 1]);
        }
        if halves {
            let mut p = vec![0; 30]; // the shapes, offsets and parameters after `ne` are unused
            p[0] = ne as u32;
            let bind = vec![(a.f.clone(), Use::Read), (a.h.clone(), Use::Write)];
            self.push("halve", &k.halve, bind, p, by_512(ne));
        }
    }

    /// Multiplies the last `m` rows of `a` by `w`.
    fn mat(&mut self, w: &Mat, a: &Acts, m: usize, out: Out) {
        let (rows, cols) = (w.rows as u32, w.cols as u32);
        let to = match out {
            Out::Plain(_) => "",
            Out::Add(..) => " plus residual",
            Out::Cache(..) => " to the cache",
        };
        let mut label = format!("{} {rows}x{cols} x{m}{to}", w.ty.name());
        if !self.as_vectors(m) {
            debug_assert_eq!(m, a.n);
            let t = m as u32;
            let traits = &self.tiles.traits;
            let k = self.tile.map_or_else(|| self.tiles.pick(w.ty, w.rows, m), |i| &self.tiles.by_type[&w.ty][i]);
            let mut bind = vec![(w.at.clone(), Use::Read), (a.read_as(k.reads).clone(), Use::Read)];
            let pipe = match out {
                Out::Plain(d) => {
                    bind.push((d.clone(), Use::Write));
                    &k.mul
                }
                Out::Add(d, r) => {
                    bind.extend([(d.clone(), Use::Write), (r.clone(), Use::Read)]);
                    &k.mul_add
                }
                Out::Cache(d, pos) => {
                    bind.extend([(d.clone(), Use::Write), (pos.clone(), Use::Read)]);
                    &k.mul_kv
                }
            };
            // M N K, stride_a stride_b stride_d, batch strides, base_work_group_z num_batches k_split,
            // ne02 ne12 broadcast2 broadcast3, scale_per_expert scale_ne0
            let mut p = vec![rows, t, cols, cols, cols, rows, rows * cols, cols * t, rows * t, 0, 1, cols, 1, 1, 1, 1, 0, 0];
            let groups = [w.rows.div_ceil(k.rows), m.div_ceil(k.tokens)];
            if k.reads != Reads::Bytes {
                // padded_N: the last tile of `mat_nv` reads activations past the last token, which the buffer has room
                // for, and drops what it computes from them. The rest is for batches and Stream-K.
                p.push(t.next_multiple_of(k.tokens as u32));
                p.resize(30, 0);
            }
            if k.scratch > 0 && traits.emulate {
                bind.push((self.net.scratch_for(groups[0] * groups[1] * k.scratch), Use::Write));
            }
            self.push(label, pipe, bind, p, [groups[0] as u32, groups[1] as u32, 1]);
            self.steps.last_mut().expect("just pushed").work = (w.rows * w.cols * m) as u64;
            return;
        }
        let net = self.net;
        let k = &net.kernels.vectors[&w.kind];
        let (mul, mul_kv) = match self.few.filter(|_| m > 1) {
            Some(few) => {
                label += " as vectors";
                let (mul, mul_kv) = few.get(w.kind);
                (mul, mul_kv)
            }
            None => (&k.mul, &k.mul_kv),
        };
        let (pipe, d, extra, flags) = match out {
            Out::Plain(d) => (mul, d, d, 0),
            Out::Add(d, r) => (mul, d, r, 1), // MAT_VEC_FUSION_FLAGS_BIAS0
            // The first position is the row for the first token, and the others follow it.
            Out::Cache(d, pos) => (mul_kv, d, pos, 0),
        };
        let bind = vec![
            (w.at.clone(), Use::Read),
            (a.read_as(k.reads).clone(), Use::Read),
            (d.clone(), Use::Write),
            (extra.clone(), Use::Read),
            (extra.clone(), Use::Read),
        ];
        // The first row to read is picked as batch `t` of `t + 1`, which all share the one matrix. The result starts at the
        // first row all the same, so its stride is 0 unless there are more rows, which then are all rows of `a`.
        let t = (a.n - m) as u32;
        debug_assert!(m == 1 || t == 0);
        let stride = if m > 1 { rows } else { 0 };
        // ncols stride_a stride_b stride_d, batch strides, fusion_flags, base_work_group_y ne02 ne12
        // broadcast2 broadcast3
        let p = vec![cols, cols, cols, rows, rows * cols, cols, stride, flags, t, 1, t + 1, t + 1, 1];
        self.push(label, pipe, bind, p, spread(w.rows.div_ceil(k.rows)));
        self.steps.last_mut().expect("just pushed").work = (w.rows * w.cols * m) as u64;
    }

    /// `x += y` over `n` values.
    fn add(&mut self, x: &Slice, y: &Slice, n: usize) {
        let t = n as u32;
        let mut p = vec![t];
        p.extend([t, 1, 1, 1, 1, t, t, t].repeat(3)); // the shape and strides of both inputs and the output
        p.extend([0; 4]); // misalign_offsets, param1 to param3
        let bind = vec![(x.clone(), Use::Read), (y.clone(), Use::Read), (x.clone(), Use::Write)];
        self.push("add", &self.net.kernels.add, bind, p, by_512(n));
    }

    /// `gate = act(gate) * up` over `n` values, with SiLU or GELU.
    fn glu(&mut self, gate: &Slice, up: &Slice, n: usize) {
        let t = n as u32;
        let mut p = vec![t, t, t, 2, 0, 0]; // N ne00 ne20, mode 2 is separate inputs, alpha limit
        p.extend([1, t, t, t].repeat(3)); // strides of both inputs and the output
        p.extend([1, 1, 0]); // ne21 ne22 misalign_offsets
        p.extend([0, 31].repeat(3)); // division by shifting out every bit: one row holds everything
        let bind = vec![(gate.clone(), Use::Read), (up.clone(), Use::Read), (gate.clone(), Use::Write)];
        let groups = by_512(n);
        self.push(if self.net.extras.gelu { "geglu" } else { "swiglu" }, &self.net.kernels.glu, bind, p, groups);
    }
}

#[cfg(test)]
mod tests {
    use super::spirv::HalfModes;
    use super::*;
    use std::sync::Barrier;
    use std::time::Duration;

    #[test]
    fn rows_must_start_where_the_card_can_bind() {
        assert!(rows_bind(576, 256) && rows_bind(100, 16));
        assert!(!rows_bind(100, 64) && !rows_bind(258, 16));
    }

    /// `values` as the kernel `halve` turns them into 16-bit floats, and the modes it was loaded with.
    fn halved(without: Without, values: &[f32]) -> Result<(HalfModes, Vec<half::f16>), String> {
        let gpu = Gpu::open(&std::env::var("DRAGGY_TEST_GPU").unwrap_or_default(), without)?;
        let list = List::new(&gpu, &gpu.traits);
        let pipe = list.add(spv!("halve"), 2, 30, 0, &[])?;
        // Where a driver rounds to even anyway, only the code shows that the kernel asks for it.
        let asks = |c| spirv::capabilities(&list.kernels.borrow()[0].0.code).any(|have| have == c);
        let modes = gpu.traits.half_modes;
        assert_eq!((asks(spirv::ROUND_EVEN), asks(spirv::KEEP_SMALL)), (modes.round_even, modes.keep_small));
        list.compile(1, &AtomicBool::new(false))?;
        let n = values.len().next_multiple_of(2);
        let (from, to) = (gpu.buffer(n as u64 * 4, Place::Host)?, gpu.buffer(n as u64 * 2, Place::Host)?);
        from.write_f32(0, values);
        let mut push = vec![0; 30];
        push[0] = values.len() as u32;
        let bind = vec![(from.all(), Use::Read), (to.all(), Use::Write)];
        let step = Step { pipe, bind, push, groups: by_512(n), work: 0, label: "halve".into() };
        gpu.record(vec![step], None, Timing::Off)?.run()?;
        let mut pairs = Vec::new();
        to.read_f32(n / 2, &mut pairs);
        let bits = pairs.iter().flat_map(|p| [p.to_bits() as u16, (p.to_bits() >> 16) as u16]);
        Ok((modes, bits.take(values.len()).map(half::f16::from_bits).collect()))
    }

    /// `half` rounds to the nearest value, and to the even one of two that are equally near.
    #[test]
    fn halves_round_to_even_where_the_driver_can() {
        let mut values = Vec::new();
        // From the smallest value above 0 to one below the largest: exactly between two neighbours, and a little beside.
        for bits in [1u16, 2, 3, 511, 512, 1022, 1023, 1024, 1025, 5000, 5001, 0x3bff, 0x3c00, 0x3c01, 0x3c02, 0x7bfd, 0x7bfe] {
            let [low, high] = [bits, bits + 1].map(|b| half::f16::from_bits(b).to_f32());
            let middle = (low + high) / 2.0;
            for v in [low, middle.next_down(), middle, middle.next_up()] {
                values.extend([v, -v]);
            }
        }
        for without in [Without::default(), Without { half_modes: true, ..Without::default() }] {
            let (modes, got) = match halved(without, &values) {
                Err(e) if std::env::var("DRAGGY_TEST_GPU").is_err() => return eprintln!("skipped: {e}"),
                done => done.unwrap(),
            };
            assert!(!without.half_modes || modes == HalfModes::default());
            let small = |v: f32| v.abs() < half::f16::MIN_POSITIVE.to_f32();
            let other: Vec<_> = values.iter().zip(&got).filter(|(v, g)| half::f16::from_f32(**v).to_bits() != g.to_bits()).collect();
            println!(
                "{modes:?}: {} of {} values differ from round to even, {} of them small",
                other.len(),
                got.len(),
                other.iter().filter(|(v, _)| small(**v)).count()
            );
            let bad: Vec<_> = other.iter().filter(|(v, _)| modes.round_even && (modes.keep_small || !small(**v))).collect();
            assert!(bad.is_empty(), "{modes:?}: {bad:?}");
        }
    }

    /// Tiles of 256 tokens come only when asked for, and only where they fit into the shared memory. They are listed and
    /// not compiled, as few cards have the matrices for them.
    #[test]
    fn long_tiles_need_the_switch_and_the_room() {
        let name = std::env::var("DRAGGY_TEST_GPU").unwrap_or_default();
        let gpu = match Gpu::open(&name, Without::default()) {
            Err(e) if std::env::var("DRAGGY_TEST_GPU").is_err() => return eprintln!("skipped: {e}"),
            done => done.unwrap(),
        };
        assert!(!gpu.traits.long_tiles);
        assert!(Gpu::open(&name, Without { tile_limit: true, ..Default::default() }).unwrap().traits.long_tiles);
        // The rows and tokens of each tile, and how many kernels are made for 256 tokens only.
        let tiles = |ty, long_tiles, shared_bytes, invocations| {
            let t = Traits { nv_matrix: false, int_matrix: true, long_tiles, shared_bytes, invocations, ..gpu.traits.clone() };
            let list = List::new(&gpu, &t);
            let sizes = Tiles::listed(&list, &[ty], true)?.by_type[&ty].iter().map(|t| (t.rows, t.tokens)).collect::<Vec<_>>();
            let short = list.kernels.borrow().iter().filter(|(k, _)| k.name.contains("_short")).count();
            Ok::<_, String>((sizes, short))
        };
        if let Err(e) = tiles(GgmlType::Q4K, false, 65_536, 1024) {
            assert!(e.contains("SPIR-V capability"), "{e}");
            return eprintln!("skipped: {e}");
        }
        for (ty, rows, short) in [(GgmlType::Q4K, 128, 3), (GgmlType::Q5K, 128, 3), (GgmlType::Q6K, 64, 0), (GgmlType::Q8_0, 128, 3)] {
            let mut sizes = vec![(16, 16), (64, 32), (64, 64), (rows, 128)];
            assert_eq!(tiles(ty, false, 65_536, 1024).unwrap(), (sizes.clone(), 0), "{}", ty.name());
            // The tile of 128 tokens has one invocation for every 32 products of a row and a token.
            assert_eq!(tiles(ty, true, 65_536, rows as u32 * 4).unwrap(), (sizes.clone(), 0), "{}", ty.name());
            assert_eq!(tiles(ty, true, 32_768, 1024).unwrap(), (sizes[..3].to_vec(), 0), "{}", ty.name());
            sizes.push((rows, 256));
            assert_eq!(tiles(ty, true, 65_536, 1024).unwrap(), (sizes, short), "{}", ty.name());
        }
        // Enough room for 128 tokens and too little for 256.
        let short_of_room = tiles(GgmlType::Q6K, true, 49_152, 1024).unwrap();
        assert_eq!(short_of_room, (vec![(16, 16), (64, 32), (64, 64), (64, 128)], 0));
    }

    #[test]
    fn a_failed_check_stops_the_copying() {
        const PIECES: usize = 100_000;
        let fails = || Err("computes wrongly".to_string());
        for check in [fails, || panic!("computes wrongly")] {
            let (copied, begun) = (AtomicUsize::new(0), Barrier::new(2));
            let copy = |stop: &AtomicBool| {
                share_out(
                    PIECES,
                    stop,
                    || (),
                    |(), i| {
                        if i == 0 {
                            begun.wait();
                        }
                        std::thread::sleep(Duration::from_millis(1));
                        copied.fetch_add(1, Ordering::Relaxed);
                        Ok(())
                    },
                )
            };
            let checked = || {
                begun.wait();
                check()
            };
            let done = catch_unwind(AssertUnwindSafe(|| copy_beside_check(copy, checked)));
            assert!(!matches!(done, Ok(Ok(()))));
            // All of them take 25 seconds.
            assert!(copied.into_inner() < PIECES / 2);
        }
    }

    #[test]
    fn every_piece_is_copied_once_unless_one_fails() {
        let count: Vec<_> = (0..100).map(|_| AtomicUsize::new(0)).collect();
        let copy = |stop: &AtomicBool| {
            share_out(
                count.len(),
                stop,
                || (),
                |(), i| {
                    count[i].fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
            )
        };
        assert_eq!(copy_beside_check(copy, || Ok(())), Ok(()));
        assert!(count.iter().all(|c| c.load(Ordering::Relaxed) == 1));
        let broken = |stop: &AtomicBool| share_out(100, stop, || (), |(), i| if i == 7 { Err("cannot read".into()) } else { Ok(()) });
        assert_eq!(copy_beside_check(broken, || Ok(())), Err("cannot read".into()));
    }

    #[test]
    fn q8_nv_gate_excludes_only_q8_0() {
        assert!(!uses_nv_tiles(GgmlType::Q8_0, false));
        assert!(uses_nv_tiles(GgmlType::Q8_0, true));
        assert!(uses_nv_tiles(GgmlType::Q4K, false));
        assert!(uses_nv_tiles(GgmlType::Q5K, false));
        assert!(uses_nv_tiles(GgmlType::Q6K, false));
        assert!(!uses_nv_tiles(GgmlType::Bf16, true));
        assert!(!uses_nv_tiles(GgmlType::F32, true));
    }
}
