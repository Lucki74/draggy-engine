//! Hook for backends that run the whole decoder on a device instead of one matrix product at a
//! time (`accel`). The device holds the weights and the key/value cache, and one call runs every
//! layer for a batch of tokens.

pub use crate::delta_net::Shape as LinearShape;
pub use crate::memory::Checkpoints;
use crate::mmap::Bytes;
use crate::quant::GgmlType;
use std::collections::HashMap;
use std::fs::File;
use std::sync::Arc;
use std::time::Instant;

/// A weight matrix as it lies in the model file: `rows` rows of `cols` elements.
#[derive(Clone, Copy)]
pub struct Weight<'a> {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub data: &'a [u8],
    pub(crate) file: &'a Bytes,
    pub(crate) start: usize,
}

impl Weight<'_> {
    /// Fills `out` with the weight's bytes from `at` on, straight from the file. `own` is a handle from `Handles`.
    pub fn read(&self, own: Option<&File>, at: usize, out: &mut [u8]) -> std::io::Result<()> {
        self.file.read_through(own, self.start + at, out)
    }
}

/// Handles of one thread to the files that weights lie in. Reads through one handle may take turns on Windows.
#[derive(Default)]
pub struct Handles(Vec<(*const Bytes, Option<File>)>);

impl Handles {
    pub fn of(&mut self, w: &Weight) -> Option<&File> {
        let file = std::ptr::from_ref(w.file);
        let i = self.0.iter().position(|(f, _)| *f == file).unwrap_or_else(|| {
            self.0.push((file, w.file.reopen()));
            self.0.len() - 1
        });
        self.0[i].1.as_ref()
    }
}

/// The weights of a layer with linear attention. The names are those of `delta_net`.
pub struct DecoderLinear<'a> {
    pub shape: LinearShape,
    /// Queries, keys and values.
    pub qkv: Weight<'a>,
    /// Gate on the output.
    pub gate: Weight<'a>,
    /// How much of a new value is written, one row per value head.
    pub beta: Weight<'a>,
    /// How fast the memory fades, one row per value head: by `exp(softplus(alpha + decay_bias) * decay)`.
    pub alpha: Weight<'a>,
    pub decay_bias: &'a [f32],
    pub decay: &'a [f32],
    /// `kernel` weights per channel, the oldest token first.
    pub conv: &'a [f32],
    pub norm: &'a [f32],
    pub out: Weight<'a>,
    /// The gate becomes a factor through a sigmoid. Otherwise it is SiLU.
    pub sigmoid_gate: bool,
    /// What the layer adds to the text before it reads it.
    pub ngrams: Option<Box<DecoderNgrams<'a>>>,
}

/// The weights that turn rows of an n-gram table into a part of the text, for models with hyper-connections. The table
/// itself stays in the file: `GraphSession::rows` gets the rows of each token, `n_embd` values in all. The names are those
/// of `ngram`.
pub struct DecoderNgrams<'a> {
    pub key: Weight<'a>,
    pub value: Weight<'a>,
    /// Scales of the norms, one stream after the other.
    pub norm_key: &'a [f32],
    pub norm_query: &'a [f32],
    pub norm_conv: &'a [f32],
    /// `kernel` weights for each value of each stream, the oldest token first.
    pub conv: &'a [f32],
    pub kernel: usize,
    /// Tokens from one that the convolution reads to the next.
    pub apart: usize,
}

pub struct DecoderLayer<'a> {
    pub mixer_entry: DecoderEntry<'a>,
    pub mixer: DecoderMixer<'a>,
    /// Scales of an RMS norm over what the mixer returns, before it is added to the text.
    pub attn_post_norm: Option<&'a [f32]>,
    pub ffn_entry: DecoderEntry<'a>,
    pub ffn: DecoderFfn<'a>,
    /// Optional always-on shared expert added to routed MoE outputs.
    pub shared: Option<DecoderShared<'a>>,
    /// Raw routed-expert weights and routing parameters for MoE layers.
    pub experts: Option<DecoderExperts<'a>>,
    /// The same for the feed-forward network or the experts.
    pub ffn_post_norm: Option<&'a [f32]>,
}

/// How a block of a layer reads the text and adds its output to it.
pub enum DecoderEntry<'a> {
    /// Scales of an RMS norm. The output is added to the text.
    Norm(&'a [f32]),
    Hyper(DecoderHyper<'a>),
}

/// The weights of a hyper-connection. A token has `Decoder::streams` vectors, which it mixes for the block: it norms each,
/// multiplies them by the sigmoid of the gates that `up` gives, and takes the mean.
pub struct DecoderHyper<'a> {
    /// Scales of the norms, one stream after the other.
    pub norm: &'a [f32],
    /// From all normed streams to a few values. `up` gets the SiLU of them, divided by the number of streams.
    pub down: Weight<'a>,
    pub up: Weight<'a>,
    /// From all normed streams to a weight for each: twice the sigmoid of it, divided by their number, multiplies the
    /// output of the block that the stream gets. The entry before the output matrix has none.
    pub inject: Option<Weight<'a>>,
}

/// The weights of a layer with full attention.
pub struct DecoderAttention<'a> {
    pub wq: Weight<'a>,
    pub wk: Weight<'a>,
    pub wv: Weight<'a>,
    pub wo: Weight<'a>,
    /// `wq` has twice the rows: for each head its query, then a gate for each value that the head gives. The sigmoid of
    /// the gate multiplies the value before `wo`.
    pub gated: bool,
    /// Which of `Decoder::views` the heads have.
    pub view: usize,
    /// Scales of an RMS norm over each query, before it is rotated.
    pub q_norm: Option<&'a [f32]>,
    /// The same for the keys.
    pub k_norm: Option<&'a [f32]>,
    /// Optional sparse-attention block indexer weights and parameters.
    pub index: Option<DecoderIndexer<'a>>,
}

/// Sparse-attention block indexer weights and hyperparameters (e.g. `Qwen4` full attention).
pub struct DecoderIndexer<'a> {
    pub heads: usize,
    pub dim: usize,
    pub block: usize,
    pub keep: usize,
    pub q: Weight<'a>,
    pub k: Weight<'a>,
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    pub turns: &'a [f32],
}

/// Always-on shared expert weights whose output is added to routed MoE experts.
pub struct DecoderShared<'a> {
    pub gate: Weight<'a>,
    pub up: Weight<'a>,
    pub down: Weight<'a>,
    /// Optional sigmoid gate vector applied to the shared expert output.
    pub gate_s: Option<&'a [f32]>,
}

/// Routed MoE expert weight slices and routing hyperparameters (supports mmap'd CPU experts and GPU caching).
pub struct DecoderExperts<'a> {
    pub router: Weight<'a>,
    pub gate: Weight<'a>,
    pub up: Weight<'a>,
    pub down: Weight<'a>,
    pub expert_rows: usize,
    pub expert_step: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub sigmoid: bool,
    pub bias: Option<&'a [f32]>,
    pub norm_w: bool,
    pub scale: f32,
    pub n_group: usize,
    pub group_used: usize,
}

/// How the heads of some layers see the text.
#[derive(Clone, Copy)]
pub struct DecoderView<'a> {
    /// How many tokens each token sees, with itself as the last of them. Without a number it sees all before it.
    pub window: Option<usize>,
    /// One for each pair of values that is rotated. The values of a head after these pairs stay as they are.
    pub inv_freq: &'a [f32],
    pub rope_mscale: f32,
}

/// What follows the first entry of a layer.
pub enum DecoderMixer<'a> {
    Attention(DecoderAttention<'a>),
    Linear(DecoderLinear<'a>),
}

/// What follows the second entry of a layer.
pub enum DecoderFfn<'a> {
    Dense {
        gate: Weight<'a>,
        up: Weight<'a>,
        down: Weight<'a>,
    },
    /// A mixture of experts, which the CPU computes from the computer's memory. The device hands the normalized
    /// activations to the `Experts` of `forward` and adds what they return.
    Experts,
}

/// Computes the experts of a layer. It gets the number of the layer and the normalized activations of some tokens, and
/// fills the last slice with the sum of the experts for each of them. After an error the device stops the batch.
pub type Experts<'a> = dyn FnMut(usize, &[f32], &mut [f32]) -> Result<(), String> + 'a;

/// Makes the queries of attention larger the further into a text they are, in steps of `length` positions. Mistral 3 does
/// that so that attention stays sharp over more tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QueryGrowth {
    pub length: usize,
    pub by: f32,
}

impl QueryGrowth {
    /// The factor on the query at `pos`, computed like llama.cpp.
    pub fn at(self, pos: usize) -> f32 {
        (((pos / self.length) as f64 + 1.0).ln() * self.by as f64 + 1.0) as f32
    }

    /// How many positions from `pos` on have the same factor.
    pub fn same(self, pos: usize) -> usize {
        self.length - pos % self.length
    }
}

/// Trailing MTP (multi-token prediction) draft layer (`blk.40` on `qwen4exp`).
pub struct MtpLayer<'a> {
    pub enorm: &'a [f32],
    pub hnorm: &'a [f32],
    pub eh_proj: Weight<'a>,
    pub hc_head: DecoderEntry<'a>,
    pub layer: DecoderLayer<'a>,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub experts: Option<DecoderExperts<'a>>,
}

/// A decoder like that of Llama: pre-norm, rotary positions, grouped-query attention over the whole context or a window
/// of it, or linear attention, and a gated feed-forward network or a mixture of them, without biases.
pub struct Decoder<'a> {
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_vocab: usize,
    pub eps: f32,
    pub attn_scale: f32,
    /// Bends the scores inside the attention towards plus and minus this with a tanh, unless it is 0.
    pub attn_softcap: f32,
    /// Never empty.
    pub views: Vec<DecoderView<'a>>,
    /// Pair `i` of `n` is made of the values `i` and `i + n`. Otherwise it is made of neighbours.
    pub halves: bool,
    pub query_growth: Option<QueryGrowth>,
    /// Vectors that a token has between the layers. More than one take hyper-connections in all layers and at the output,
    /// and all of them begin as the token's embedding.
    pub streams: usize,
    /// The gate of the feed-forward networks is GELU in its tanh form. Otherwise it is SiLU.
    pub gelu: bool,
    pub layers: Vec<DecoderLayer<'a>>,
    pub out_entry: DecoderEntry<'a>,
    pub out: Weight<'a>,
    /// Trailing MTP prediction layers excluded from `layers` (e.g. `blk.40` when `nextn_predict_layers = 1`).
    pub nextn_predict_layers: usize,
    /// Optional trailing MTP draft layer weights (e.g. `qwen4exp` `blk.40`).
    pub mtp: Option<Box<MtpLayer<'a>>>,
}

/// Why a model cannot run on a device, in plain words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadError {
    /// Another backend may run it.
    Unsupported(String),
    /// The device stopped working, and other work on it would fail or make things worse.
    Lost(String),
}

impl From<String> for LoadError {
    fn from(why: String) -> LoadError {
        LoadError::Unsupported(why)
    }
}

pub trait GraphDevice: Send + Sync {
    /// Copies the weights to the device.
    fn load(&self, dec: &Decoder) -> Result<Arc<dyn GraphModel>, LoadError>;
}

pub trait GraphModel: Send + Sync {
    /// The device and how the model runs on it, for example which kernels were chosen.
    fn name(&self) -> String;
    /// Allocates a cache for `n_ctx` positions.
    fn session(&self, n_ctx: usize) -> Result<Box<dyn GraphSession>, String>;
    /// Allocates a cache for `n_ctx` positions with an optional explicit `f16` KV cache override.
    /// When `None`, the backend keeps its own default or environment setting.
    fn session_with_f16_kv(&self, n_ctx: usize, _f16_kv: Option<bool>) -> Result<Box<dyn GraphSession>, String> {
        self.session(n_ctx)
    }

    /// Creates a session configured for `Q8_0` KV cache when supported by the backend.
    fn session_with_q8_kv(&self, n_ctx: usize) -> Result<Box<dyn GraphSession>, String> {
        self.session_with_f16_kv(n_ctx, None)
    }
    /// Runs each matrix kernel the card could use on the model's matrices and copies memory to the card, and returns the
    /// median time of each.
    fn measure_kernels(&self) -> Result<Vec<StepTime>, String>;
}

/// Work done by a session since it was opened.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GraphStats {
    pub submits: u64,
    pub dispatches: u64,
}

/// What a session measures with the device's clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Timing {
    #[default]
    Off,
    /// The time from the first step of a batch to its last, as `part::GPU`, and what the CPU does around it.
    Whole,
    /// Each step on its own. Steps that would overlap wait for each other, so the sum is longer than `Whole`.
    Each,
}

/// Where the time of one `Session::forward` goes with `Timing::Whole`, by the names in its `StepTime`s.
pub mod part {
    pub const EMBED: &str = "embeddings";
    /// Reading the rows of the n-gram table.
    pub const ROWS: &str = "n-gram rows";
    pub const INPUTS: &str = "positions";
    /// Until the first submit. The rest of a prompt is recorded while the GPU works.
    pub const RECORD: &str = "recording";
    /// From the submit call to the first step.
    pub const START: &str = "until the GPU starts";
    /// From the last step until the CPU knows.
    pub const END: &str = "after the GPU ends";
    /// Both, where the driver can't tell them apart.
    pub const AROUND: &str = "before and after the GPU's work";
    /// The CPU's work on the experts, and moving their inputs and results.
    pub const EXPERTS: &str = "experts on the CPU";
    pub const LOGITS: &str = "reading logits";
    pub const CHECK: &str = "checking logits";
    /// The only one that the device's clock measures.
    pub const GPU: &str = "GPU";
}

/// Milliseconds by name, and how often each was added.
#[derive(Default)]
pub struct Times {
    pub timing: Timing,
    last: Option<Instant>,
    sums: HashMap<String, (u64, f64)>,
}

impl Times {
    pub fn new(timing: Timing) -> Times {
        Times { timing, ..Times::default() }
    }

    pub fn add(&mut self, name: &str, ms: f64) {
        match self.sums.get_mut(name) {
            Some(t) => *t = (t.0 + 1, t.1 + ms),
            None => _ = self.sums.insert(name.into(), (1, ms)),
        }
    }

    /// With `Timing::Whole`, gives the time since the last call to `name`, or to nothing without a name.
    pub fn lap(&mut self, name: Option<&str>) {
        if self.timing == Timing::Whole {
            let now = Instant::now();
            if let (Some(name), Some(last)) = (name, self.last) {
                self.add(name, (now - last).as_secs_f64() * 1e3);
            }
            self.last = Some(now);
        }
    }

    /// Everything since the last call, longest first.
    pub fn take(&mut self) -> Vec<StepTime> {
        let mut v: Vec<_> = self.sums.drain().map(|(name, (count, ms))| StepTime { name, count, ms }).collect();
        v.sort_by(|a, b| b.ms.total_cmp(&a.ms));
        v
    }
}

/// Steps of one kind since the last look: what they are called, how many ran, and their milliseconds.
#[derive(Debug, Clone, PartialEq)]
pub struct StepTime {
    pub name: String,
    pub count: u64,
    pub ms: f64,
}

pub trait GraphSession: Send {
    /// Most tokens one `forward` call takes; with `all` it may take fewer.
    fn max_batch(&self, all: bool) -> usize;
    /// Where the embeddings of the next `n` tokens go, `n_embd` values each. It holds what was there before.
    fn input(&mut self, n: usize) -> &mut [f32];
    /// Where the rows of the n-gram table for the same tokens go, `n_embd` values each, if the model has a table.
    fn rows(&mut self, _n: usize) -> &mut [f32] {
        &mut []
    }
    /// Runs the `n` tokens in `input` at the positions from `pos` and appends the logits of the last
    /// token, or of every token with `all`, to `logits`. Cache rows from `pos` on are overwritten, so
    /// cutting a conversation short needs no call. The queries of all the tokens have the same factor by
    /// `QueryGrowth`. `experts` runs once for each layer that has them, in order.
    fn forward(&mut self, n: usize, pos: usize, all: bool, logits: &mut Vec<f32>, experts: &mut Experts) -> Result<(), String>;
    /// Like [`Self::forward`], additionally passing borrowed host-side [`DecoderExperts`] descriptors
    /// so hybrid MoE backends can partition hits/misses, overlap CPU cold experts with GPU hits,
    /// and asynchronously promote cold expert bundles without retaining borrowed lifetimes.
    fn forward_with_experts(
        &mut self,
        n: usize,
        pos: usize,
        all: bool,
        logits: &mut Vec<f32>,
        experts: &mut Experts,
        _host_experts: &[Option<DecoderExperts<'_>>],
    ) -> Result<(), String> {
        self.forward(n, pos, all, logits, experts)
    }
    /// The session holds `n` tokens now, those of the runs since the last call included. What linear attention remembers
    /// can't be cut like the cache: until this call, a `forward` at the old position starts from the old memory, as
    /// after a run that failed halfway.
    fn commit(&mut self, _n: usize) {}
    /// Keeps a copy of what linear attention remembers now.
    fn checkpoint(&mut self) -> Result<(), String> {
        Ok(())
    }
    /// Goes back to `n` tokens, or to the latest position before that it has a copy for, and returns the position.
    fn rewind(&mut self, n: usize) -> Result<usize, String> {
        Ok(n)
    }
    /// Returns true if this session has a loaded MTP draft layer ready to speculate.
    fn has_mtp(&self) -> bool {
        false
    }
    /// Runs one MTP draft step at `pos` using `tok_embd` (length `n_embd`) and the last trunk `h_nextn`
    /// (or previous chained draft `h_nextn` when `chain` is true), returning the argmax draft token.
    fn mtp_draft(&mut self, _pos: usize, _tok_embd: &[f32], _chain: bool) -> Result<Option<u32>, String> {
        Ok(None)
    }
    /// Enables saving per-token DeltaNet recurrent snapshots during the next `forward_with_experts(n > 1)`
    /// verify pass so rejected draft tokens roll back with zero recompute.
    fn mtp_set_verify_snaps(&mut self, _enabled: bool) {}
    /// Restores the DeltaNet recurrent state snapshot saved after verify token index `acc` (`0..K`).
    fn mtp_restore_snap(&mut self, _acc: usize) -> Result<(), String> {
        Ok(())
    }
    fn stats(&self) -> GraphStats;
    /// Measures from the next `forward` on, and forgets what was measured before.
    fn set_timing(&mut self, timing: Timing);
    /// What was measured since the last call, longest first.
    fn take_times(&mut self) -> Vec<StepTime>;
}
