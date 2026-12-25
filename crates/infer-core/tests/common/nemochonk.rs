//! Small models of NemoChonk with made-up weights.

use super::decoder::cut_numbers;
use super::{model, split, Gguf, Meta, Rng, Tensor};

pub const EMBD: usize = 64;
const HEADS: usize = 4;
const HEAD_DIM: usize = 32;
/// Queries and keys of the linear attention have 128 values, and values have 64. Other lengths don't exist.
const KEY: usize = 128;
const VALUE: usize = 64;
const EXPERTS: usize = 7;
const LATENT: usize = 32;
const INDEX_HEADS: usize = 2;
const INDEX_DIM: usize = 16;
/// Tokens that the index of `nemochonk_index` picks.
pub const PICKED: usize = 40;

/// What a layer has.
#[derive(Clone, Copy)]
struct Kind {
    linear: bool,
    /// Length of the feed-forward block, or 0.
    dense: usize,
    /// Length inside an expert, or 0.
    expert: usize,
    used: usize,
}

const fn kind(linear: bool, dense: usize, expert: usize, used: usize) -> Kind {
    Kind { linear, dense, expert, used }
}

/// All kinds of layers, at the end one that guesses ahead, and a limit on how fast the memory fades.
pub fn nemochonk() -> Gguf {
    let layers = [
        kind(true, 96, 0, 1),
        kind(true, 0, 0, 1),
        kind(false, 0, 40, 3),
        kind(true, 0, 64, 2),
        kind(false, 0, 0, 1),
        kind(true, 96, 0, 1),
        kind(false, 0, 40, 2),
    ];
    let mut g = build(&layers, 1, 2, "score", 100);
    g.set("nemochonk.ssm.decay_min", Meta::F32(-0.3));
    g.set("nemochonk.expert_weights_norm", Meta::Bool(true));
    g.set("nemochonk.expert_weights_scale", Meta::F32(3.16));
    let all = |f: &dyn Fn(&Kind) -> usize| Meta::I32s(layers.iter().map(|l| f(l) as i32).collect());
    g.set("nemochonk.feed_forward_length", all(&|l| l.dense));
    g.set("nemochonk.expert_feed_forward_length", all(&|l| l.expert));
    g.set("nemochonk.expert_used_count", all(&|l| l.used));
    g
}

/// The first of these with an index that picks 40 tokens. Many of them fit equally badly, so which of those are picked
/// shows in the answers.
pub fn nemochonk_index() -> Gguf {
    let mut g = nemochonk();
    g.set("nemochonk.attention.indexer.top_k", Meta::U32(PICKED as u32));
    // Large enough to notice where it goes.
    g.set("nemochonk.attention.layer_norm_epsilon", Meta::F32(0.5));
    g
}

/// The other choice wherever there is one, and the same sizes in all layers.
pub fn nemochonk_plain() -> Gguf {
    nemochonk_of(&[true, false, true])
}

/// Like `nemochonk_plain` with other layers, `true` for linear attention.
pub fn nemochonk_of(layers: &[bool]) -> Gguf {
    let layers: Vec<_> = layers.iter().map(|linear| kind(*linear, 0, 48, 2)).collect();
    let mut g = build(&layers, 0, 1, "logit", 300);
    g.set("nemochonk.expert_weights_norm", Meta::Bool(false));
    g.set("nemochonk.expert_weights_scale", Meta::F32(1.0));
    g.set("nemochonk.feed_forward_length", Meta::U32(0));
    g.set("nemochonk.expert_feed_forward_length", Meta::U32(48));
    g.set("nemochonk.expert_used_count", Meta::U32(2));
    g
}

/// The last `ahead` layers guess tokens further ahead.
fn build(layers: &[Kind], ahead: usize, linear_heads: usize, bias: &str, top_k: usize) -> Gguf {
    let mut g = Gguf { meta: model(&split()).meta, ..Gguf::default() };
    g.meta.retain(|(k, _)| k.starts_with("tokenizer."));
    cut_numbers(&mut g);
    let vocab = g.meta.iter().find_map(|(_, v)| if let Meta::Strs(t) = v { Some(t.len()) } else { None }).unwrap();
    g.set("general.architecture", Meta::Str("nemochonk".into()));
    g.set("general.name", Meta::Str("tiny".into()));
    for (k, v) in [
        ("embedding_length", EMBD),
        ("block_count", layers.len()),
        ("nextn_predict_layers", ahead),
        ("context_length", 4096),
        ("attention.head_count", HEADS),
        ("attention.key_length", HEAD_DIM),
        ("attention.value_length", HEAD_DIM),
        ("attention.indexer.head_count", INDEX_HEADS),
        ("attention.indexer.key_length", INDEX_DIM),
        ("attention.indexer.top_k", top_k),
        ("expert_count", EXPERTS),
        ("expert_shared_count", 1),
        ("expert_gating_func", 2),
        ("moe_latent_size", LATENT),
        ("hyper_connection.count", 3),
        ("ssm.conv_kernel", 4),
        ("ssm.group_count", linear_heads),
        ("ssm.time_step_rank", linear_heads),
        ("ssm.state_size", KEY),
        ("ssm.inner_size", VALUE * linear_heads),
    ] {
        g.set(&format!("nemochonk.{k}"), Meta::U32(v as u32));
    }
    g.set("nemochonk.attention.head_count_kv", Meta::I32s(layers.iter().map(|l| !l.linear as i32).collect()));
    g.set("nemochonk.router_bias_space", Meta::Str(bias.into()));
    // Large enough to notice where it goes.
    g.set("nemochonk.attention.layer_norm_rms_epsilon", Meta::F32(0.01));
    g.set("nemochonk.attention.layer_norm_epsilon", Meta::F32(1e-6));

    let mut rng = Rng(0x0bad_cafe_1234_5678);
    // Outputs of a matrix are about as large as its inputs times `gain`.
    let mut matrix = |name: String, dims: &[usize], gain: f32| {
        let data = (0..dims.iter().product()).map(|_| rng.bell() * gain / (dims[0] as f32).sqrt()).collect();
        g.tensors.push(Tensor { name, dims: dims.to_vec(), data });
    };
    matrix("token_embd.weight".into(), &[EMBD, vocab], 8.0);
    matrix("output.weight".into(), &[EMBD, vocab], 4.0);
    let (keys, values) = (KEY * linear_heads, VALUE * linear_heads);
    for (i, l) in layers.iter().enumerate() {
        let mut add = |name: &str, dims: &[usize], gain| matrix(format!("blk.{i}.{name}.weight"), dims, gain);
        if l.linear {
            add("attn_q", &[EMBD, keys], 1.0);
            add("attn_k", &[EMBD, 3 * keys], 1.0);
            add("attn_v", &[EMBD, 3 * values], 1.5);
            add("attn_gate", &[EMBD, values], 1.5);
            add("attn_output", &[values, EMBD], 1.0);
            add("ssm_alpha", &[EMBD, linear_heads], 1.0);
            add("ssm_beta", &[EMBD, 3 * linear_heads], 1.5);
        } else {
            add("attn_q", &[EMBD, HEADS * HEAD_DIM], 1.5);
            add("attn_k", &[EMBD, HEAD_DIM], 1.5);
            add("attn_v", &[EMBD, HEAD_DIM], 1.0);
            add("attn_output", &[HEADS * HEAD_DIM, EMBD], 1.5);
            add("indexer.attn_q_b", &[EMBD, INDEX_HEADS * INDEX_DIM], 1.0);
            add("indexer.attn_k", &[EMBD, INDEX_DIM], 1.0);
            add("indexer.proj", &[EMBD, INDEX_HEADS], 1.0);
        }
        // Some of the values inside have to come near 16, where they are held back, and are squared then.
        if l.expert > 0 {
            add("ffn_gate_inp", &[EMBD, EXPERTS], 1.5);
            add("ffn_latent_down", &[EMBD, LATENT], 2.0);
            add("ffn_latent_up", &[LATENT, EMBD], 1.0);
            add("ffn_up_exps", &[LATENT, l.expert, EXPERTS], 4.0);
            // So small that the norm after the experts doesn't hide a common factor on their weights.
            add("ffn_down_exps", &[l.expert, LATENT, EXPERTS], 0.001);
            add("ffn_up_shexp", &[EMBD, l.expert], 8.0);
            add("ffn_down_shexp", &[l.expert, EMBD], 0.02);
        } else if l.dense > 0 {
            add("ffn_up", &[EMBD, l.dense], 8.0);
            add("ffn_down", &[l.dense, EMBD], 0.02);
        }
        if i + ahead >= layers.len() {
            add("nextn.eh_proj", &[2 * EMBD, EMBD], 1.0);
        }
    }

    let mut vector = |name: String, dims: &[usize], middle: f32, reach: f32| {
        let data = (0..dims.iter().product()).map(|_| middle + reach * rng.even()).collect();
        g.tensors.push(Tensor { name, dims: dims.to_vec(), data });
    };
    vector("output_norm.weight".into(), &[EMBD], 1.0, 0.3);
    vector("hc_head_read.weight".into(), &[3], 0.4, 0.4);
    for (i, l) in layers.iter().enumerate() {
        let guesses = i + ahead >= layers.len();
        let mut add = |name: &str, dims: &[usize], middle, reach| vector(format!("blk.{i}.{name}"), dims, middle, reach);
        add("attn_norm.weight", &[EMBD], 1.0, 0.3);
        if l.linear {
            add("ssm_conv1d.weight", &[4, keys + 3 * (keys + values)], 0.3, 0.6);
            add("ssm_a.weight", &[linear_heads], -0.4, 0.3);
            add("ssm_dt.bias", &[linear_heads], -0.5, 0.5);
            add("ssm_norm.weight", &[values], 1.0, 0.3);
        } else {
            add("indexer.q_norm.weight", &[EMBD], 1.0, 0.3);
            add("indexer.q_norm.bias", &[EMBD], 0.0, 0.3);
            add("indexer.k_norm.weight", &[INDEX_DIM], 1.0, 0.3);
            add("indexer.k_norm.bias", &[INDEX_DIM], 0.0, 0.3);
        }
        let ffn = l.dense + l.expert > 0;
        for (block, there) in [("attn", !guesses), ("ffn", !guesses && ffn)] {
            if there {
                add(&format!("hc_{block}_read.weight"), &[3], 0.4, 0.4);
                add(&format!("hc_{block}_write.weight"), &[3], 0.6, 0.4);
                add(&format!("hc_{block}_mix.weight"), &[3, 3], 0.3, 0.5);
            }
        }
        if ffn {
            add("ffn_norm.weight", &[EMBD], 1.0, 0.3);
        }
        if l.expert > 0 {
            if !guesses {
                add("hc_moe_read.weight", &[3], 0.4, 0.4);
            }
            add("ffn_pre_exp_norm.weight", &[EMBD], 1.0, 0.3);
            add("ffn_routed_norm.weight", &[LATENT], 1.0, 0.3);
            add("exp_probs_b.bias", &[EXPERTS], 0.0, 0.5);
        }
        if guesses {
            for name in ["enorm", "hnorm", "shared_head_norm"] {
                add(&format!("nextn.{name}.weight"), &[EMBD], 1.0, 0.3);
            }
        }
    }
    g
}
