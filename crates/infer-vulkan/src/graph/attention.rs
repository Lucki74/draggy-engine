//! Full attention: the matrices of a layer, and the steps from its queries, keys and values to what the heads give.

use super::vk::{Pipeline, Slice, Traits, Use};
use super::{spread, Builder, Make, Mat, Net, Packer};
use infer_core::graph::{DecoderAttention, DecoderView};
use std::sync::Arc;

/// Shared memory of attention for one token with float matrices: queries, two halves of the scores, staged keys
/// or values, results, and small change.
pub fn attention_bytes(head_dim: u32, staged: bool) -> u32 {
    16 * (head_dim / 4 + 2) * 8 + 64 * 6 * 8 + 64 * 6 * 16 + 64 * (if staged { head_dim } else { 16 } / 4 + 2) * 8 + 16 * 16 * 16 + 256
}

/// See `DecoderView`.
pub struct View {
    /// How many tokens each token sees, or 0 for all before it.
    pub window: u32,
    /// Inverse of the rotary frequencies, the form the rope kernel divides by. A pair that stays as it is has the largest
    /// number, as kernels need not know infinity.
    rope_factors: Slice,
    /// How many values of a head are rotated.
    n_rot: usize,
    rope_mscale: f32,
}

impl View {
    pub fn load(p: &mut Packer, v: &DecoderView) -> Result<View, String> {
        Ok(View {
            // The kernels add positions to it.
            window: v.window.map_or(0, |n| n.min(1 << 30) as u32),
            rope_factors: p.floats(&v.inv_freq.iter().map(|f| (1.0 / f).min(f32::MAX)).collect::<Vec<_>>())?,
            n_rot: 2 * v.inv_freq.len(),
            rope_mscale: v.rope_mscale,
        })
    }
}

/// The kernels for one view.
pub struct Kernels {
    /// For one token.
    one: Arc<Pipeline>,
    many: Arc<Pipeline>,
    /// Tokens per workgroup of `many`.
    rows: usize,
}

impl Kernels {
    /// Kernels for heads of `head_dim`, of which `share` use the same keys, with a soft cap on the scores if `capped`.
    pub fn new(t: &Traits, head_dim: u32, share: u32, capped: bool, view: &DecoderView, make: &Make) -> Result<Kernels, String> {
        // Row block, column block, head sizes, subgroup layout and flags of ggml's flash attention, then whether there is a window.
        // Flag 2 is the mask, 4 the soft cap, 64 the row-owning variant and 1024 interleaved splits.
        let (sub, staged, cap) = (t.subgroup, !t.direct_reads as u32, if capped { 4 } else { 0 });
        let heads = |size, rows, cols, split, flags: u32| {
            [
                size,
                rows,
                cols,
                head_dim,
                head_dim,
                0,
                8,
                split,
                sub,
                staged,
                flags | cap,
                0,
                1,
                1,
                2,
                2,
                0,
                1,
                16,
                view.window.is_some() as u32,
            ]
        };
        if !t.float_matrix {
            let one = make(spv!("attention_plain"), 10, 32, sub, &heads(128, share.next_multiple_of(4), 32, 1, 2))?;
            return Ok(Kernels { one, many: make(spv!("attention_plain"), 10, 32, sub, &heads(128, 8, 32, 1, 2))?, rows: 8 });
        }
        let one = make(spv!("attention_one"), 10, 32, sub, &heads(sub * 4, 16, 64, 4, 2 | 1024))?;
        let (spv, rows, consts) = if t.wide_attention {
            (spv!("attention"), 64, heads(sub * 4, 64, 32, 4, 2 | 64 | 1024))
        } else {
            (spv!("attention_one"), 16, heads(sub * 4, 16, 64, 4, 2))
        };
        Ok(Kernels { one, many: make(spv, 10, 32, sub, &consts)?, rows })
    }
}

/// See `DecoderAttention`.
pub struct Attention {
    pub wq: Mat,
    pub wk: Mat,
    pub wv: Mat,
    pub wo: Mat,
    pub gated: bool,
    /// Which of `Net::views` the heads have.
    pub view: usize,
    pub q_norm: Option<Slice>,
    pub k_norm: Option<Slice>,
}

impl Attention {
    pub fn load<'a>(p: &mut Packer<'a>, a: &DecoderAttention<'a>) -> Result<Attention, String> {
        Ok(Attention {
            wq: p.mat(&a.wq)?,
            wk: p.mat(&a.wk)?,
            wv: p.mat(&a.wv)?,
            wo: p.mat(&a.wo)?,
            gated: a.gated,
            view: a.view,
            q_norm: a.q_norm.map(|v| p.floats(v)).transpose()?,
            k_norm: a.k_norm.map(|v| p.floats(v)).transpose()?,
        })
    }
}

/// The queries of attention, its result, and room for the parts of one token.
#[derive(Clone)]
pub struct Heads {
    pub q: Slice,
    pub out: Slice,
    pub splits: Slice,
}

impl Net {
    /// Splits of the cache one query token is spread over, and the rows in each. Two workgroups
    /// per compute unit is what llama.cpp aims for.
    pub fn split(&self, n_kv: usize) -> (usize, usize) {
        let splits = (self.gpu.traits.cores as usize * 2 / self.n_head_kv).max(1);
        let rows = (n_kv / splits).max(1).next_multiple_of(64);
        (n_kv.div_ceil(rows), rows)
    }
}

impl Builder<'_> {
    /// Norms the `heads` queries or keys of `n` tokens in `x`, if there are scales for that, and rotates them. With gates
    /// they come from `asked`, where a gate follows each of them, and only pass through `x`.
    #[allow(clippy::too_many_arguments)]
    pub fn turned(
        &mut self,
        asked: Option<&Slice>,
        norm: Option<&Slice>,
        view: &View,
        x: &Slice,
        out: &Slice,
        pos: &Slice,
        heads: usize,
        n: usize,
        cache: bool,
    ) {
        let hd = self.net.head_dim;
        let (mut from, mut apart) = asked.map_or((x, hd), |asked| (asked, 2 * hd));
        if let Some(w) = norm {
            self.head_norm((from, apart), w, x, heads, n);
            (from, apart) = (x, hd);
        }
        self.rope(view, (from, apart), out, pos, heads, n, cache);
    }

    /// Norms each of the `heads` heads of `n` tokens, which start `apart` values after each other.
    fn head_norm(&mut self, (x, apart): (&Slice, usize), w: &Slice, out: &Slice, heads: usize, n: usize) {
        let (hd, s, h, t) = (self.net.head_dim as u32, apart as u32, heads as u32, n as u32);
        let mut p = vec![hd * h * t];
        p.extend([hd, h, t, 1, 1, s, s * h, s * h * t]); // src0: ne00 to ne03, nb00 to nb03
        p.extend([hd, 1, 1, 1, 1, hd, hd, hd]); // src1, one row for all heads
        p.extend([hd, h, t, 1, 1, hd, hd * h, hd * h * t]); // dst
        p.extend([0, self.net.eps.to_bits(), 0, 0]); // misalign_offsets, param1 to param3
        let bind = vec![(x.clone(), Use::Read), (w.clone(), Use::Read), (out.clone(), Use::Write)];
        let pipe = self.net.kernels.head_norm.as_ref().expect("made for models with normed heads");
        self.push("norm of heads", pipe, bind, p, [h, t, 1]);
    }

    /// Multiplies what attention gives for `n` tokens by the gates in `asked`.
    pub fn attention_gate(&mut self, asked: &Slice, heads: &Slice, n: usize) {
        let count = n * self.net.n_head * self.net.head_dim;
        let bind = vec![(asked.clone(), Use::Read), (heads.clone(), Use::Write)];
        let pipe = self.net.kernels.attention_gate.as_ref().expect("made for models with gated heads");
        self.push("attention gate", pipe, bind, vec![count as u32], spread(count.div_ceil(256)));
    }

    /// Rotates the `heads` heads of `n` tokens, which start `apart` values after each other. With `cache` they go to the
    /// cache rows given by `pos`.
    #[allow(clippy::too_many_arguments)]
    fn rope(&mut self, view: &View, (x, apart): (&Slice, usize), out: &Slice, pos: &Slice, heads: usize, n: usize, cache: bool) {
        let (hd, s, h, t) = (self.net.head_dim as u32, apart as u32, heads as u32, n as u32);
        let one = 1f32.to_bits();
        let mut p = vec![0, h * t, view.n_rot as u32, 0]; // rope_mode nrows n_dims n_offs
        p.extend([one, one, 0, view.rope_mscale.to_bits()]); // freq_scale freq_base ext_factor attn_factor
        p.extend([0, 0, one, 1]); // corr_dims, theta_scale (unused at 1), has_ff
        p.extend([0; 6]); // sections, is_imrope is_back
        p.push(if cache { h * hd } else { 0 }); // set_rows_stride
        p.extend([hd, h, t]); // ne00 ne01 ne02
        p.extend([s, s * h, s * h * t, hd, hd * h, hd * h * t]); // nb01 to nb03, nb11 to nb13
        p.extend([0; 4]); // offsets
        let bind = vec![
            (x.clone(), Use::Read),
            (pos.clone(), Use::Read),
            (view.rope_factors.clone(), Use::Read),
            (out.clone(), Use::Write),
            (pos.clone(), Use::Read),
        ];
        let k = &self.net.kernels;
        let rows = heads * n;
        let groups = [rows.min(32768) as u32, 1, rows.div_ceil(32768) as u32];
        self.push("rope", if cache { &k.rope_kv } else { &k.rope }, bind, p, groups);
    }

    /// Attention of the queries of `n` tokens over `n_kv` cache rows. Each token sees the last `window` rows up to its own,
    /// or all of them if `window` is 0. `view` is a number in `Net::views`. The kernels multiply the queries by `scale`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &mut self,
        view: usize,
        window: u32,
        heads: &Heads,
        (kc, vc): (&Slice, &Slice),
        pos: &Slice,
        n: usize,
        n_kv: usize,
        scale: f32,
    ) {
        let net = self.net;
        let (hd, h, kvh, t, kv) = (net.head_dim as u32, net.n_head as u32, net.n_head_kv as u32, n as u32, n_kv as u32);
        let Heads { q, out: attn, splits } = heads.clone();
        let (one, share) = (1f32.to_bits(), h / kvh);
        // One token computes the heads that share keys together, split over the cache rows. More
        // tokens go head by head in tiles of `attention_rows`.
        let (rows, per_wg, k_num, split_kv) = match n {
            1 => {
                let (k, rows) = net.split(n_kv);
                (share, share, k as u32, rows as u32)
            }
            _ => (t, 1, 1, kv),
        };
        let mut p = vec![rows, kv, h, t, 1]; // N KV ne1 ne2 ne3
        p.extend([h, window, kvh, 1, kvh, 1, t, 1, 1]); // neq2 window nek2 nek3 nev2 nev3 nem1 nem2 nem3
        p.extend([h * hd, hd * 4, h * hd * t * 4]); // nb01 nb02 nb03
        p.extend([kvh * hd, hd * 2, kvh * hd * 2]); // nb11 nb12 nb13
        p.extend([kvh * hd, hd * 2, kvh * hd * 2]); // nb21 nb22 nb23
        let cap = net.attn_softcap;
        let scale = if cap == 0.0 { scale } else { scale / cap };
        p.extend([scale.to_bits(), 0, cap.to_bits(), h, one, one]); // scale max_bias logit_softcap, ALiBi
        p.extend([per_wg, split_kv, k_num]); // gqa_ratio split_kv k_num
        let out = if k_num > 1 { &splits } else { &attn };
        let mut bind = vec![(q.clone(), Use::Read), (kc.clone(), Use::Read), (vc.clone(), Use::Read), (pos.clone(), Use::Read)];
        bind.extend([(q.clone(), Use::Read), (out.clone(), Use::Write)]);
        bind.extend((6..10).map(|_| (q.clone(), Use::Read)));
        let k = &net.kernels.attention[view];
        // Each query meets every key and every value that it sees.
        let seen = if window == 0 { n_kv } else { n_kv.min(window as usize) };
        let work = 2 * n as u64 * seen as u64 * (net.n_head * net.head_dim) as u64;
        if n > 1 {
            self.push("attention", &k.many, bind, p, [t.div_ceil(k.rows as u32), h, 1]);
            self.steps.last_mut().expect("just pushed").work = work;
            return;
        }
        self.push("attention", &k.one, bind, p, [k_num, kvh, 1]);
        self.steps.last_mut().expect("just pushed").work = work;
        if k_num > 1 {
            let bind = vec![(splits, Use::Read), (q, Use::Read), (attn, Use::Write)];
            self.push("attention sum", &net.kernels.attention_reduce, bind, vec![hd, h, 1, 1, k_num, 0], [h, hd.div_ceil(64), 1]);
        }
    }
}
