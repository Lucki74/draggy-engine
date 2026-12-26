//! Full attention: the matrices of a layer, and the steps from its queries, keys and values to what the heads give.

use super::vk::{Slice, Use};
use super::{spread, Builder, Mat, Net, Packer};
use infer_core::graph::DecoderAttention;

/// Shared memory of attention for one token with float matrices: queries, two halves of the scores, staged keys
/// or values, results, and small change.
pub fn attention_bytes(head_dim: u32, staged: bool) -> u32 {
    16 * (head_dim / 4 + 2) * 8 + 64 * 6 * 8 + 64 * 6 * 16 + 64 * (if staged { head_dim } else { 16 } / 4 + 2) * 8 + 16 * 16 * 16 + 256
}

/// See `DecoderAttention`.
pub struct Attention {
    pub wq: Mat,
    pub wk: Mat,
    pub wv: Mat,
    pub wo: Mat,
    pub gated: bool,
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
        self.rope((from, apart), out, pos, heads, n, cache);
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
    fn rope(&mut self, (x, apart): (&Slice, usize), out: &Slice, pos: &Slice, heads: usize, n: usize, cache: bool) {
        let (hd, s, h, t) = (self.net.head_dim as u32, apart as u32, heads as u32, n as u32);
        let one = 1f32.to_bits();
        let mut p = vec![0, h * t, self.net.n_rot as u32, 0]; // rope_mode nrows n_dims n_offs
        p.extend([one, one, 0, self.net.rope_mscale.to_bits()]); // freq_scale freq_base ext_factor attn_factor
        p.extend([0, 0, one, 1]); // corr_dims, theta_scale (unused at 1), has_ff
        p.extend([0; 6]); // sections, is_imrope is_back
        p.push(if cache { h * hd } else { 0 }); // set_rows_stride
        p.extend([hd, h, t]); // ne00 ne01 ne02
        p.extend([s, s * h, s * h * t, hd, hd * h, hd * h * t]); // nb01 to nb03, nb11 to nb13
        p.extend([0; 4]); // offsets
        let bind = vec![
            (x.clone(), Use::Read),
            (pos.clone(), Use::Read),
            (self.net.rope_factors.clone(), Use::Read),
            (out.clone(), Use::Write),
            (pos.clone(), Use::Read),
        ];
        let k = &self.net.kernels;
        let rows = heads * n;
        let groups = [rows.min(32768) as u32, 1, rows.div_ceil(32768) as u32];
        self.push("rope", if cache { &k.rope_kv } else { &k.rope }, bind, p, groups);
    }

    /// Attention of the queries of `n` tokens over `n_kv` cache rows. The kernels multiply the queries by `scale`.
    pub fn attention(&mut self, heads: &Heads, (kc, vc): (&Slice, &Slice), pos: &Slice, n: usize, n_kv: usize, scale: f32) {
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
        p.extend([h, kv, kvh, 1, kvh, 1, t, 1, 1]); // neq2 n_kv_cache nek2 nek3 nev2 nev3 nem1 nem2 nem3
        p.extend([h * hd, hd * 4, h * hd * t * 4]); // nb01 nb02 nb03
        p.extend([kvh * hd, hd * 2, kvh * hd * 2]); // nb11 nb12 nb13
        p.extend([kvh * hd, hd * 2, kvh * hd * 2]); // nb21 nb22 nb23
        p.extend([scale.to_bits(), 0, 0, h, one, one]); // scale max_bias logit_softcap, ALiBi
        p.extend([per_wg, split_kv, k_num]); // gqa_ratio split_kv k_num
        let out = if k_num > 1 { &splits } else { &attn };
        let mut bind = vec![(q.clone(), Use::Read), (kc.clone(), Use::Read), (vc.clone(), Use::Read), (pos.clone(), Use::Read)];
        bind.extend([(q.clone(), Use::Read), (out.clone(), Use::Write)]);
        bind.extend((6..10).map(|_| (q.clone(), Use::Read)));
        let k = &net.kernels;
        // Each query meets every key and every value.
        let work = 2 * n as u64 * n_kv as u64 * (net.n_head * net.head_dim) as u64;
        if n > 1 {
            self.push("attention", &k.attention, bind, p, [t.div_ceil(k.attention_rows as u32), h, 1]);
            self.steps.last_mut().expect("just pushed").work = work;
            return;
        }
        self.push("attention", &k.attention_one, bind, p, [k_num, kvh, 1]);
        self.steps.last_mut().expect("just pushed").work = work;
        if k_num > 1 {
            let bind = vec![(splits, Use::Read), (q, Use::Read), (attn, Use::Write)];
            self.push("attention sum", &k.attention_reduce, bind, vec![hd, h, 1, 1, k_num, 0], [h, hd.div_ceil(64), 1]);
        }
    }
}
