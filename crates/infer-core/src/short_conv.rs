//! The short convolution that most layers of LFM3 have in place of attention: a token gets a weighted sum of itself and
//! the few tokens before it, value by value, between two gates computed from the text.
//!
//! Follows llama.cpp at commit 4ad6576f7e67ee72ca812e6619a0333302aafc8f (`build_lfm_shortconv` in
//! src/models/lfm-base.cpp).
//! MIT License, Copyright (c) 2023-2026 The ggml authors. The license text is in NOTICE.

use crate::error::Result;
use crate::memory::{Sizes, State};
use crate::model::{Job, Mat, Src, Worker};

/// The weights of one layer.
pub(crate) struct ShortConv {
    /// Computes a gate on the input, a gate on the output and the values, each as long as an embedding.
    into: Mat,
    /// A row of weights for each token that the convolution looks at, the oldest first.
    kernel: Vec<f32>,
    out: Mat,
}

impl ShortConv {
    /// Loads layer `i`, which looks at `reach` tokens. `place` puts a matrix where its products are computed.
    pub fn load(src: &Src, i: usize, reach: usize, n_embd: usize, place: impl Fn(Mat) -> Mat) -> Result<ShortConv> {
        let name = |s: &str| format!("blk.{i}.shortconv.{s}.weight");
        // The file has the weights of one value next to each other.
        let by_value = src.f32_tensor(&name("conv"), reach * n_embd)?;
        Ok(ShortConv {
            into: place(src.mat(&name("in_proj"), n_embd, 3 * n_embd)?),
            kernel: (0..reach).flat_map(|token| by_value.iter().skip(token).step_by(reach)).copied().collect(),
            out: place(src.mat(&name("out_proj"), n_embd, n_embd)?),
        })
    }

    pub fn keeps(&self) -> Sizes {
        Sizes { conv: self.kernel.len() - self.out.cols, ..Sizes::default() }
    }

    /// Runs the tokens of `x` after those in the memory `before`, which leaves `after`, and writes the output of each to
    /// `out`.
    pub fn forward(&self, w: &mut Worker, x: &[f32], before: &State, after: &mut State, out: &mut [f32]) {
        let d = self.out.cols;
        let mut parts = vec![0f32; 3 * x.len()];
        w.mul(vec![Job { mat: &self.into, x, out: &mut parts }]);

        let kept = before.conv.len();
        let mut rows = vec![0f32; kept + x.len()];
        rows[..kept].copy_from_slice(&before.conv);
        w.tokens(&mut rows[kept..], d, |_, t, row| {
            let (opens, values) = (&parts[3 * t * d..][..d], &parts[(3 * t + 2) * d..][..d]);
            row.iter_mut().zip(opens).zip(values).for_each(|((r, o), v)| *r = o * v);
        });
        after.conv.copy_from_slice(&rows[x.len()..]);

        let mut mixed = vec![0f32; x.len()];
        w.tokens(&mut mixed, d, |_, t, row| {
            for (weights, input) in self.kernel.chunks_exact(d).zip(rows[t * d..].chunks_exact(d)) {
                row.iter_mut().zip(weights).zip(input).for_each(|((r, w), v)| *r += w * v);
            }
            row.iter_mut().zip(&parts[(3 * t + 1) * d..]).for_each(|(r, opens)| *r *= opens);
        });
        w.mul(vec![Job { mat: &self.out, x: &mixed, out }]);
    }
}
