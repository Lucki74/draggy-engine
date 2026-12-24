//! A gate on the output of an attention layer: each value is multiplied by the sigmoid of a product with what the layer
//! read, before the output matrix mixes the heads.
//!
//! The types differ in where the rows of the gate are and in how much one of them covers. Follows llama.cpp at commit
//! 4ad6576f7e67ee72ca812e6619a0333302aafc8f (`wqkv_gate` in src/models/minicpm5-moe.cpp, src/models/muse-glimmer.cpp
//! and src/models/lfm3.cpp).
//! MIT License, Copyright (c) 2023-2026 The ggml authors. The license text is in NOTICE.

use crate::delta_net::sigmoid;
use crate::model::{Mat, Worker};

pub(crate) enum Gate {
    /// The query matrix has a second set of rows for each head. Qwen 3.5 and Qwen4 do this.
    InQuery,
    /// A matrix of its own, with a row for each value of the heads (MiniCPM5, Muse Glimmer) or for each head (LFM3).
    Own(Mat),
}

/// Leaves only the queries in `q`, which holds a query and a gate for each head of `hd` values, and returns the gates.
pub(crate) fn take_gates(q: &mut Vec<f32>, hd: usize) -> Vec<f32> {
    let (mut queries, mut gates) = (Vec::with_capacity(q.len() / 2), Vec::with_capacity(q.len() / 2));
    for head in q.chunks_exact(2 * hd) {
        queries.extend_from_slice(&head[..hd]);
        gates.extend_from_slice(&head[hd..]);
    }
    *q = queries;
    gates
}

/// Multiplies the heads in `attn`, `dim` values per token, by their gates. A token has as many gates as values, or fewer
/// that each cover the same number of neighbours.
pub(crate) fn apply(w: &Worker, attn: &mut [f32], dim: usize, gates: &[f32]) {
    let per_token = gates.len() / (attn.len() / dim);
    let covers = dim / per_token;
    w.tokens(attn, dim, |_, t, row| {
        for (values, gate) in row.chunks_exact_mut(covers).zip(&gates[t * per_token..]) {
            let open = sigmoid(*gate);
            values.iter_mut().for_each(|v| *v *= open);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gate_covers_one_value_or_a_whole_head() {
        // Two tokens with two heads of two values. A gate of 0 halves, and one of 100 lets everything through.
        let attn = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let run = |gates: &[f32]| {
            let mut out = attn;
            apply(&Worker::new(), &mut out, 4, gates);
            out
        };
        let o = 100.0;
        assert_eq!(run(&[0.0, o, o, 0.0]), [0.5, 1.0, 3.0, 4.0, 5.0, 6.0, 3.5, 4.0]);
        assert_eq!(run(&[0.0, o, o, 0.0, o, o, o, 0.0]), [0.5, 2.0, 3.0, 2.0, 5.0, 6.0, 7.0, 4.0]);
    }

    #[test]
    fn gates_in_the_query_rows_are_split_off() {
        let mut q = vec![1.0, 2.0, -1.0, -2.0, 3.0, 4.0, -3.0, -4.0];
        assert_eq!(take_gates(&mut q, 2), [-1.0, -2.0, -3.0, -4.0]);
        assert_eq!(q, [1.0, 2.0, 3.0, 4.0]);
    }
}
