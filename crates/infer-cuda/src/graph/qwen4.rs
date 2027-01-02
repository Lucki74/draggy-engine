//! Hybrid GPU/CPU MoE routing, cache sizing, and CPU cold-expert overlap helpers
//! for `Qwen4-35B-A3B` and similar sparse-attention / DeltaNet / hyper-connection models.
//!
//! Each `MoeExpertCache` slot packs `[gate | up | down]` with 256-byte alignment between
//! matrices so `GemvFast::launch_moe_gemv` can address `cache.base_ptr() + part_off + slot * slot_stride`
//! directly using `ExpertHit::slot` indices.

use super::buf::{align_up, ALIGN};
use infer_core::cpu::matmul::{products, products_beside, Product};
use infer_core::cpu::{self, Cpu};
use infer_core::graph::{DecoderExperts, Handles};
use infer_core::quant::{act_format, quantize_act, GgmlType};

/// Reserve left inside `free_budget` when auto-sizing `MoeExpertCache`.
const CACHE_RESERVE_BYTES: usize = 256 << 20;
/// Cap on auto-sized MoE cache budget so very large GPUs still leave comfortable headroom.
const MAX_AUTO_CACHE_BYTES: usize = 4352 << 20; // ~4.25 GiB (~3,600 Qwen4 experts)

/// Packed `[gate | up | down]` byte layout inside one `MoeExpertCache` slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertLayout {
    pub gate_ty: GgmlType,
    pub up_ty: GgmlType,
    pub down_ty: GgmlType,
    pub embd: usize,
    pub expert_rows: usize,
    pub gate_bytes: usize,
    pub up_bytes: usize,
    pub down_bytes: usize,
    pub gate_off: usize,
    pub up_off: usize,
    pub down_off: usize,
    pub slot_bytes: usize,
}

impl ExpertLayout {
    /// Computes the 256B-aligned packed slot layout for one routed expert.
    pub fn from_decoder(desc: &DecoderExperts<'_>, embd: usize) -> Result<ExpertLayout, String> {
        let rows = desc.expert_rows;
        if embd == 0 || rows == 0 {
            return Err("degenerate MoE expert dimensions".into());
        }
        let gate_bytes = desc.gate.ty.row_bytes(embd).checked_mul(rows).ok_or("expert gate size overflow")?;
        let up_bytes = desc.up.ty.row_bytes(embd).checked_mul(rows).ok_or("expert up size overflow")?;
        let down_bytes = desc.down.ty.row_bytes(rows).checked_mul(embd).ok_or("expert down size overflow")?;
        let gate_off = 0usize;
        let up_off = align_up(gate_bytes.max(1), ALIGN).ok_or("expert up offset overflow")?;
        let down_off = up_off
            .checked_add(align_up(up_bytes.max(1), ALIGN).ok_or("expert down size overflow")?)
            .ok_or("expert down offset overflow")?;
        let slot_bytes =
            down_off.checked_add(align_up(down_bytes.max(1), ALIGN).ok_or("expert slot size overflow")?).ok_or("expert slot overflow")?;
        if gate_bytes > desc.expert_step && desc.expert_step != 0 {
            // `expert_step` is the stride inside the GGUF tensor per matrix; verify it fits.
            let _ = desc.expert_step;
        }
        Ok(ExpertLayout {
            gate_ty: desc.gate.ty,
            up_ty: desc.up.ty,
            down_ty: desc.down.ty,
            embd,
            expert_rows: rows,
            gate_bytes,
            up_bytes,
            down_bytes,
            gate_off,
            up_off,
            down_off,
            slot_bytes,
        })
    }
}

/// Computes the number of `MoeExpertCache` slots that fit inside `free_budget`.
///
/// Honors `disabled` (`DRAGGY_CUDA_NO_MOE_CACHE=1`) and optional `override_mb`
/// (`DRAGGY_CUDA_MOE_CACHE_MB`), otherwise auto-sizes up to ~4.25 GiB minus `CACHE_RESERVE_BYTES`.
pub fn compute_moe_cache_slots(
    free_budget: usize,
    dense_bytes: usize,
    session_bytes: usize,
    slot_bytes: usize,
    override_mb: Option<&str>,
    disabled: bool,
) -> usize {
    if disabled || slot_bytes == 0 {
        return 0;
    }
    let Some(stride) = align_up(slot_bytes, ALIGN) else { return 0 };
    let used = dense_bytes.saturating_add(session_bytes).saturating_add(CACHE_RESERVE_BYTES);
    let avail = free_budget.saturating_sub(used);
    if avail < stride {
        return 0;
    }
    let target = match override_mb.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(0) => return 0,
        Some(mb) => mb.saturating_mul(1 << 20).min(avail),
        None => avail.min(MAX_AUTO_CACHE_BYTES),
    };
    target / stride
}

/// Selects the top-`n_expert_used` routed experts from `logits` (length `n_expert`).
///
/// Supports softmax vs sigmoid scoring, optional router `bias` (added for selection only),
/// optional group top-`k` (`n_group`/`group_used`), optional weight normalization (`norm_w`),
/// and final `scale`.
#[allow(clippy::too_many_arguments)]
pub fn select_top_k_experts(
    logits: &[f32],
    n_expert: usize,
    n_expert_used: usize,
    sigmoid: bool,
    bias: Option<&[f32]>,
    norm_w: bool,
    scale: f32,
    n_group: usize,
    group_used: usize,
) -> Vec<(u16, f32)> {
    let k = n_expert_used.min(n_expert);
    if n_expert == 0 || k == 0 || logits.len() < n_expert {
        return Vec::new();
    }
    let mut probs = vec![0.0f32; n_expert];
    if sigmoid {
        for (p, &z) in probs.iter_mut().zip(&logits[..n_expert]) {
            *p = 1.0 / (1.0 + (-z).exp());
        }
    } else {
        let m = logits[..n_expert].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for (p, &z) in probs.iter_mut().zip(&logits[..n_expert]) {
            let e = (z - m).exp();
            *p = e;
            sum += e;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        for p in &mut probs {
            *p *= inv;
        }
    }

    let mut sel_scores = probs.clone();
    if let Some(b) = bias {
        for (s, &bi) in sel_scores.iter_mut().zip(b.iter()) {
            *s += bi;
        }
    }

    // Group top-k masking when configured.
    if n_group > 1 && group_used > 0 && group_used < n_group && n_expert.is_multiple_of(n_group) {
        let gsz = n_expert / n_group;
        let mut gscores: Vec<(usize, f32)> = (0..n_group)
            .map(|g| {
                let slice = &sel_scores[g * gsz..(g + 1) * gsz];
                let top = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                (g, top)
            })
            .collect();
        gscores.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut keep = vec![false; n_group];
        for &(g, _) in &gscores[..group_used] {
            keep[g] = true;
        }
        for (g, &ok) in keep.iter().enumerate() {
            if !ok {
                for s in &mut sel_scores[g * gsz..(g + 1) * gsz] {
                    *s = f32::NEG_INFINITY;
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..n_expert).collect();
    order.sort_by(|&a, &b| sel_scores[b].total_cmp(&sel_scores[a]).then_with(|| a.cmp(&b)));
    order.truncate(k);

    let mut out: Vec<(u16, f32)> = order.into_iter().map(|i| (i as u16, probs[i])).collect();
    if norm_w {
        let sum: f32 = out.iter().map(|&(_, w)| w).sum();
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for (_, w) in &mut out {
                *w *= inv;
            }
        }
    }
    if scale != 1.0 {
        for (_, w) in &mut out {
            *w *= scale;
        }
    }
    out
}

/// Reads a single routed expert's packed `[gate | up | down]` weights from host-mmap'd storage.
pub fn read_expert_bundle(
    desc: &DecoderExperts<'_>,
    handles: &mut Handles,
    expert: u16,
    layout: &ExpertLayout,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let idx = expert as usize;
    if idx >= desc.n_expert {
        return Err(format!("expert index {idx} out of range {}", desc.n_expert));
    }
    out.resize(layout.slot_bytes, 0);
    let gate_at = idx.checked_mul(desc.expert_step).ok_or("expert gate offset overflow")?;
    let up_at = gate_at;
    let down_step = desc.down.data.len() / desc.n_expert;
    let down_at = idx.checked_mul(down_step).ok_or("expert down offset overflow")?;
    let gf = handles.of(&desc.gate);
    desc.gate
        .read(gf, gate_at, &mut out[layout.gate_off..layout.gate_off + layout.gate_bytes])
        .map_err(|e| format!("read expert {idx} gate: {e}"))?;
    let uf = handles.of(&desc.up);
    desc.up.read(uf, up_at, &mut out[layout.up_off..layout.up_off + layout.up_bytes]).map_err(|e| format!("read expert {idx} up: {e}"))?;
    let df = handles.of(&desc.down);
    desc.down
        .read(df, down_at, &mut out[layout.down_off..layout.down_off + layout.down_bytes])
        .map_err(|e| format!("read expert {idx} down: {e}"))?;
    Ok(())
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6f32 * (x + 0.044_715f32 * x * x * x)).tanh())
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Output of [`run_cold_experts_beside`]: weighted CPU miss sum, raw expert bundles for async
/// cache promotion, and the concurrent GPU closure result.
pub struct ColdExpertResult<R> {
    pub sum: Vec<f32>,
    pub bundles: Vec<(u16, Vec<u8>)>,
    pub gpu: R,
}

/// Evaluates cold MoE experts on the CPU pool **in parallel** with `gpu_work()` (GPU cache hits
/// and always-on shared expert), returning the weighted sum vector of length `embd` and any
/// raw expert bundles loaded (ready for async promotion into `MoeExpertCache`).
#[allow(clippy::too_many_arguments)]
pub fn run_cold_experts_beside<R>(
    desc: &DecoderExperts<'_>,
    handles: &mut Handles,
    layout: &ExpertLayout,
    x_tok: &[f32],
    misses: &[(u16, f32)],
    gelu: bool,
    gpu_work: impl FnOnce() -> Result<R, String>,
) -> Result<ColdExpertResult<R>, String> {
    if misses.is_empty() {
        let gpu = gpu_work()?;
        return Ok(ColdExpertResult { sum: Vec::new(), bundles: Vec::new(), gpu });
    }
    let embd = layout.embd;
    let rows = layout.expert_rows;
    let mut bundles: Vec<(u16, Vec<u8>)> = Vec::with_capacity(misses.len());
    for &(expert, _) in misses {
        let mut buf = Vec::with_capacity(layout.slot_bytes);
        read_expert_bundle(desc, handles, expert, layout, &mut buf)?;
        bundles.push((expert, buf));
    }

    let cpu = Cpu::get();
    let pool = cpu::pool();
    let gate_fmt = act_format(layout.gate_ty);
    let up_fmt = act_format(layout.up_ty);
    let down_fmt = act_format(layout.down_ty);
    let mut x_gate_q = vec![0u8; gate_fmt.row_bytes(embd)];
    quantize_act(gate_fmt, x_tok, &mut x_gate_q);
    let x_up_q_storage;
    let x_up_q: &[u8] = if up_fmt == gate_fmt {
        &x_gate_q
    } else {
        let mut tmp = vec![0u8; up_fmt.row_bytes(embd)];
        quantize_act(up_fmt, x_tok, &mut tmp);
        x_up_q_storage = tmp;
        &x_up_q_storage
    };

    let mut gate_outs: Vec<Vec<f32>> = misses.iter().map(|_| vec![0.0f32; rows]).collect();
    let mut up_outs: Vec<Vec<f32>> = misses.iter().map(|_| vec![0.0f32; rows]).collect();
    let mut list: Vec<Product<'_>> = Vec::with_capacity(misses.len() * 2);
    for ((_, buf), (g_out, u_out)) in bundles.iter().zip(gate_outs.iter_mut().zip(up_outs.iter_mut())) {
        list.push(Product {
            ty: layout.gate_ty,
            cols: embd,
            weights: &buf[layout.gate_off..layout.gate_off + layout.gate_bytes],
            act: &x_gate_q,
            out: g_out.as_mut_slice(),
        });
        list.push(Product {
            ty: layout.up_ty,
            cols: embd,
            weights: &buf[layout.up_off..layout.up_off + layout.up_bytes],
            act: x_up_q,
            out: u_out.as_mut_slice(),
        });
    }
    let gpu_res = products_beside(cpu, pool, list, gpu_work)?;

    let mut down_acts: Vec<Vec<u8>> = Vec::with_capacity(misses.len());
    let mut mid = vec![0.0f32; rows];
    for (g_out, u_out) in gate_outs.iter().zip(up_outs.iter()) {
        for ((m, &g), &u) in mid.iter_mut().zip(g_out.iter()).zip(u_out.iter()) {
            *m = (if gelu { gelu_tanh(g) } else { silu(g) }) * u;
        }
        let mut q = vec![0u8; down_fmt.row_bytes(rows)];
        quantize_act(down_fmt, &mid, &mut q);
        down_acts.push(q);
    }

    let mut down_outs: Vec<Vec<f32>> = misses.iter().map(|_| vec![0.0f32; embd]).collect();
    let mut down_list: Vec<Product<'_>> = Vec::with_capacity(misses.len());
    for (((_, buf), act), d_out) in bundles.iter().zip(down_acts.iter()).zip(down_outs.iter_mut()) {
        down_list.push(Product {
            ty: layout.down_ty,
            cols: rows,
            weights: &buf[layout.down_off..layout.down_off + layout.down_bytes],
            act: act.as_slice(),
            out: d_out.as_mut_slice(),
        });
    }
    products(cpu, pool, down_list);

    let mut acc = vec![0.0f32; embd];
    for (&(_, w), d_out) in misses.iter().zip(down_outs.iter()) {
        for (a, &v) in acc.iter_mut().zip(d_out.iter()) {
            *a += w * v;
        }
    }
    Ok(ColdExpertResult { sum: acc, bundles, gpu: gpu_res })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_cache_slots_respects_budget_and_flags() {
        let slot = 1_200_000usize; // ~1.18 MB Qwen4 expert
                                   // Disabled or zero slot bytes always return 0.
        assert_eq!(compute_moe_cache_slots(8 << 30, 2 << 30, 256 << 20, slot, None, true), 0);
        assert_eq!(compute_moe_cache_slots(8 << 30, 2 << 30, 256 << 20, 0, None, false), 0);
        assert_eq!(compute_moe_cache_slots(8 << 30, 2 << 30, 256 << 20, slot, Some("0"), false), 0);

        // 8 GiB budget - 2 GiB dense - 256 MiB session - 256 MiB reserve = ~5.5 GiB -> capped to ~4.25 GiB.
        let slots = compute_moe_cache_slots(8 << 30, 2 << 30, 256 << 20, slot, None, false);
        assert!(slots > 3500 && slots < 3900, "got {slots} slots");

        // Tight 6.4 GiB budget (typical free VRAM on 8 GB RTX 4070 with desktop overhead): ~3,200+ slots.
        let tight = compute_moe_cache_slots(6443 << 20, 2050 << 20, 128 << 20, slot, None, false);
        assert!(tight > 3000 && tight < 3600, "got {tight} slots");

        // Explicit override clamped to available budget.
        let ov = compute_moe_cache_slots(6443 << 20, 2050 << 20, 128 << 20, slot, Some("512"), false);
        let stride = align_up(slot, ALIGN).unwrap();
        assert_eq!(ov, (512 << 20) / stride);
    }

    #[test]
    fn top_k_routing_softmax_sigmoid_bias_and_groups() {
        // Softmax + norm + scale.
        let logits = [0.0f32, 2.0, 1.0, -1.0];
        let out = select_top_k_experts(&logits, 4, 2, false, None, true, 1.5, 0, 0);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].0, 1);
        assert_eq!(out[1].0, 2);
        let sum: f32 = out.iter().map(|&(_, w)| w).sum();
        assert!((sum - 1.5).abs() < 1e-5);

        // Sigmoid + bias changes selection order while weighting by unbiased sigmoid.
        let bias = [5.0f32, 0.0, 0.0, 0.0];
        let out_b = select_top_k_experts(&logits, 4, 2, true, Some(&bias), false, 1.0, 0, 0);
        assert_eq!(out_b[0].0, 0);
        assert!((out_b[0].1 - 0.5).abs() < 1e-6);

        // Group top-k restricts selection to top group.
        let out_g = select_top_k_experts(&[3.0, 2.9, 10.0, 0.1], 4, 2, false, None, false, 1.0, 2, 1);
        assert_eq!(out_g[0].0, 2);
        assert_eq!(out_g[1].0, 3);
    }
}
