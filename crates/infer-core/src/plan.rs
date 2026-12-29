//! Memory planner: decides how much context fits before the model is loaded.

use serde::Serialize;

/// Scratch buffers per token beyond weights and KV, as a fraction of KV size plus a fixed floor.
const SCRATCH_FLOOR: u64 = 64 << 20;
/// Memory kept free for the OS and other programs.
const HEADROOM_FRAC: f64 = 0.10;

#[derive(Debug, Clone, Serialize)]
pub struct MemoryPlan {
    pub weights: u64,
    pub kv_per_token: u64,
    pub n_ctx: usize,
    pub kv: u64,
    pub scratch: u64,
    pub total: u64,
    pub budget: u64,
    pub fits: bool,
    /// Largest context that fits the budget, capped at the model's trained length.
    pub max_ctx: usize,
}

/// Plans for `want_ctx` tokens (0 = largest that fits). Weights are mmapped, so they count
/// against available memory as page cache the OS may evict, yet they are still budgeted.
pub fn plan(weights: u64, kv_per_token: u64, n_ctx_train: usize, want_ctx: usize, ram_available: u64) -> MemoryPlan {
    let budget = (ram_available as f64 * (1.0 - HEADROOM_FRAC)) as u64;
    let room = budget.saturating_sub(weights).saturating_sub(SCRATCH_FLOOR);
    let max_ctx = room.checked_div(kv_per_token).map_or(n_ctx_train, |c| (c as usize).min(n_ctx_train));
    let n_ctx = if want_ctx == 0 { max_ctx } else { want_ctx };
    let kv = kv_per_token * n_ctx as u64;
    let scratch = SCRATCH_FLOOR;
    let total = weights + kv + scratch;
    MemoryPlan { weights, kv_per_token, n_ctx, kv, scratch, total, budget, fits: total <= budget, max_ctx }
}

/// Device placement for a layer or standalone tensor in a dense layer split.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Placement {
    Gpu,
    Cpu,
}

/// Inputs to [`plan_dense_split`] for placing a dense model across GPU VRAM and system RAM.
#[derive(Debug, Clone)]
pub struct DenseSplitInputs {
    pub layer_bytes: Vec<u64>,
    pub embd_bytes: u64,
    pub output_bytes: u64,
    pub tied_output: bool,
    pub projector_bytes: u64,
    pub kv_per_token: u64,
    pub state_bytes: u64,
    pub n_ctx: usize,
    pub vram_available: u64,
    pub vram_reserve: u64,
    pub ram_available: u64,
    pub ram_reserve: u64,
    pub scratch_bytes: u64,
}

/// Contiguous layer-split plan produced by [`plan_dense_split`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DenseLayerSplit {
    pub gpu_layers: usize,
    pub total_layers: usize,
    pub gpu_embd: bool,
    pub gpu_output: bool,
    pub vram_used: u64,
    pub vram_budget: u64,
    pub ram_used: u64,
    pub ram_budget: u64,
    pub kv_bytes: u64,
    pub scratch_bytes: u64,
    pub fits_vram_only: bool,
    pub fits: bool,
}

impl DenseLayerSplit {
    /// Returns whether transformer layer `idx` is placed on the GPU or CPU.
    pub fn layer_placement(&self, idx: usize) -> Placement {
        if idx < self.gpu_layers {
            Placement::Gpu
        } else {
            Placement::Cpu
        }
    }
}

fn proportion(total: u64, num: usize, den: usize) -> u64 {
    if den == 0 || num == 0 {
        0
    } else if num >= den {
        total
    } else {
        ((total as u128 * num as u128) / den as u128) as u64
    }
}

/// Plans a contiguous layer split across GPU VRAM (`0..gpu_layers`) and system RAM
/// (`gpu_layers..total_layers`), reserving driver/OS headroom on both devices.
///
/// Embeddings and any multimodal projector stay in RAM unless the entire text model fits in
/// VRAM, so they do not evict transformer layers. Untied `output` weights take leftover VRAM
/// only after maximizing contiguous GPU layers.
pub fn plan_dense_split(input: &DenseSplitInputs) -> DenseLayerSplit {
    let total_layers = input.layer_bytes.len();
    let effective_output = if input.tied_output { 0 } else { input.output_bytes };
    let kv_bytes = input.kv_per_token.saturating_mul(input.n_ctx as u64);
    let scratch_bytes = input.scratch_bytes;
    let vram_budget = input.vram_available.saturating_sub(input.vram_reserve);
    let ram_budget = input.ram_available.saturating_sub(input.ram_reserve);
    let all_layers_bytes: u64 = input.layer_bytes.iter().copied().fold(0u64, u64::saturating_add);
    let full_vram_need = all_layers_bytes
        .saturating_add(input.embd_bytes)
        .saturating_add(effective_output)
        .saturating_add(kv_bytes)
        .saturating_add(input.state_bytes)
        .saturating_add(scratch_bytes);

    if vram_budget > 0 && full_vram_need <= vram_budget {
        let ram_used = input.projector_bytes;
        return DenseLayerSplit {
            gpu_layers: total_layers,
            total_layers,
            gpu_embd: true,
            gpu_output: input.tied_output || effective_output > 0,
            vram_used: full_vram_need,
            vram_budget,
            ram_used,
            ram_budget,
            kv_bytes,
            scratch_bytes,
            fits_vram_only: true,
            fits: ram_used <= ram_budget,
        };
    }

    let mut gpu_layers = 0usize;
    let mut gpu_layer_bytes = 0u64;
    if vram_budget > 0 {
        for &lb in &input.layer_bytes {
            let next_layers = gpu_layers + 1;
            let next_weights = gpu_layer_bytes.saturating_add(lb);
            let next_kv = proportion(kv_bytes, next_layers, total_layers);
            let next_state = proportion(input.state_bytes, next_layers, total_layers);
            let next_need = next_weights.saturating_add(next_kv).saturating_add(next_state).saturating_add(scratch_bytes);
            if next_need <= vram_budget {
                gpu_layers = next_layers;
                gpu_layer_bytes = next_weights;
            } else {
                break;
            }
        }
    }

    let kv_gpu = proportion(kv_bytes, gpu_layers, total_layers);
    let kv_ram = kv_bytes.saturating_sub(kv_gpu);
    let state_gpu = proportion(input.state_bytes, gpu_layers, total_layers);
    let state_ram = input.state_bytes.saturating_sub(state_gpu);
    let gpu_scratch = if gpu_layers > 0 { scratch_bytes } else { 0 };
    let ram_scratch = if gpu_layers < total_layers || total_layers == 0 { scratch_bytes } else { 0 };

    let mut vram_used = gpu_layer_bytes.saturating_add(kv_gpu).saturating_add(state_gpu).saturating_add(gpu_scratch);
    let gpu_output =
        !input.tied_output && effective_output > 0 && vram_budget > 0 && vram_used.saturating_add(effective_output) <= vram_budget;
    if gpu_output {
        vram_used = vram_used.saturating_add(effective_output);
    }

    let cpu_layer_bytes = all_layers_bytes.saturating_sub(gpu_layer_bytes);
    let ram_output = if gpu_output { 0 } else { effective_output };
    let ram_used = cpu_layer_bytes
        .saturating_add(input.embd_bytes)
        .saturating_add(ram_output)
        .saturating_add(input.projector_bytes)
        .saturating_add(kv_ram)
        .saturating_add(state_ram)
        .saturating_add(ram_scratch);

    DenseLayerSplit {
        gpu_layers,
        total_layers,
        gpu_embd: false,
        gpu_output,
        vram_used,
        vram_budget,
        ram_used,
        ram_budget,
        kv_bytes,
        scratch_bytes,
        fits_vram_only: false,
        fits: vram_used <= vram_budget && ram_used <= ram_budget,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    fn base_inputs(layers: Vec<u64>) -> DenseSplitInputs {
        DenseSplitInputs {
            layer_bytes: layers,
            embd_bytes: 256 * MIB,
            output_bytes: 256 * MIB,
            tied_output: false,
            projector_bytes: 0,
            kv_per_token: 64 * 1024,
            state_bytes: 0,
            n_ctx: 4096,
            vram_available: 8 * GIB,
            vram_reserve: 2 * GIB,
            ram_available: 32 * GIB,
            ram_reserve: 4 * GIB,
            scratch_bytes: 128 * MIB,
        }
    }

    #[test]
    fn caps_at_trained_length() {
        let p = plan(1 << 30, 1 << 16, 4096, 0, 64 << 30);
        assert_eq!(p.n_ctx, 4096);
        assert!(p.fits);
    }

    #[test]
    fn limits_context_to_budget() {
        let p = plan(8 << 30, 1 << 20, 131072, 0, 10 << 30);
        assert!(p.max_ctx < 2048 && p.max_ctx > 0);
        assert!(p.fits);
    }

    #[test]
    fn reports_when_weights_do_not_fit() {
        let p = plan(20 << 30, 1 << 16, 8192, 4096, 8 << 30);
        assert!(!p.fits);
        assert_eq!(p.max_ctx, 0);
    }

    #[test]
    fn fits_fully_in_vram() {
        let inp = base_inputs(vec![100 * MIB; 24]);
        let s = plan_dense_split(&inp);
        assert!(s.fits_vram_only);
        assert!(s.fits);
        assert_eq!(s.gpu_layers, 24);
        assert!(s.gpu_embd);
        assert!(s.gpu_output);
        assert_eq!(s.layer_placement(0), Placement::Gpu);
        assert_eq!(s.layer_placement(23), Placement::Gpu);
        assert!(s.vram_used <= s.vram_budget);
    }

    #[test]
    fn splits_gemma4_12b_class_across_vram_and_ram() {
        // ~6.9 GiB dense model on 8 GiB VRAM with 2 GiB reserve + KV + scratch.
        let mut inp = base_inputs(vec![150 * MIB; 40]); // 6.0 GiB layers
        inp.embd_bytes = 512 * MIB;
        inp.output_bytes = 512 * MIB;
        let s = plan_dense_split(&inp);
        assert!(!s.fits_vram_only);
        assert!(s.fits);
        assert!(s.gpu_layers > 0 && s.gpu_layers < 40);
        assert!(!s.gpu_embd);
        assert_eq!(s.layer_placement(s.gpu_layers - 1), Placement::Gpu);
        assert_eq!(s.layer_placement(s.gpu_layers), Placement::Cpu);
        assert!(s.vram_used <= s.vram_budget);
        assert!(s.ram_used <= s.ram_budget);
    }

    #[test]
    fn reports_when_neither_vram_nor_ram_fits() {
        let mut inp = base_inputs(vec![GIB; 40]);
        inp.ram_available = 16 * GIB;
        let s = plan_dense_split(&inp);
        assert!(!s.fits_vram_only);
        assert!(!s.fits);
        assert!(s.ram_used > s.ram_budget);
    }

    #[test]
    fn tied_output_is_not_double_counted() {
        let mut tied = base_inputs(vec![100 * MIB; 24]);
        tied.tied_output = true;
        let mut untied = tied.clone();
        untied.tied_output = false;
        let st = plan_dense_split(&tied);
        let su = plan_dense_split(&untied);
        assert!(st.fits_vram_only && su.fits_vram_only);
        assert_eq!(su.vram_used - st.vram_used, untied.output_bytes);
    }

    #[test]
    fn handles_odd_and_heterogeneous_layers() {
        let inp = base_inputs(vec![200 * MIB, 400 * MIB, 150 * MIB, 900 * MIB, 1200 * MIB, 1500 * MIB, 2500 * MIB]);
        let s = plan_dense_split(&inp);
        assert!(!s.fits_vram_only);
        assert!(s.fits);
        assert_eq!(s.total_layers, 7);
        assert!(s.gpu_layers >= 4 && s.gpu_layers < 7);
        assert!(s.vram_used <= s.vram_budget);
    }

    #[test]
    fn falls_back_to_cpu_when_vram_is_zero() {
        let mut inp = base_inputs(vec![256 * MIB; 12]);
        inp.vram_available = 0;
        let s = plan_dense_split(&inp);
        assert!(!s.fits_vram_only);
        assert!(s.fits);
        assert_eq!(s.gpu_layers, 0);
        assert!(!s.gpu_embd);
        assert!(!s.gpu_output);
        assert_eq!(s.vram_used, 0);
        assert_eq!(s.layer_placement(0), Placement::Cpu);
    }

    #[test]
    fn keeps_projector_bytes_in_ram() {
        let mut inp = base_inputs(vec![100 * MIB; 16]);
        inp.projector_bytes = 900 * MIB;
        let s = plan_dense_split(&inp);
        assert!(s.fits_vram_only);
        assert!(s.fits);
        assert_eq!(s.gpu_layers, 16);
        assert_eq!(s.ram_used, 900 * MIB);
    }
}
