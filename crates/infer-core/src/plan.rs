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

#[cfg(test)]
mod tests {
    use super::*;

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
}
