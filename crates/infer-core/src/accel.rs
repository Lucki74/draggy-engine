//! Hook for offloading matrix products to a GPU backend. A backend uploads whole weight
//! tensors once and later multiplies row ranges of them by f32 activations. Anything it
//! declines (unsupported type, no memory left, device error) runs on the CPU instead.

use crate::quant::GgmlType;

pub trait Accel: Send + Sync {
    /// Short device description, for example "NVIDIA GeForce RTX 4070 Ti (vulkan)".
    fn name(&self) -> String;
    /// Copies a tensor of `rows` x `cols` elements to the device. `None` when the type is
    /// not supported or the memory is not available; the caller keeps the matrix on the CPU.
    fn upload(&self, ty: GgmlType, rows: usize, cols: usize, data: &[u8]) -> Option<u64>;
    /// `out[t * rows + r] = dot(row row0 + r of tensor id, x[t * cols ..])` for `n` activations.
    /// Returns false when it could not run, and `out` is then untouched.
    fn matmul(&self, id: u64, row0: usize, rows: usize, x: &[f32], n: usize, out: &mut [f32]) -> bool;
    /// Optional weight memory budget in bytes reported by the backend.
    fn memory_budget(&self) -> Option<u64> {
        None
    }
}
