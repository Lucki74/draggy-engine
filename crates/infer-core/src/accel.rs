//! Hook for offloading matrix products to a GPU backend. A backend uploads whole weight
//! tensors once and later multiplies row ranges of them by f32 activations. Anything it
//! declines (unsupported type, no memory left, device error) runs on the CPU instead.

use crate::quant::GgmlType;

/// Rows `row0..row0 + rows` of an uploaded tensor times `n` activations.
pub struct Product<'a> {
    pub id: u64,
    pub row0: usize,
    pub rows: usize,
    pub x: &'a [f32],
    pub n: usize,
    pub out: &'a mut [f32],
    /// Set once `out` holds the result.
    pub done: bool,
}

pub trait Accel: Send + Sync {
    /// Short device description, for example "NVIDIA GeForce RTX 4070 Ti (vulkan)".
    fn name(&self) -> String;
    /// Copies a tensor of `rows` x `cols` elements to the device. `None` when the type is
    /// not supported or the memory is not available; the caller keeps the matrix on the CPU.
    fn upload(&self, ty: GgmlType, rows: usize, cols: usize, data: &[u8]) -> Option<u64>;
    /// `out[t * rows + r] = dot(row row0 + r of tensor id, x[t * cols ..])` for `n` activations.
    /// Returns false when it could not run. What `out` holds then has no meaning.
    fn matmul(&self, id: u64, row0: usize, rows: usize, x: &[f32], n: usize, out: &mut [f32]) -> bool;
    /// Computes products that don't need each other's results, and marks those that worked.
    /// A backend that sends them to the device together saves a wait for each.
    fn matmul_all(&self, products: &mut [Product]) {
        for p in products {
            p.done = self.matmul(p.id, p.row0, p.rows, p.x, p.n, p.out);
        }
    }
    /// Optional weight memory budget in bytes reported by the backend.
    fn memory_budget(&self) -> Option<u64> {
        None
    }
}
