//! Says how much of a model its GPU backend took. What it declines runs on the CPU, which is much slower.

use infer_core::accel::{Accel, Product};
use infer_core::quant::GgmlType;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

/// A backend that counts the weights it is offered and those it takes.
pub struct Counted {
    inner: Arc<dyn Accel>,
    offered: AtomicU64,
    taken: AtomicU64,
    gpu_layers: AtomicU64,
    total_layers: AtomicU64,
}

impl Counted {
    pub fn new(inner: Arc<dyn Accel>) -> Arc<Counted> {
        Arc::new(Counted {
            inner,
            offered: AtomicU64::new(0),
            taken: AtomicU64::new(0),
            gpu_layers: AtomicU64::new(0),
            total_layers: AtomicU64::new(0),
        })
    }

    /// Records how many contiguous transformer layers were placed on the GPU.
    #[allow(dead_code)]
    pub fn record_layers(&self, gpu: usize, total: usize) {
        self.gpu_layers.store(gpu as u64, Relaxed);
        self.total_layers.store(total as u64, Relaxed);
    }

    /// Where the weights of the loaded model ended up.
    pub fn summary(&self) -> String {
        let mib = |bytes: &AtomicU64| bytes.load(Relaxed) >> 20;
        let (offered, taken) = (self.offered.load(Relaxed), self.taken.load(Relaxed));
        let layers = match self.total_layers.load(Relaxed) {
            0 => String::new(),
            total => format!(" ({}/{total} layers)", self.gpu_layers.load(Relaxed)),
        };
        match offered - taken {
            0 => format!("all {} MiB of the matrix weights are on {}{layers}", mib(&self.offered), self.name()),
            rest => format!(
                "{} of {} MiB of the matrix weights are on {}{layers}, and {} MiB run on the CPU",
                mib(&self.taken),
                mib(&self.offered),
                self.name(),
                rest.div_ceil(1 << 20)
            ),
        }
    }
}

impl Accel for Counted {
    fn name(&self) -> String {
        self.inner.name()
    }

    fn upload(&self, ty: GgmlType, rows: usize, cols: usize, data: &[u8]) -> Option<u64> {
        let id = self.inner.upload(ty, rows, cols, data);
        self.offered.fetch_add(data.len() as u64, Relaxed);
        if id.is_some() {
            self.taken.fetch_add(data.len() as u64, Relaxed);
        }
        id
    }

    fn matmul(&self, id: u64, row0: usize, rows: usize, x: &[f32], n: usize, out: &mut [f32]) -> bool {
        self.inner.matmul(id, row0, rows, x, n, out)
    }

    fn matmul_all(&self, products: &mut [Product]) {
        self.inner.matmul_all(products)
    }

    fn memory_budget(&self) -> Option<u64> {
        self.inner.memory_budget()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Takes tensors until its room is used up.
    struct Small(AtomicU64);

    impl Accel for Small {
        fn name(&self) -> String {
            "small".into()
        }

        fn upload(&self, _: GgmlType, _: usize, _: usize, data: &[u8]) -> Option<u64> {
            let room = self.0.load(Relaxed).checked_sub(data.len() as u64)?;
            self.0.store(room, Relaxed);
            Some(room)
        }

        fn matmul(&self, _: u64, _: usize, _: usize, _: &[f32], _: usize, _: &mut [f32]) -> bool {
            false
        }
    }

    #[test]
    fn the_summary_says_what_did_not_fit() {
        let acc = Counted::new(Arc::new(Small(AtomicU64::new(3 << 20))));
        let data = vec![0; 2 << 20];
        assert!(acc.upload(GgmlType::F32, 1, 1, &data).is_some());
        assert_eq!(acc.summary(), "all 2 MiB of the matrix weights are on small");
        assert!(acc.upload(GgmlType::F32, 1, 1, &data).is_none());
        assert_eq!(acc.summary(), "2 of 4 MiB of the matrix weights are on small, and 2 MiB run on the CPU");
        acc.record_layers(12, 32);
        assert_eq!(acc.summary(), "2 of 4 MiB of the matrix weights are on small (12/32 layers), and 2 MiB run on the CPU");
        assert_eq!(acc.memory_budget(), None);
    }
}
