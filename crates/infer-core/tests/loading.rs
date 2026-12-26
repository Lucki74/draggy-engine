//! The share of the weights that a load reports. It has a file of its own, as there is one share for a whole process.

mod common;

use common::*;
use infer_core::accel::Accel;
use infer_core::loading;
use infer_core::model::Model;
use infer_core::quant::GgmlType;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Takes every matrix and counts its bytes.
#[derive(Default)]
struct Card(AtomicU64);

impl Accel for Card {
    fn name(&self) -> String {
        "test".into()
    }

    fn upload(&self, _: GgmlType, _: usize, _: usize, data: &[u8]) -> Option<u64> {
        Some(self.0.fetch_add(data.len() as u64, Ordering::Relaxed))
    }

    fn matmul(&self, _: u64, _: usize, _: usize, _: &[f32], _: usize, _: &mut [f32]) -> bool {
        false
    }
}

#[test]
fn a_table_that_stays_in_the_file_is_not_waited_for() {
    let path = std::env::temp_dir().join(format!("draggy-loading-{}.gguf", std::process::id()));
    std::fs::write(&path, model(&sparse()).bytes()).unwrap();
    let card = Arc::new(Card::default());
    let m = Model::load_with(&path, Some(card.clone())).unwrap();
    // Windows can't remove a file that is mapped, so there it stays until the system cleans up.
    let _ = std::fs::remove_file(&path);
    let sent = card.0.load(Ordering::Relaxed);
    let share = |of: u64| (sent * 1000 / of).min(1000) as f64 / 1000.0;
    assert!(share(m.bytes_to_load()) > share(m.file_bytes), "the table is large enough to tell");
    assert_eq!(loading::share(), share(m.bytes_to_load()));

    // The same test, because there is one share for the whole process.
    let path = std::env::temp_dir().join(format!("draggy-loading-cpu-{}.gguf", std::process::id()));
    std::fs::write(&path, model(&joined_sparse()).bytes()).unwrap();
    loading::reset();
    let m = Model::load_for_cpu(&path).unwrap();
    assert_eq!(loading::share(), 1.0, "the weights of a CPU load are read when it ends");
    drop(m);
    let _ = std::fs::remove_file(&path);
}
