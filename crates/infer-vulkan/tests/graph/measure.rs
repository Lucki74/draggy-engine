//! What `bench` measures on a card, and the switches it is compared with.

use super::{assert_close, logits, no_gpu, TestModel, EXPERTS, SHAPE};
use infer_vulkan::graph::Without;

#[test]
fn kernels_and_copies_are_measured() {
    if no_gpu() {
        return;
    }
    let (m, _) = TestModel::new("measured", SHAPE).gpu(Without { mapping: true, ..Without::default() }).unwrap();
    let times = m.measure_kernels().unwrap().unwrap();
    assert!(times.iter().all(|t| t.ms > 0.0 && t.count > 0), "{times:?}");
    assert!(times.iter().any(|t| t.name.contains("tokens")), "{times:?}");
    for size in [2, 8, 64] {
        for what in ["the CPU writes into CPU memory for the card", "the card copies from CPU memory"] {
            let name = format!("{what}, {size} MiB");
            assert_eq!(times.iter().filter(|t| t.name == name).count(), 1, "{name}: {times:?}");
        }
    }
}

#[test]
fn waiting_without_polling_changes_no_result() {
    if no_gpu() {
        return;
    }
    let file = TestModel::new("sleeps", EXPERTS);
    let (m, name) = file.gpu(Without { polling: true, ..Without::default() }).unwrap();
    assert_close(&name, &logits(m), &logits(file.cpu()));
}
