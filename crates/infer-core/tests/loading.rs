//! The share of the weights that a load reports. It has a file of its own, as there is one share for a whole process.

mod common;

use common::compare::through_file;
use common::encoder::nomic;
use common::*;
use infer_core::accel::Accel;
use infer_core::embed::Embedder;
use infer_core::gguf::Gguf;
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
    // Windows can't remove a file that is mapped, so it is removed after the model is gone.
    let _ = std::fs::remove_file(&path);

    let path = std::env::temp_dir().join(format!("draggy-loading-experts-{}.gguf", std::process::id()));
    std::fs::write(&path, model(&experts()).bytes()).unwrap();
    loading::reset();
    let m = Model::load_for_cpu(&path).unwrap();
    assert_eq!(loading::share(), 1.0, "a mixture reports the weights that are not experts");
    drop(m);
    let _ = std::fs::remove_file(&path);

    // A checkpoint of one small layer.
    const N: usize = 8;
    let mut weights: Vec<(String, Vec<usize>)> = vec![("model.embed_tokens.weight".into(), vec![N, N])];
    for name in ["norm", "layers.0.input_layernorm", "layers.0.post_attention_layernorm"] {
        weights.push((format!("model.{name}.weight"), vec![N]));
    }
    for part in ["self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "mlp.gate", "mlp.up", "mlp.down"] {
        weights.push((format!("model.layers.0.{part}_proj.weight"), vec![N, N]));
    }
    let (mut header, mut end) = (Vec::new(), 0);
    for (name, shape) in &weights {
        let start = end;
        end += shape.iter().product::<usize>() * 4;
        header.push(format!(r#""{name}": {{"dtype": "F32", "shape": {shape:?}, "data_offsets": [{start}, {end}]}}"#));
    }
    let header = format!("{{{}}}", header.join(", "));
    let weights = [&(header.len() as u64).to_le_bytes()[..], header.as_bytes(), &vec![0; end]].concat();
    let config = format!(
        r#"{{"model_type": "llama", "hidden_size": {N}, "num_hidden_layers": 1, "intermediate_size": {N}, "num_attention_heads": 1}}"#
    );
    let tokenizer = r#"{"model": {"type": "BPE", "vocab": {"a": 3}, "merges": []}}"#;
    let dir = std::env::temp_dir().join(format!("draggy-loading-st-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, bytes) in [("model.safetensors", &weights[..]), ("config.json", config.as_bytes()), ("tokenizer.json", tokenizer.as_bytes())]
    {
        std::fs::write(dir.join(name), bytes).unwrap();
    }
    loading::reset();
    let m = Model::load_for_cpu(&dir).unwrap();
    assert_eq!(loading::share(), 1.0, "a checkpoint reports its CPU load too");
    drop(m);
    let _ = std::fs::remove_dir_all(&dir);

    // An embedding model.
    loading::reset();
    through_file(&nomic(), Embedder::load).unwrap();
    assert_eq!(loading::share(), 1.0, "an embedding model reports its load too");

    // Weights that do not fit in memory are not read ahead, so nothing says how far they are.
    loading::reset();
    through_file(&nomic(), |p| {
        assert!(Gguf::open(p)?.read_ahead(|_| true, 0).is_none());
        Ok(())
    })
    .unwrap();
    assert_eq!(loading::known_share(), None);
    loading::reset();
    assert_eq!(loading::known_share(), Some(0.0));
}
