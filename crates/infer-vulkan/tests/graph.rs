//! Checks on the whole-token Vulkan graph. The comparison with the CPU makes its own small model
//! and skips on machines without a GPU the graph runs on. `DRAGGY_TEST_GPU` names the GPU to use, by its number or a
//! part of its name. Then a missing one is an error. `scripts/lavapipe-test.sh` does that with a driver that needs no GPU.
#![cfg(not(target_os = "macos"))]

use infer_core::graph::{GraphDevice, Timing};
use infer_core::model::{Model, Session};
use infer_vulkan::graph::{open_without, Without};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

const N_EMBD: usize = 512;
const N_FF: usize = 1024;
const N_LAYER: usize = 2;

/// What differs between the test models.
#[derive(Clone, Copy)]
struct Shape {
    heads: usize,
    heads_kv: usize,
    head_dim: usize,
    vocab: usize,
    /// GGUF id of the type of separate output weights.
    output: Option<u32>,
}

const SHAPE: Shape = Shape { heads: 8, heads_kv: 2, head_dim: 64, vocab: 1000, output: None };

/// CI has no shader compiler, so this catches a changed shader whose compiled form was not rebuilt.
#[test]
fn compiled_shaders_match_their_sources() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
    let named = |ext: &str| {
        let all = std::fs::read_dir(dir.join("ggml")).unwrap().map(|e| e.unwrap().path());
        let mut v: Vec<_> = all.filter(|p| p.extension().is_some_and(|e| e == ext)).collect();
        v.sort();
        v
    };
    let mut hash = Sha256::new();
    for p in [vec![dir.join("build.sh")], named("comp"), named("glsl")].concat() {
        // A Windows checkout may have CRLF line ends.
        hash.update(std::fs::read_to_string(p).unwrap().replace('\r', ""));
    }
    let hash: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    let built = std::fs::read_to_string(dir.join("spv/SOURCES.sha256")).unwrap();
    assert_eq!(hash, built.trim(), "run crates/infer-vulkan/shaders/build.sh");
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next() >> 24) as u8).collect()
    }

    /// Random weights centred on 0, with a spread near 1/sqrt(512).
    fn q4_k(&mut self, elements: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for _ in 0..elements / 256 {
            let d = 3e-4;
            out.extend(half::f16::from_f32(d).to_le_bytes());
            out.extend(half::f16::from_f32(d * 7.5).to_le_bytes());
            out.extend(self.bytes(12).iter().map(|b| 16 + b % 32));
            out.extend(self.bytes(128));
        }
        out
    }

    fn q6_k(&mut self, elements: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for _ in 0..elements / 256 {
            out.extend(self.bytes(192));
            out.extend(self.bytes(16).iter().map(|b| (b % 64) as i8 as u8));
            out.extend(half::f16::from_f32(8e-5).to_le_bytes());
        }
        out
    }
}

fn text(v: &mut Vec<u8>, s: &str) {
    v.extend((s.len() as u64).to_le_bytes());
    v.extend(s.as_bytes());
}

/// A Llama-shaped GGUF with random Q4_K and Q6_K weights.
fn model_file(shape: Shape) -> Vec<u8> {
    let n_vocab = shape.vocab;
    let mut rng = Rng(0x9e3779b97f4a7c15);
    let mut tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = Vec::new();
    let ones = |rng: &mut Rng| (0..N_EMBD).flat_map(|_| (0.5 + (rng.next() % 1000) as f32 / 1000.0).to_le_bytes()).collect();
    tensors.push(("token_embd.weight".into(), vec![N_EMBD, n_vocab], 14, rng.q6_k(N_EMBD * n_vocab)));
    if let Some(ty) = shape.output {
        let data = if ty == 14 { rng.q6_k(N_EMBD * n_vocab) } else { rng.q4_k(N_EMBD * n_vocab) };
        tensors.push(("output.weight".into(), vec![N_EMBD, n_vocab], ty, data));
    }
    tensors.push(("output_norm.weight".into(), vec![N_EMBD], 0, ones(&mut rng)));
    for i in 0..N_LAYER {
        for norm in ["attn_norm", "ffn_norm"] {
            tensors.push((format!("blk.{i}.{norm}.weight"), vec![N_EMBD], 0, ones(&mut rng)));
        }
        let (q, kv) = (shape.heads * shape.head_dim, shape.heads_kv * shape.head_dim);
        for (name, cols, rows, q6) in [
            ("attn_q", N_EMBD, q, false),
            ("attn_k", N_EMBD, kv, false),
            ("attn_v", N_EMBD, kv, i == 0),
            ("attn_output", q, N_EMBD, false),
            ("ffn_gate", N_EMBD, N_FF, false),
            ("ffn_up", N_EMBD, N_FF, false),
            ("ffn_down", N_FF, N_EMBD, i == 0),
        ] {
            let data = if q6 { rng.q6_k(cols * rows) } else { rng.q4_k(cols * rows) };
            tensors.push((format!("blk.{i}.{name}.weight"), vec![cols, rows], if q6 { 14 } else { 12 }, data));
        }
    }

    let numbers = [
        ("block_count", N_LAYER),
        ("embedding_length", N_EMBD),
        ("feed_forward_length", N_FF),
        ("attention.head_count", shape.heads),
        ("attention.head_count_kv", shape.heads_kv),
        ("attention.key_length", shape.head_dim),
        ("attention.value_length", shape.head_dim),
        ("rope.dimension_count", shape.head_dim),
        ("context_length", 2048),
    ];
    let mut v = b"GGUF".to_vec();
    v.extend(3u32.to_le_bytes());
    v.extend((tensors.len() as u64).to_le_bytes());
    v.extend((numbers.len() as u64 + 3).to_le_bytes());
    for (key, value) in [("general.architecture", "llama"), ("tokenizer.ggml.model", "llama")] {
        text(&mut v, key);
        v.extend(8u32.to_le_bytes());
        text(&mut v, value);
    }
    for (key, n) in numbers {
        text(&mut v, &format!("llama.{key}"));
        v.extend(4u32.to_le_bytes());
        v.extend((n as u32).to_le_bytes());
    }
    text(&mut v, "tokenizer.ggml.tokens");
    v.extend(9u32.to_le_bytes());
    v.extend(8u32.to_le_bytes());
    v.extend((n_vocab as u64).to_le_bytes());
    for i in 0..n_vocab {
        text(&mut v, &format!("t{i}"));
    }
    let mut at = 0u64;
    for (name, dims, ty, data) in &tensors {
        text(&mut v, name);
        v.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            v.extend((*d as u64).to_le_bytes());
        }
        v.extend(ty.to_le_bytes());
        v.extend(at.to_le_bytes());
        at += (data.len() as u64).next_multiple_of(32);
    }
    for (_, _, _, data) in tensors {
        v.resize(v.len().next_multiple_of(32), 0);
        v.extend(data);
    }
    v
}

/// A model file that is gone when the test ends.
struct TestModel(std::path::PathBuf);

impl TestModel {
    fn new(name: &str, shape: Shape) -> TestModel {
        let path = std::env::temp_dir().join(format!("draggy-graph-{name}-{}.gguf", std::process::id()));
        std::fs::write(&path, model_file(shape)).unwrap();
        TestModel(path)
    }

    fn cpu(&self) -> Arc<Model> {
        Arc::new(Model::load(&self.0).unwrap())
    }

    /// The model on the GPU and how it runs there, or why it cannot.
    fn gpu(&self, without: Without) -> Result<(Arc<Model>, String), String> {
        let dev = open(without).unwrap();
        let mut m = Model::load(&self.0).unwrap();
        let name = m.use_graph(dev.as_ref()).map_err(|e| format!("{e:?}"))?;
        // Kernels that fail the check at loading give way to others, which must not hide that they are wrong.
        let part = match (without.nv_hardware, without.decode_vector) {
            _ if without.right_order => "",
            (true, false) => "emulated workgroup matrices with 16-bit sums decoding 4 weights",
            (true, true) => "emulated workgroup matrices with 16-bit sums decoding 1 weight",
            (false, _) => "",
        };
        let part = if without.half_sums { part.replace("16", "32") } else { part.into() };
        assert!(name.contains(&part), "the emulated kernels are wrong: {name}");
        Ok((Arc::new(m), name))
    }
}

impl Drop for TestModel {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn open(without: Without) -> Result<Arc<dyn GraphDevice>, String> {
    open_without(&std::env::var("DRAGGY_TEST_GPU").unwrap_or_default(), without)
}

/// Without a GPU the graph runs on, the tests that need one end here, unless someone named a GPU.
fn no_gpu() -> bool {
    let missing = open(Without::default()).err();
    if let Some(e) = &missing {
        assert!(std::env::var("DRAGGY_TEST_GPU").is_err(), "{e}");
        eprintln!("skipped: {e}");
    }
    missing.is_some()
}

fn variants() -> Vec<Without> {
    let none = Without::default();
    vec![
        none,
        Without { subgroup_64: true, ..none },
        Without { float_matrix: true, ..none },
        Without { wide_attention: true, ..none },
        Without { int_matrix: true, ..none },
        Without { direct_reads: true, ..none },
        Without { mapping: true, ..none },
        Without { int_vectors: true, ..none },
        Without { float_vectors: true, ..none },
        Without { wide_vectors: true, ..none },
        Without { int_vectors: true, wide_vectors: true, ..none },
        Without { int_vectors: true, host_inputs: true, host_logits: true, ..none },
        Without { nv_hardware: true, background: true, ..none },
        Without { nv_hardware: true, background: true, half_sums: true, ..none },
        Without { nv_hardware: true, background: true, decode_vector: true, int_vectors: true, ..none },
        Without { large_groups: true, ..none },
        Without { large_groups: true, int_matrix: true, ..none },
        Without { subgroup_64: true, float_matrix: true, int_matrix: true, direct_reads: true, mapping: true, wide_vectors: true, ..none },
    ]
}

fn tokens(seed: u64, n: usize, vocab: usize) -> Vec<u32> {
    let mut rng = Rng(seed);
    (0..n).map(|_| (rng.next() % vocab as u64) as u32).collect()
}

/// Compares lists of logits. The largest gap measured is 0.046, from the different rounding of activations. A wrong
/// mask or position gives more than 1.
fn assert_close(what: &str, ours: &[Vec<f32>], theirs: &[Vec<f32>]) {
    assert_eq!(ours.len(), theirs.len());
    for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
        let norm = |v: &mut dyn Iterator<Item = f32>| v.map(|e| (e * e) as f64).sum::<f64>().sqrt();
        let off = norm(&mut a.iter().zip(b).map(|(a, b)| a - b)) / norm(&mut b.iter().copied());
        assert!(off < 0.1, "{what}: result {i} is {off:.3} away from the CPU");
    }
}

/// Logits after each of several batch sizes, then of every token of a last batch.
fn logits(model: Arc<Model>) -> Vec<Vec<f32>> {
    let mut s = Session::new(model, 1024);
    let mut out = Vec::new();
    // The sizes reach every matrix tile and pass a step in the cache length.
    for (i, n) in [1, 3, 16, 30, 60, 1, 128, 1, 200].into_iter().enumerate() {
        out.push(s.forward(&tokens(i as u64 + 1, n, SHAPE.vocab), false).unwrap());
    }
    let every = s.forward(&tokens(10, 33, SHAPE.vocab), true).unwrap();
    out.extend(every.chunks(SHAPE.vocab).map(|c| c.to_vec()));
    // Going back in the cache must give what a fresh pass gives.
    assert_eq!(s.truncate(100), 100);
    out.push(s.forward(&tokens(11, 5, SHAPE.vocab), false).unwrap());
    out
}

#[test]
fn graph_matches_the_cpu_with_and_without_card_features() {
    if no_gpu() {
        return;
    }
    let file = TestModel::new("features", SHAPE);
    let cpu = logits(file.cpu());
    for without in variants() {
        let (m, name) = file.gpu(without).unwrap();
        assert_close(&name, &logits(m), &cpu);
    }
}

#[test]
fn first_prompts_of_any_size() {
    if no_gpu() {
        return;
    }
    let file = TestModel::new("sizes", SHAPE);
    let run = |m: Arc<Model>| -> Vec<Vec<f32>> {
        let sizes = [2, 6, 15, 17, 32, 33, 64, 65, 127, 129, 255, 257, 511, 512, 513];
        let first = |n: usize| {
            let mut s = Session::new(m.clone(), 600);
            [s.forward(&tokens(n as u64, n, SHAPE.vocab), false).unwrap(), s.forward(&[5], false).unwrap()]
        };
        sizes.into_iter().flat_map(first).collect()
    };
    let cpu = run(file.cpu());
    let none = Without::default();
    let nv = Without { nv_hardware: true, background: true, ..none };
    for without in [none, nv, Without { int_matrix: true, ..none }, Without { int_matrix: true, float_matrix: true, ..none }] {
        let (m, name) = file.gpu(without).unwrap();
        assert_close(&name, &run(m), &cpu);
    }
}

#[test]
fn head_shapes_and_output_weights() {
    if no_gpu() {
        return;
    }
    let heads = |heads, heads_kv, head_dim| Shape { heads, heads_kv, head_dim, ..SHAPE };
    let mut shapes: Vec<Shape> = [(16, 1, 32), (12, 4, 64), (4, 2, 128), (16, 4, 48), (16, 2, 80), (8, 2, 96), (16, 8, 112)]
        .into_iter()
        .map(|(h, kv, dim)| heads(h, kv, dim))
        .collect();
    shapes.push(Shape { vocab: 1001, output: Some(12), ..SHAPE });
    shapes.push(Shape { vocab: 1001, output: Some(14), ..SHAPE });
    for (i, shape) in shapes.into_iter().enumerate() {
        let file = TestModel::new(&format!("shape{i}"), shape);
        let run = |m: Arc<Model>| -> Vec<Vec<f32>> {
            let mut s = Session::new(m, 400);
            [40, 1, 100, 1, 200].into_iter().map(|n| s.forward(&tokens(n as u64, n, shape.vocab), false).unwrap()).collect()
        };
        let cpu = run(file.cpu());
        let none = Without::default();
        let plain = Without { float_matrix: true, ..none };
        let nv = Without { nv_hardware: true, background: true, ..none };
        for without in [none, nv, Without { wide_attention: true, ..none }, Without { direct_reads: true, ..none }, plain] {
            let what = format!("{} heads of {} over {}", shape.heads, shape.head_dim, shape.heads_kv);
            match file.gpu(without) {
                Ok((m, name)) => assert_close(&format!("{what}, {name}"), &run(m), &cpu),
                Err(e) => assert!(shape.head_dim % 32 != 0 && e.contains("does not support"), "{what}: {e}"),
            }
        }
    }
}

/// The first time, the driver takes long to compile the kernels for NVIDIA cards.
#[test]
fn kernels_compiled_in_the_background_take_over() {
    if no_gpu() {
        return;
    }
    let file = TestModel::new("late", SHAPE);
    let prompt = tokens(3, 128, SHAPE.vocab);
    let cpu = [Session::new(file.cpu(), 128).forward(&prompt, false).unwrap()];
    let without = Without { nv_hardware: true, driver_cache: true, ..Without::default() };
    let (m, name) = file.gpu(without).unwrap();
    assert!(name.contains(" until emulated workgroup matrices "), "{name}");
    let mut s = Session::new(m, 128);
    s.set_graph_timing(Timing::Each);
    let start = Instant::now();
    for round in 0.. {
        let _ = s.truncate(0);
        assert_close(&format!("{name}, round {round}"), &[s.forward(&prompt, false).unwrap()], &cpu);
        // Only those kernels read 16-bit floats.
        if s.take_graph_times().iter().any(|t| t.name == "halve") {
            assert!(round > 0, "nothing ran before they were compiled");
            break;
        }
        // A driver that computes on the CPU took two minutes with eight cores.
        assert!(start.elapsed() < Duration::from_secs(600), "they never took over");
    }
    // A model that goes away before they are compiled doesn't wait for all of them, and leaves nothing behind.
    drop(file.gpu(without).unwrap());
}

/// A card whose driver hands out matrix elements in another order gave NaN before the check at loading.
#[test]
fn kernels_that_compute_wrongly_are_left_out() {
    if no_gpu() {
        return;
    }
    let file = TestModel::new("wrong", SHAPE);
    let (_, usual) = file.gpu(Without::default()).unwrap();
    if !usual.contains("integer matrices") {
        return eprintln!("skipped: no integer matrices");
    }
    let cpu = logits(file.cpu());
    for nv_hardware in [false, true] {
        let (m, name) = file.gpu(Without { right_order: true, nv_hardware, background: true, ..Without::default() }).unwrap();
        assert!(name.contains("integer dot products"), "{name}");
        assert_close(&name, &logits(m), &cpu);
    }
}

#[test]
fn wrong_wide_kernels_give_way_to_narrow_ones() {
    if no_gpu() {
        return;
    }
    let file = TestModel::new("wide", Shape { vocab: 1001, output: Some(14), ..SHAPE });
    let (_, usual) = file.gpu(Without::default()).unwrap();
    if usual.contains("subgroups of 8,") {
        return eprintln!("skipped: only wide kernels run on small subgroups");
    }
    let cpu = logits(file.cpu());
    for int_vectors in [false, true] {
        let (m, name) = file.gpu(Without { whole_wide: true, int_vectors, ..Without::default() }).unwrap();
        assert!(name.contains("narrow vectors"), "{name}");
        assert_close(&name, &logits(m), &cpu);
    }
}

#[test]
fn a_context_too_large_for_the_card_is_an_error() {
    if no_gpu() {
        return;
    }
    let file = TestModel::new("large", SHAPE);
    let (m, _) = file.gpu(Without::default()).unwrap();
    let e = Session::new(m, 1 << 30).forward(&[1], false).unwrap_err();
    assert!(e.to_string().contains("E3001"), "{e}");
}
