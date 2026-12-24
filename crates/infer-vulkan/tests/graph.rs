//! Checks on the whole-token Vulkan graph. The comparison with the CPU makes its own small model
//! and skips on machines without a GPU the graph runs on. `DRAGGY_TEST_GPU` names the GPU to use, by its number or a
//! part of its name. Then a missing one is an error. `scripts/lavapipe-test.sh` does that with a driver that needs no GPU.
#![cfg(not(target_os = "macos"))]

use infer_core::error::Code;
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

/// GGUF ids of the weight types the graph has kernels for.
const F32: u32 = 0;
const Q8_0: u32 = 8;
const Q4_K: u32 = 12;
const Q5_K: u32 = 13;
const Q6_K: u32 = 14;
const BF16: u32 = 30;

/// What differs between the test models.
#[derive(Clone, Copy)]
struct Shape {
    heads: usize,
    heads_kv: usize,
    head_dim: usize,
    vocab: usize,
    /// The type of separate output weights.
    output: Option<u32>,
    /// The types in each layer: queries, keys, values, attention output, gate, up and down.
    types: [[u32; 7]; N_LAYER],
    /// Experts in each layer, and how many of them a token uses. Without any, the layers have a dense network.
    experts: usize,
    used: usize,
}

const SHAPE: Shape = Shape {
    heads: 8,
    heads_kv: 2,
    head_dim: 64,
    vocab: 1000,
    output: None,
    types: [[Q4_K, Q4_K, Q6_K, Q4_K, Q4_K, Q4_K, Q6_K], [Q4_K; 7]],
    experts: 0,
    used: 0,
};
/// A token uses all experts, as rounding could turn the choice between two that are almost equal.
const EXPERTS: Shape = Shape { experts: 4, used: 4, ..SHAPE };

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

thread_local! {
    /// Weights as before, and all weights as floats.
    static DIAG: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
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
    fn weights(&mut self, ty: u32, elements: usize) -> Vec<u8> {
        let scale = |v: f32| half::f16::from_f32(v).to_le_bytes();
        let mut out = Vec::new();
        match ty {
            F32 | BF16 => {
                for _ in 0..elements {
                    let v = ((self.next() >> 24) as u16 as f32 / 65536.0 - 0.5) * 0.15;
                    out.extend(&v.to_le_bytes()[if ty == BF16 { 2 } else { 0 }..]);
                }
            }
            Q8_0 => {
                for _ in 0..elements / 32 {
                    out.extend(scale(6e-4));
                    out.extend(self.bytes(32));
                }
            }
            Q4_K | Q5_K => {
                // Of 4 or 5 bits, less half of the largest number.
                let (d, half, bytes) = if ty == Q4_K { (3e-4, 7.5, 128) } else { (1.5e-4, 15.5, 160) };
                for _ in 0..elements / 256 {
                    out.extend(scale(d));
                    out.extend(scale(d * half));
                    if DIAG.get().0 {
                        out.extend(self.bytes(12).iter().map(|b| 16 + b % 32));
                    } else {
                        // Eight scales of 6 bits and eight offsets close to them. The upper two bits of the last four are
                        // in the bytes of the first four.
                        let scales: Vec<u8> = self.bytes(8).iter().map(|b| 18 + b % 28).collect();
                        let offsets: Vec<u8> = self.bytes(8).iter().zip(&scales).map(|(b, s)| s - 2 + b % 5).collect();
                        for v in [&scales, &offsets] {
                            out.extend((0..4).map(|i| v[i] | v[i + 4] >> 4 << 6));
                        }
                        out.extend((0..4).map(|i| scales[i + 4] & 15 | offsets[i + 4] << 4));
                    }
                    out.extend(self.bytes(bytes));
                }
            }
            Q6_K => {
                for _ in 0..elements / 256 {
                    out.extend(self.bytes(192));
                    out.extend(self.bytes(16).iter().map(|b| b % 64));
                    out.extend(scale(8e-5));
                }
            }
            _ => panic!("no weights of type {ty}"),
        }
        out
    }
}

fn text(v: &mut Vec<u8>, s: &str) {
    v.extend((s.len() as u64).to_le_bytes());
    v.extend(s.as_bytes());
}

/// A Llama-shaped GGUF with random weights.
fn model_file(shape: Shape) -> Vec<u8> {
    let n_vocab = shape.vocab;
    let mut rng = Rng(0x9e3779b97f4a7c15);
    let mut tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = Vec::new();
    let ones = |rng: &mut Rng| (0..N_EMBD).flat_map(|_| (0.5 + (rng.next() % 1000) as f32 / 1000.0).to_le_bytes()).collect();
    tensors.push(("token_embd.weight".into(), vec![N_EMBD, n_vocab], Q6_K, rng.weights(Q6_K, N_EMBD * n_vocab)));
    if let Some(ty) = shape.output {
        tensors.push(("output.weight".into(), vec![N_EMBD, n_vocab], ty, rng.weights(ty, N_EMBD * n_vocab)));
    }
    tensors.push(("output_norm.weight".into(), vec![N_EMBD], 0, ones(&mut rng)));
    for (i, types) in shape.types.into_iter().enumerate() {
        for norm in ["attn_norm", "ffn_norm"] {
            tensors.push((format!("blk.{i}.{norm}.weight"), vec![N_EMBD], 0, ones(&mut rng)));
        }
        let (q, kv) = (shape.heads * shape.head_dim, shape.heads_kv * shape.head_dim);
        let of_experts = |name: &str| shape.experts > 0 && name.starts_with("ffn_");
        if shape.experts > 0 {
            let router = (0..N_EMBD * shape.experts).flat_map(|_| ((rng.next() % 2001) as f32 / 1e4 - 0.1).to_le_bytes()).collect();
            tensors.push((format!("blk.{i}.ffn_gate_inp.weight"), vec![N_EMBD, shape.experts], 0, router));
        }
        let mats = [
            ("attn_q", N_EMBD, q),
            ("attn_k", N_EMBD, kv),
            ("attn_v", N_EMBD, kv),
            ("attn_output", q, N_EMBD),
            ("ffn_gate", N_EMBD, N_FF),
            ("ffn_up", N_EMBD, N_FF),
            ("ffn_down", N_FF, N_EMBD),
        ];
        for ((name, cols, rows), ty) in mats.into_iter().zip(types) {
            let (name, dims) = match of_experts(name) {
                true => (format!("{name}_exps"), vec![cols, rows, shape.experts]),
                false => (name.into(), vec![cols, rows]),
            };
            let data = rng.weights(ty, dims.iter().product());
            tensors.push((format!("blk.{i}.{name}.weight"), dims, ty, data));
        }
    }

    if DIAG.get().1 {
        for (name, dims, ty, data) in &mut tensors {
            if *ty != F32 && name != "token_embd.weight" {
                let mut v = vec![0f32; dims.iter().product()];
                infer_core::quant::dequantize_row(infer_core::quant::GgmlType::from_id(*ty).unwrap(), data, &mut v);
                *data = v.iter().flat_map(|v| v.to_le_bytes()).collect();
                *ty = F32;
            }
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
        ("expert_count", shape.experts),
        ("expert_used_count", shape.used),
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

/// Compares a model with the CPU, with and without some features of the card.
fn compare_types(name: &str, types: [[u32; 7]; N_LAYER], output: u32, without: &[Without]) {
    if no_gpu() {
        return;
    }
    let file = TestModel::new(name, Shape { types, output: Some(output), ..SHAPE });
    let cpu = logits(file.cpu());
    for without in without {
        let (m, how) = file.gpu(*without).unwrap();
        assert_close(&format!("{name}, {how}"), &logits(m), &cpu);
    }
}

#[test]
fn float_weights_match_the_cpu() {
    let none = Without::default();
    for (name, ty) in [("f32", F32), ("bf16", BF16)] {
        compare_types(name, [[ty; 7]; N_LAYER], ty, &[none, Without { subgroup_64: true, wide_vectors: true, ..none }]);
    }
}

#[test]
fn q8_0_and_q5_k_weights_match_the_cpu() {
    let none = Without::default();
    for (name, ty) in [("q8_0", Q8_0), ("q5_k", Q5_K)] {
        compare_types(name, [[ty; 7]; N_LAYER], ty, &[none, Without { int_matrix: true, wide_vectors: true, ..none }]);
    }
}

/// Matrices that share their activations but read them in different forms.
#[test]
fn a_mix_of_weight_types_matches_the_cpu() {
    let types = [[Q8_0, BF16, Q4_K, Q5_K, F32, Q6_K, BF16], [F32, Q5_K, Q8_0, BF16, Q4_K, F32, Q8_0]];
    let none = Without::default();
    let nv = Without { nv_hardware: true, background: true, ..none };
    compare_types("mix", types, Q5_K, &[none, Without { int_matrix: true, ..none }, nv]);
}

/// With no weights of a type they know, the kernels for NVIDIA cards are not compiled in the background.
#[test]
fn cards_from_nvidia_use_the_usual_kernels_for_other_types() {
    if no_gpu() {
        return;
    }
    let file = TestModel::new("usual", Shape { types: [[Q8_0; 7], [F32; 7]], output: Some(BF16), ..SHAPE });
    let mut m = Model::load(&file.0).unwrap();
    let name = m.use_graph(open(Without { nv_hardware: true, background: true, ..Without::default() }).unwrap().as_ref()).unwrap();
    assert!(!name.contains("workgroup matrices"), "{name}");
    assert_close(&name, &logits(Arc::new(m)), &logits(file.cpu()));
}

#[test]
fn experts_on_the_cpu_match_a_model_that_runs_there_as_a_whole() {
    if no_gpu() {
        return;
    }
    let file = TestModel::new("experts", EXPERTS);
    let cpu = logits(file.cpu());
    let none = Without::default();
    for without in [
        none,
        Without { int_matrix: true, float_matrix: true, ..none },
        Without { int_vectors: true, host_inputs: true, host_logits: true, ..none },
        Without { nv_hardware: true, background: true, ..none },
    ] {
        let (m, name) = file.gpu(without).unwrap();
        assert!(name.contains("experts on the CPU"), "{name}");
        assert_close(&name, &logits(m), &cpu);
    }
}

/// The lines about experts of a session that reads some prompts, by position and layer.
fn experts_used(m: Arc<Model>, name: &str) -> Vec<(Vec<usize>, Vec<usize>)> {
    let path = std::env::temp_dir().join(format!("draggy-graph-used-{name}-{}.txt", std::process::id()));
    let mut s = Session::new(m, 256);
    s.log_experts(std::fs::File::create(&path).unwrap());
    for n in [5, 1, 40] {
        s.forward(&tokens(n as u64, n, SHAPE.vocab), false).unwrap();
    }
    let lines = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let numbers = |l: &str| l.split(' ').map(|n| n.parse().unwrap()).collect::<Vec<usize>>();
    lines.lines().map(|l| (numbers(l)[..2].to_vec(), numbers(l)[2..].to_vec())).collect()
}

#[test]
fn a_session_writes_down_the_experts_beside_the_graph() {
    if no_gpu() {
        return;
    }
    let file = TestModel::new("used", Shape { experts: 8, used: 2, ..SHAPE });
    let (cpu, ours) = (experts_used(file.cpu(), "cpu"), experts_used(file.gpu(Without::default()).unwrap().0, "graph"));
    // The last layer computes only the last token of each prompt.
    let last = [4, 5, 45];
    let want: Vec<_> = cpu.iter().filter(|(at, _)| at[1] + 1 < N_LAYER || last.contains(&at[0])).collect();
    assert!(want.len() == 46 + 3 && ours.len() == want.len());
    assert!(ours.iter().zip(&want).all(|(a, b)| a.0 == b.0 && a.1.len() == 2));
    // Rounding may turn a choice between two experts that are almost equal.
    let same = ours.iter().zip(&want).filter(|(a, b)| a.1 == b.1).count();
    assert!(same >= 45, "{same} of 49");
}

#[test]
fn a_run_cancelled_between_layers_can_be_repeated() {
    if no_gpu() {
        return;
    }
    let m = TestModel::new("cancel", EXPERTS).gpu(Without::default()).unwrap().0;
    let mut s = Session::new(m.clone(), 1024);
    let prompt = tokens(1, 512, SHAPE.vocab);
    let work = |s: &Session| s.graph_stats().unwrap().dispatches;
    let want = s.forward(&prompt, false).unwrap();
    let whole = work(&s);
    let start = Instant::now();
    assert_eq!(s.truncate(0), 0);
    s.forward(&prompt, false).unwrap();
    let took = start.elapsed();
    let mut between = 0;
    for part in 1..10 {
        assert_eq!(s.truncate(0), 0);
        let (before, cancel) = (work(&s), s.cancel.clone());
        let later = std::thread::spawn(move || {
            std::thread::sleep(took * part / 10);
            cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        });
        let done = s.forward(&prompt, false);
        later.join().unwrap();
        s.cancel.store(false, std::sync::atomic::Ordering::Relaxed);
        if let Err(e) = done {
            assert!(e.code == Code::Cancelled && s.is_empty(), "{e}");
            between += (work(&s) - before < whole) as usize;
        }
        assert_eq!(s.truncate(0), 0);
        assert_close("after a cancelled run", &[s.forward(&prompt, false).unwrap()], std::slice::from_ref(&want));
    }
    assert!(between > 0, "no run ended between two layers");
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
    shapes.push(Shape { vocab: 1001, output: Some(Q4_K), ..SHAPE });
    shapes.push(Shape { vocab: 1001, output: Some(Q6_K), ..SHAPE });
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
    let file = TestModel::new("wide", Shape { vocab: 1001, output: Some(Q6_K), ..SHAPE });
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

/// Prints how far the CPU and the graph are from exact float weights.
#[test]
fn distances_from_float_weights() {
    use std::io::Write;
    if no_gpu() {
        return;
    }
    let norm = |v: &mut dyn Iterator<Item = f32>| v.map(|e| (e * e) as f64).sum::<f64>().sqrt();
    let off = |a: &[f32], b: &[f32]| norm(&mut a.iter().zip(b).map(|(a, b)| a - b)) / norm(&mut b.iter().copied());
    let cpu = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let line = |k: &str| cpu.lines().find(|l| l.starts_with(k)).unwrap_or_default().to_string();
    let flags: Vec<_> = line("flags").split(' ').filter(|f| f.contains("vnni") || *f == "avx512f").map(String::from).collect();
    // Not through the output that tests keep for themselves.
    let say = |s: String| writeln!(std::io::stderr(), "D {s}").unwrap();
    say(format!("{} {flags:?}", line("model name")));
    let only = std::env::var("DIAG_ONLY").unwrap_or_default();
    for (name, ty, before) in [
        ("q5_k-before", Q5_K, true),
        ("q4_k-before", Q4_K, true),
        ("q5_k", Q5_K, false),
        ("q4_k", Q4_K, false),
        ("q6_k", Q6_K, false),
        ("q8_0", Q8_0, false),
        ("bf16", BF16, false),
    ] {
        if !only.is_empty() && !only.split(',').any(|o| o == name) {
            continue;
        }
        let shape = Shape { types: [[ty; 7]; N_LAYER], output: Some(ty), ..SHAPE };
        DIAG.set((before, true));
        let exact = logits(TestModel::new(&format!("d-{name}-plain"), shape).cpu());
        DIAG.set((before, false));
        let file = TestModel::new(&format!("d-{name}"), shape);
        let cpu = logits(file.cpu());
        let gpu = logits(file.gpu(Without::default()).unwrap().0);
        let again = logits(file.gpu(Without::default()).unwrap().0);
        let show = |what: &str, a: &[Vec<f32>], b: &[Vec<f32>]| {
            let v: Vec<f64> = a.iter().zip(b).map(|(a, b)| off(a, b)).collect();
            let top = (0..v.len()).max_by(|a, b| v[*a].total_cmp(&v[*b])).unwrap();
            format!("{what} max {:.4} (result {top}) mean {:.4} result 20 {:.4}", v[top], v.iter().sum::<f64>() / v.len() as f64, v[20])
        };
        say(format!(
            "{name}: {}; {}; {}; same twice {}",
            show("cpu-exact", &cpu, &exact),
            show("graph-exact", &gpu, &exact),
            show("graph-cpu", &gpu, &cpu),
            gpu == again
        ));
    }
}
