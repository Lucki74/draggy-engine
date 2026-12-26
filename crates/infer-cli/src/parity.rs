//! Compares this engine against llama.cpp's llama-server on the same model:
//! tokenizer output, greedy continuation and per-step KL divergence of the
//! full next-token distribution. `run_text` compares thousands of tokens of a text instead.

use infer_core::model::Session;
use infer_core::sampler::argmax;
use infer_core::{Code, Error, Result};
use serde_json::{json, Value};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// How long llama-server may take to load a model, and to read a prompt. A model that doesn't fit into memory is read
/// from the disk again and again.
const START: Duration = Duration::from_secs(10 * 60);
const ANSWER: Duration = Duration::from_secs(30 * 60);

struct Server {
    child: Child,
    base: String,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn http_err(e: impl std::fmt::Display) -> Error {
    Error::new(Code::Backend, "llama-server request failed").with_detail(e.to_string())
}

fn post(base: &str, path: &str, body: Value) -> Result<Value> {
    ureq::post(&format!("{base}{path}")).timeout(ANSWER).send_json(body).map_err(http_err)?.into_json().map_err(http_err)
}

/// A program of llama.cpp with the model and `args`. It computes on the CPU, whatever this engine runs on. `-ngl 0` alone
/// is not enough for that, as llama.cpp then still computes long prompts on a GPU. `more` comes last, so it can change that.
fn llama(llama_dir: &Path, program: &str, model: &Path, args: &[&str], more: &str) -> Command {
    let mut c = Command::new(llama_dir.join(format!("{program}{}", std::env::consts::EXE_SUFFIX)));
    c.arg("-m").arg(model).args(["-ngl", "0", "--device", "none"]).args(args).args(more.split_whitespace());
    c
}

fn more_args() -> String {
    std::env::var("DRAGGY_PARITY_ARGS").unwrap_or_default()
}

fn cannot_start(c: &Command, e: std::io::Error) -> Error {
    Error::new(Code::NotFound, format!("cannot start {}", c.get_program().to_string_lossy())).with_detail(e.to_string())
}

fn start(llama_dir: &Path, model: &Path, n_ctx: usize) -> Result<Server> {
    let port = 18000 + (std::process::id() % 1000) as u16;
    let args = ["--port", &port.to_string(), "-c", &n_ctx.to_string(), "--no-webui", "--no-warmup", "--log-disable"];
    let mut server = llama(llama_dir, "llama-server", model, &args, &more_args());
    let child = server.stdout(Stdio::null()).stderr(Stdio::null()).spawn().map_err(|e| cannot_start(&server, e))?;
    let base = format!("http://127.0.0.1:{port}");
    let mut srv = Server { child, base: base.clone() };
    let t = Instant::now();
    loop {
        if let Ok(Some(st)) = srv.child.try_wait() {
            return Err(Error::new(Code::Backend, format!("llama-server exited early ({st})")));
        }
        if ureq::get(&format!("{base}/health")).timeout(Duration::from_secs(2)).call().is_ok() {
            return Ok(srv);
        }
        if t.elapsed() > START {
            return Err(Error::new(Code::Backend, "llama-server did not become ready"));
        }
        std::thread::sleep(Duration::from_millis(250));
    }
}

/// Full-vocabulary log-probabilities from llama.cpp for the token after `ids`. The server gives none when it picks a token
/// that is only a part of a character, so it has to pick `letter`. The probabilities are from before that.
fn reference_logprobs(base: &str, ids: &[u32], n_vocab: usize, letter: u32) -> Result<Vec<f64>> {
    let r = post(
        base,
        "/completion",
        json!({"prompt": ids, "n_predict": 1, "n_probs": n_vocab, "temperature": 0.0, "top_k": 1, "cache_prompt": true, "post_sampling_probs": false, "samplers": [], "logit_bias": [[letter, 1000]]}),
    )?;
    let top = r["completion_probabilities"][0]["top_logprobs"]
        .as_array()
        .ok_or_else(|| Error::new(Code::Backend, "llama-server returned no probabilities").with_detail(r.to_string()))?;
    let mut lp = vec![f64::NEG_INFINITY; n_vocab];
    for e in top {
        if let (Some(id), Some(l)) = (e["id"].as_u64(), e["logprob"].as_f64()) {
            if (id as usize) < n_vocab {
                lp[id as usize] = l;
            }
        }
    }
    Ok(lp)
}

fn log_softmax(l: &[f32]) -> Vec<f64> {
    let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = l.iter().map(|v| (*v as f64 - mx).exp()).sum();
    let ls = sum.ln() + mx;
    l.iter().map(|v| *v as f64 - ls).collect()
}

pub fn run(model_path: &Path, llama_dir: &Path, prompt: &str, steps: usize, max_kl: f64) -> Result<()> {
    let m = crate::load_model(model_path)?;
    let ids = m.tok.encode(prompt, true, true);
    let srv = start(llama_dir, model_path, (ids.len() + steps + 1).max(2048))?;

    // tokenizer parity
    let r = post(&srv.base, "/tokenize", json!({"content": prompt, "add_special": true, "parse_special": true}))?;
    let theirs: Vec<u32> =
        r["tokens"].as_array().map(|a| a.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect()).unwrap_or_default();
    let tok_ok = theirs == ids;
    println!("tokenizer  {}  ({} tokens)", if tok_ok { "match" } else { "MISMATCH" }, ids.len());
    if !tok_ok {
        println!("  ours   {ids:?}\n  theirs {theirs:?}");
    }

    let letter = m.tok.encode("a", false, false).first().copied().unwrap_or(0);
    let mut s = Session::whole(m.clone(), ids.len() + steps + 1);
    let mut seq = ids.clone();
    let mut logits = s.forward(&ids, false)?;
    let (mut kl_sum, mut kl_max, mut same, mut near) = (0f64, 0f64, 0usize, 0usize);
    for step in 0..steps {
        let ours = log_softmax(&logits);
        let theirs = reference_logprobs(&srv.base, &seq, m.hp.n_vocab, letter)?;
        let mut kl = 0.0;
        for (p, q) in theirs.iter().zip(&ours) {
            if p.is_finite() {
                kl += p.exp() * (p - q);
            }
        }
        let top_ours = argmax(&logits);
        let top_theirs = theirs.iter().enumerate().fold(0, |b, (i, v)| if *v > theirs[b] { i } else { b }) as u32;
        let gap = theirs[top_theirs as usize] - theirs[top_ours as usize];
        // Another token than llama.cpp's passes as a near tie when llama.cpp rates the two within 0.1 nats, or when
        // the whole distribution matches closely.
        let how = match top_ours == top_theirs {
            true => {
                same += 1;
                String::new()
            }
            false if gap < 0.1 || kl < 0.02 => {
                near += 1;
                format!("  near tie, {gap:.3} nats apart")
            }
            false => format!("  DIFFERENT, {gap:.3} nats apart"),
        };
        kl_sum += kl;
        kl_max = kl_max.max(kl);
        println!("step {step:>3}  kl {kl:>10.6}  ours {top_ours:>6}  theirs {top_theirs:>6}{how}");
        seq.push(top_ours);
        if step + 1 < steps {
            logits = s.forward(&[top_ours], false)?;
        }
    }
    let mean = kl_sum / steps.max(1) as f64;
    println!("greedy agreement {same}/{steps} the same, {near} near ties   mean KL {mean:.6}   max KL {kl_max:.6}");
    if !tok_ok || same + near != steps || mean > max_kl {
        return Err(Error::new(Code::Invalid, "parity check failed"));
    }
    println!("parity ok");
    Ok(())
}

/// Tokens per piece of text; the second half of each is compared.
const PIECE: usize = 512;
/// llama-perplexity keeps no probability more than this many nats below the top one.
const FLOOR: f64 = -16.0;

/// Next-token log-probabilities as llama-perplexity writes them with `--kl-divergence-base`:
/// a header, the token ids, then rows of 16-bit steps from a minimum.
struct Reference {
    n_vocab: usize,
    tokens: Vec<u32>,
    rows: Vec<u8>,
}

impl Reference {
    fn parse(data: Vec<u8>) -> Option<Reference> {
        let word = |i: usize| Some(u32::from_le_bytes(data.get(8 + i * 4..12 + i * 4)?.try_into().ok()?));
        if !data.starts_with(b"_logits_") {
            return None;
        }
        let (n_ctx, n_vocab, pieces) = (word(0)? as usize, word(1)? as usize, word(2)? as usize);
        let n = n_ctx.checked_mul(pieces)?;
        let tokens = (0..n).map(|i| word(3 + i)).collect::<Option<Vec<_>>>()?;
        let rows = data.get(20 + n * 4..)?.to_vec();
        let r = Reference { n_vocab, tokens, rows };
        (n_ctx == PIECE && r.rows.len() == pieces * (PIECE / 2 - 1) * r.row_bytes()).then_some(r)
    }

    fn row_bytes(&self) -> usize {
        (self.n_vocab.next_multiple_of(2) + 4) * 2
    }

    fn row(&self, i: usize) -> Vec<f64> {
        let b = &self.rows[i * self.row_bytes()..(i + 1) * self.row_bytes()];
        let f = |o: usize| f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) as f64;
        let (scale, min) = (f(0), f(4));
        b[8..].chunks_exact(2).take(self.n_vocab).map(|c| scale * u16::from_le_bytes([c[0], c[1]]) as f64 + min).collect()
    }
}

#[derive(Default)]
struct Tally {
    kl: Vec<f64>,
    same_top: usize,
}

impl Tally {
    fn add(&mut self, theirs: &[f64], logits: &[f32]) {
        let ours = log_softmax(logits);
        self.kl.push(theirs.iter().zip(&ours).filter(|(p, _)| **p > FLOOR).map(|(p, q)| p.exp() * (p - q)).sum());
        let top = theirs.iter().enumerate().fold(0, |b, (i, v)| if *v > theirs[b] { i } else { b });
        self.same_top += (top as u32 == argmax(logits)) as usize;
    }

    fn mean(&self) -> f64 {
        self.kl.iter().sum::<f64>() / self.kl.len().max(1) as f64
    }

    fn print(&mut self, name: &str) {
        self.kl.sort_by(f64::total_cmp);
        let at = |q: f64| self.kl[((self.kl.len() - 1) as f64 * q) as usize];
        println!(
            "{name:<10} {} tokens   same top choice {:.2}%   mean KL {:.6}   median {:.6}   99% {:.6}   max {:.6}",
            self.kl.len(),
            self.same_top as f64 * 100.0 / self.kl.len() as f64,
            self.mean(),
            at(0.5),
            at(0.99),
            at(1.0)
        );
    }
}

/// Compares next-token distributions over `pieces` pieces of a text, once with the tokens
/// evaluated in batches and once one at a time, because backends use different kernels for each.
pub fn run_text(model_path: &Path, llama_dir: &Path, text: &Path, pieces: usize, max_kl: f64) -> Result<()> {
    let m = crate::load_model(model_path)?;
    let base = std::env::temp_dir().join(format!("draggy-parity-{}.bin", std::process::id()));
    let args = ["-c", &PIECE.to_string(), "--chunks", &pieces.to_string()];
    let mut perplexity = llama(llama_dir, "llama-perplexity", model_path, &args, &more_args());
    let out = perplexity.arg("-f").arg(text).arg("--kl-divergence-base").arg(&base).output();
    let data = std::fs::read(&base);
    let _ = std::fs::remove_file(&base);
    let out = out.map_err(|e| cannot_start(&perplexity, e))?;
    let theirs = data.ok().and_then(Reference::parse).filter(|r| r.n_vocab == m.hp.n_vocab);
    let theirs = theirs.ok_or_else(|| {
        // It checks no write, so with a full disk or quota it ends as usual and leaves a file that is too short.
        let why = match out.status.success() {
            true => format!("llama-perplexity wrote no usable probabilities. Is there room in {}?", std::env::temp_dir().display()),
            false => format!("llama-perplexity failed ({})", out.status),
        };
        Error::new(Code::Backend, why).with_detail(String::from_utf8_lossy(&out.stderr).into_owned())
    })?;

    let (mut batched, mut single) = (Tally::default(), Tally::default());
    let (half, per_piece) = (PIECE / 2, PIECE / 2 - 1);
    for (p, toks) in theirs.tokens.chunks(PIECE).enumerate() {
        let mut toks = toks.to_vec();
        if let (true, Some(bos)) = (m.tok.add_bos, m.tok.bos) {
            toks[0] = bos;
        }
        let mut s = Session::whole(m.clone(), PIECE);
        s.forward(&toks[..half], false)?;
        let all = s.forward(&toks[half..PIECE - 1], true)?;
        let kept = s.truncate(half);
        if kept < half {
            s.forward(&toks[kept..half], false)?;
        }
        for (i, logits) in all.chunks(m.hp.n_vocab).enumerate() {
            let want = theirs.row(p * per_piece + i);
            batched.add(&want, logits);
            single.add(&want, &s.forward(&[toks[half + i]], false)?);
        }
    }
    batched.print("batched");
    single.print("one by one");
    if batched.mean().max(single.mean()) > max_kl {
        return Err(Error::new(Code::Invalid, "parity check failed"));
    }
    println!("parity ok");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llama_cpp_stays_off_the_gpu_unless_told() {
        let c = llama(Path::new("bin"), "llama-server", Path::new("a b.gguf"), &["-c", "512"], " --device  Vulkan0 ");
        let args: Vec<_> = c.get_args().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(args, ["-m", "a b.gguf", "-ngl", "0", "--device", "none", "-c", "512", "--device", "Vulkan0"]);
    }

    #[test]
    fn reference_rows_decode() {
        let n_vocab = 3usize;
        let mut d = b"_logits_".to_vec();
        for w in [PIECE as u32, n_vocab as u32, 1] {
            d.extend(w.to_le_bytes());
        }
        d.extend((0..PIECE as u32).flat_map(|t| t.to_le_bytes()));
        for _ in 0..PIECE / 2 - 1 {
            d.extend(0.5f32.to_le_bytes());
            d.extend((-4f32).to_le_bytes());
            d.extend([0u16, 2, 7, 0].iter().flat_map(|v| v.to_le_bytes()));
        }
        assert!(Reference::parse(d[..d.len() - 1].to_vec()).is_none());
        let r = Reference::parse(d).unwrap();
        assert_eq!(r.tokens[5], 5);
        assert_eq!(r.row(3), vec![-4.0, -3.0, -0.5]);
    }
}
