//! Paired benchmark comparison helpers (AB/BA alternating order, median, spread, ratio, and 95% bootstrap CI).

use infer_core::{Code, Error, Result};
use std::path::Path;
use std::process::Command;

const BOOTSTRAP_ITERS: usize = 2000;
const BOOTSTRAP_SEED: u64 = 0x5EED_CAFE_BABE_1234;

/// Prompt and generation throughput from one benchmark iteration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sample {
    pub prompt_tok_s: f64,
    pub gen_tok_s: f64,
}

/// Summary statistics for a single series of measurements.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summary {
    pub median: f64,
    pub min: f64,
    pub max: f64,
    pub spread: f64,
}

/// Paired comparison of candidate against baseline (`ratio = candidate / baseline`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairStats {
    pub base: Summary,
    pub cand: Summary,
    pub ratio: f64,
    pub ci_low: f64,
    pub ci_high: f64,
}

/// Deterministic xorshift64 PRNG for reproducible bootstrap intervals.
struct Rng(u64);

impl Rng {
    fn next_usize(&mut self, bound: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 as usize) % bound
    }
}

fn sorted_copy(vals: &[f64]) -> Vec<f64> {
    let mut s = vals.to_vec();
    s.sort_by(f64::total_cmp);
    s
}

fn median_of_sorted(s: &[f64]) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    let mid = s.len() / 2;
    if s.len() % 2 == 1 {
        s[mid]
    } else {
        (s[mid - 1] + s[mid]) * 0.5
    }
}

pub fn summarize(vals: &[f64]) -> Summary {
    if vals.is_empty() {
        return Summary { median: 0.0, min: 0.0, max: 0.0, spread: 0.0 };
    }
    let s = sorted_copy(vals);
    let min = s[0];
    let max = s[s.len() - 1];
    Summary { median: median_of_sorted(&s), min, max, spread: max - min }
}

/// Computes median, spread, paired ratio median, and 95% percentile bootstrap CI over paired ratios.
pub fn paired_stats(base: &[f64], cand: &[f64]) -> Option<PairStats> {
    let ratios: Vec<f64> = base.iter().zip(cand.iter()).filter(|(&b, _)| b > 0.0).map(|(&b, &c)| c / b).collect();
    if ratios.is_empty() {
        return None;
    }
    let base_sum = summarize(base);
    let cand_sum = summarize(cand);
    let ratio = median_of_sorted(&sorted_copy(&ratios));
    let mut rng = Rng(BOOTSTRAP_SEED);
    let mut boot = Vec::with_capacity(BOOTSTRAP_ITERS);
    let mut draw = Vec::with_capacity(ratios.len());
    for _ in 0..BOOTSTRAP_ITERS {
        draw.clear();
        for _ in 0..ratios.len() {
            draw.push(ratios[rng.next_usize(ratios.len())]);
        }
        draw.sort_by(f64::total_cmp);
        boot.push(median_of_sorted(&draw));
    }
    boot.sort_by(f64::total_cmp);
    let lo_idx = (BOOTSTRAP_ITERS as f64 * 0.025).floor() as usize;
    let hi_idx = ((BOOTSTRAP_ITERS as f64 * 0.975).ceil() as usize).min(BOOTSTRAP_ITERS - 1);
    Some(PairStats { base: base_sum, cand: cand_sum, ratio, ci_low: boot[lo_idx], ci_high: boot[hi_idx] })
}

/// Parses `prompt ... <val> t/s` and `generate ... <val> t/s` lines from `bench` stdout.
pub fn parse_bench_output(text: &str) -> Result<Vec<Sample>> {
    let mut prompt = Vec::new();
    let mut gen = Vec::new();
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(kind) = parts.next() else { continue };
        let tokens: Vec<&str> = parts.collect();
        if tokens.len() >= 3 && tokens[tokens.len() - 1] == "t/s" {
            if let Ok(v) = tokens[tokens.len() - 2].parse::<f64>() {
                if kind == "prompt" {
                    prompt.push(v);
                } else if kind == "generate" {
                    gen.push(v);
                }
            }
        }
    }
    let n = prompt.len().min(gen.len());
    if n == 0 {
        return Err(Error::new(Code::Invalid, "baseline output contained no prompt/generate t/s lines"));
    }
    Ok((0..n).map(|i| Sample { prompt_tok_s: prompt[i], gen_tok_s: gen[i] }).collect())
}

/// Parses a JSON baseline file containing `prompt_tok_s` and `gen_tok_s` arrays.
pub fn parse_baseline_json(text: &str) -> Result<Vec<Sample>> {
    let v: serde_json::Value = serde_json::from_str(text).map_err(|e| Error::new(Code::Invalid, format!("bad baseline JSON: {e}")))?;
    let read_arr = |key: &str| -> Result<Vec<f64>> {
        let arr =
            v.get(key).and_then(serde_json::Value::as_array).ok_or_else(|| Error::new(Code::Invalid, format!("missing '{key}' array")))?;
        arr.iter().map(|x| x.as_f64().ok_or_else(|| Error::new(Code::Invalid, format!("non-numeric entry in '{key}'")))).collect()
    };
    let prompt = read_arr("prompt_tok_s")?;
    let gen = read_arr("gen_tok_s")?;
    let n = prompt.len().min(gen.len());
    if n == 0 {
        return Err(Error::new(Code::Invalid, "baseline JSON contained no samples"));
    }
    Ok((0..n).map(|i| Sample { prompt_tok_s: prompt[i], gen_tok_s: gen[i] }).collect())
}

/// Loads baseline samples from a JSON file path or executes the baseline command once.
fn run_baseline_cmd(cmd: &str) -> Result<Vec<Sample>> {
    let out = if cfg!(windows) { Command::new("cmd").args(["/C", cmd]).output() } else { Command::new("sh").args(["-c", cmd]).output() }
        .map_err(|e| Error::new(Code::Invalid, format!("failed to launch baseline command: {e}")))?;
    if !out.status.success() {
        return Err(Error::new(Code::Invalid, format!("baseline command failed with status {}", out.status)));
    }
    parse_bench_output(&String::from_utf8_lossy(&out.stdout))
}

/// Runs alternating AB/BA pairs when `target` is a command, or compares directly against a JSON baseline file.
pub fn compare(target: &str, pairs: usize, mut run_cand: impl FnMut() -> Result<Sample>) -> Result<()> {
    let n = pairs.max(1);
    let path = Path::new(target);
    let (base, cand) = if path.is_file() {
        let text = std::fs::read_to_string(path).map_err(|e| Error::new(Code::Invalid, format!("cannot read baseline file: {e}")))?;
        let base = parse_baseline_json(&text)?;
        let mut cand = Vec::with_capacity(n);
        for _ in 0..n {
            cand.push(run_cand()?);
        }
        (base, cand)
    } else {
        let mut base = Vec::with_capacity(n);
        let mut cand = Vec::with_capacity(n);
        for i in 0..n {
            if i % 2 == 0 {
                let c = run_cand()?;
                let b = run_baseline_cmd(target)?;
                cand.push(c);
                base.push(b[0]);
            } else {
                let b = run_baseline_cmd(target)?;
                let c = run_cand()?;
                base.push(b[0]);
                cand.push(c);
            }
        }
        (base, cand)
    };
    let bp: Vec<f64> = base.iter().map(|s| s.prompt_tok_s).collect();
    let cp: Vec<f64> = cand.iter().map(|s| s.prompt_tok_s).collect();
    let bg: Vec<f64> = base.iter().map(|s| s.gen_tok_s).collect();
    let cg: Vec<f64> = cand.iter().map(|s| s.gen_tok_s).collect();
    print_stats("prompt", paired_stats(&bp, &cp));
    print_stats("generate", paired_stats(&bg, &cg));
    Ok(())
}

fn print_stats(label: &str, stats: Option<PairStats>) {
    let Some(s) = stats else {
        println!("compare {label:<8} no positive baseline samples");
        return;
    };
    println!(
        "compare {label:<8} base {:>8.1} (spread {:>6.1})  cand {:>8.1} (spread {:>6.1})  ratio {:.3}x  95% CI [{:.3}, {:.3}]",
        s.base.median, s.base.spread, s.cand.median, s.cand.spread, s.ratio, s.ci_low, s.ci_high
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summarize_computes_median_and_spread() {
        let s = summarize(&[30.0, 10.0, 20.0, 40.0]);
        assert_eq!(s.median, 25.0);
        assert_eq!(s.min, 10.0);
        assert_eq!(s.max, 40.0);
        assert_eq!(s.spread, 30.0);
        assert_eq!(summarize(&[7.5]), Summary { median: 7.5, min: 7.5, max: 7.5, spread: 0.0 });
    }

    #[test]
    fn paired_stats_reports_exact_and_bracketed_ci() {
        let exact = paired_stats(&[100.0, 100.0, 100.0, 100.0], &[200.0, 200.0, 200.0, 200.0]).unwrap();
        assert!((exact.ratio - 2.0).abs() < 1e-12);
        assert!((exact.ci_low - 2.0).abs() < 1e-12);
        assert!((exact.ci_high - 2.0).abs() < 1e-12);

        let noisy = paired_stats(&[100.0, 102.0, 98.0, 101.0, 99.0], &[150.0, 156.0, 145.0, 152.0, 149.0]).unwrap();
        assert!(noisy.ci_low <= noisy.ratio && noisy.ratio <= noisy.ci_high);
        assert!(noisy.ratio > 1.4 && noisy.ratio < 1.6);

        assert!(paired_stats(&[0.0, 0.0], &[10.0, 20.0]).is_none());
    }

    #[test]
    fn parses_bench_stdout_and_baseline_json() {
        let out = "model tiny (0.01 GiB)\nprompt    128 tok     450.5 t/s\ngenerate   64 tok      72.3 t/s\n";
        let samples = parse_bench_output(out).unwrap();
        assert_eq!(samples, vec![Sample { prompt_tok_s: 450.5, gen_tok_s: 72.3 }]);

        let json = r#"{"prompt_tok_s":[400.0,420.0],"gen_tok_s":[60.0,62.0]}"#;
        let js = parse_baseline_json(json).unwrap();
        assert_eq!(js.len(), 2);
        assert_eq!(js[1], Sample { prompt_tok_s: 420.0, gen_tok_s: 62.0 });

        assert!(parse_bench_output("nothing here").is_err());
        assert!(parse_baseline_json(r#"{"prompt_tok_s":[]}"#).is_err());
    }
}
