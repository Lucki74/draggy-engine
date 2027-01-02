//! Token generation loop shared by the CLI and the chat UI.

use crate::error::Result;
use crate::model::{Session, OPENING};
use crate::sampler::Sampler;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    EndOfText,
    MaxTokens,
    Cancelled,
    ContextFull,
}

#[derive(Debug, Clone)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub reused_tokens: usize,
    pub new_tokens: usize,
    pub prefill: Duration,
    pub decode: Duration,
    pub stop: Stop,
}

impl GenStats {
    pub fn prefill_tps(&self) -> f64 {
        (self.prompt_tokens - self.reused_tokens) as f64 / self.prefill.as_secs_f64().max(1e-9)
    }
    pub fn decode_tps(&self) -> f64 {
        self.new_tokens.saturating_sub(1) as f64 / self.decode.as_secs_f64().max(1e-9)
    }
}

/// Follows a generation and can choose its tokens.
pub trait Steer {
    /// `done` tokens of the prompt are in the cache: once before the first part is read, then after each part.
    fn progress(&mut self, _done: usize) {}
    /// Chooses the next token from the logits.
    fn pick(&mut self, sampler: &mut Sampler, logits: &mut [f32]) -> u32 {
        sampler.sample(logits)
    }
    /// Takes a chosen token that does not end the text. Returns false to stop.
    fn token(&mut self, id: u32) -> bool;
}

struct Each<F>(F);

impl<F: FnMut(u32) -> bool> Steer for Each<F> {
    fn token(&mut self, id: u32) -> bool {
        (self.0)(id)
    }
}

/// Guesses up to `k` next tokens by finding the latest earlier occurrence of the trailing
/// 3-gram (then 2-gram) of `ctx` and returning what followed it.
pub fn lookup_draft(ctx: &[u32], k: usize) -> Vec<u32> {
    for n in [3usize, 2] {
        if k == 0 || ctx.len() <= n {
            continue;
        }
        let tail = &ctx[ctx.len() - n..];
        if let Some(i) = (0..ctx.len() - n).rev().find(|&i| &ctx[i..i + n] == tail) {
            let from = i + n;
            let d: Vec<u32> = ctx[from..].iter().take(k).copied().collect();
            if !d.is_empty() {
                return d;
            }
        }
    }
    Vec::new()
}

/// The draft length that `DRAGGY_DRAFT` asks for, or 0 without a number in it.
pub fn draft_setting() -> usize {
    std::env::var("DRAGGY_DRAFT").ok().and_then(|s| s.parse().ok()).unwrap_or(0)
}

/// Like [`generate_with`] with the draft length taken from [`draft_setting`].
pub fn generate(
    sess: &mut Session,
    prompt: &[u32],
    sampler: &mut Sampler,
    max_new: usize,
    on_token: impl FnMut(u32) -> bool,
) -> Result<GenStats> {
    generate_with(sess, prompt, sampler, max_new, draft_setting(), on_token)
}

/// Prefills `prompt` (reusing any cached prefix) and samples until an end token,
/// `max_new` tokens, cancellation or a full context. `on_token` returns false to stop.
/// With `draft > 0`, prompt-lookup speculation checks up to that many guessed tokens in one
/// batched pass. Every token still comes from the sampler on the model's own logits, so the
/// result matches plain decoding up to float rounding of batched math. Models that can't take back a wrong guess run
/// without it.
pub fn generate_with(
    sess: &mut Session,
    prompt: &[u32],
    sampler: &mut Sampler,
    max_new: usize,
    draft_len: usize,
    on_token: impl FnMut(u32) -> bool,
) -> Result<GenStats> {
    sess.cancel.store(false, Ordering::Relaxed);
    generate_steered(sess, prompt, sampler, max_new, draft_len, &mut Each(on_token))
}

/// Like [`generate_with`] with a [`Steer`] in place of the callback. It leaves the cancel flag as it is, so a flag set
/// before the call stops it at once.
pub fn generate_steered(
    sess: &mut Session,
    prompt: &[u32],
    sampler: &mut Sampler,
    max_new: usize,
    draft_len: usize,
    steer: &mut dyn Steer,
) -> Result<GenStats> {
    let reused = sess.reuse_prefix(prompt);
    let t0 = Instant::now();
    steer.progress(reused);
    // prefill in slices so cancellation stays responsive
    let mut logits = Vec::new();
    let mut i = reused;
    // Linear attention can only mark the position where it is.
    let mark = if sess.cuts_ends() { prompt.len() } else { prompt.len().saturating_sub(OPENING) };
    while i < prompt.len() {
        let stop = if i < mark { mark } else { prompt.len() };
        let end = (i + sess.prefill_slice()).min(stop);
        match sess.forward_into(&prompt[i..end], false, &mut logits) {
            Ok(()) => {}
            Err(e) if e.code == crate::Code::Cancelled => {
                let t = t0.elapsed();
                return Ok(GenStats {
                    prompt_tokens: prompt.len(),
                    reused_tokens: reused,
                    new_tokens: 0,
                    prefill: t,
                    decode: Duration::ZERO,
                    stop: Stop::Cancelled,
                });
            }
            Err(e) => return Err(e),
        }
        i = end;
        steer.progress(i);
        if i == mark {
            sess.checkpoint();
        }
    }
    let draft_len = if sess.cuts_ends() { draft_len.min(sess.prefill_slice() - 1) } else { 0 };
    let prefill = t0.elapsed();
    sampler.prime(prompt);
    let t1 = Instant::now();
    let mut n = 0;
    let vocab = logits.len();
    let mut ctx = prompt.to_vec();
    let mtp_enabled = sess.has_mtp() && std::env::var_os("DRAGGY_CUDA_NO_MTP").is_none();
    let mtp_k = std::env::var("DRAGGY_MTP_K").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(1).clamp(1, 3);
    let mtp_stats = std::env::var_os("DRAGGY_MTP_STATS").is_some();
    let (mut mtp_drafted, mut mtp_accepted, mut mtp_rounds) = (0usize, 0usize, 0usize);
    let (mut rows, mut draft, mut acc, mut base, mut used_mtp) = (Vec::new(), Vec::<u32>::new(), 0usize, 0usize, false);
    let stop = loop {
        if sess.cancel.load(Ordering::Relaxed) {
            break Stop::Cancelled;
        }
        // No tokens wanted: the prompt is in the cache and that is all.
        if max_new == 0 {
            break Stop::MaxTokens;
        }
        let id = steer.pick(sampler, &mut logits);
        sampler.accept(id);
        n += 1;
        ctx.push(id);
        if sess.model.tok.is_eog(id) {
            break Stop::EndOfText;
        }
        if !steer.token(id) {
            break Stop::Cancelled;
        }
        if n >= max_new {
            break Stop::MaxTokens;
        }
        // The cache may also hold guesses that no token has confirmed, and those leave room for others.
        let used = if acc < draft.len() { base + 1 + acc } else { sess.len() };
        if used + 1 > sess.n_ctx {
            break Stop::ContextFull;
        }
        if sess.cancel.load(Ordering::Relaxed) {
            break Stop::Cancelled;
        }
        if acc < draft.len() {
            if draft[acc] == id {
                acc += 1;
                if used_mtp {
                    mtp_accepted += 1;
                }
                logits.copy_from_slice(&rows[acc * vocab..(acc + 1) * vocab]);
                continue;
            }
            if used_mtp {
                sess.mtp_restore_snap(acc, base + 1 + acc)?;
            } else {
                let _ = sess.truncate(base + 1 + acc);
            }
        }
        draft.clear();
        used_mtp = false;
        let room = sess.n_ctx.saturating_sub(sess.len() + 1);
        let guess = if mtp_enabled && room > 0 {
            let k = mtp_k.min(room);
            let mut g = Vec::with_capacity(k);
            let mut cur_tok = id;
            let base_pos = sess.len();
            for step in 0..k {
                match sess.mtp_draft(cur_tok, base_pos + step, step > 0)? {
                    Some(d) => {
                        g.push(d);
                        cur_tok = d;
                    }
                    None => break,
                }
            }
            if !g.is_empty() {
                used_mtp = true;
                mtp_drafted += g.len();
                mtp_rounds += 1;
            }
            g
        } else {
            lookup_draft(&ctx, draft_len.min(room))
        };
        let read = if guess.is_empty() {
            sess.forward_into(&[id], false, &mut logits)
        } else {
            base = sess.len();
            let mut batch = vec![id];
            batch.extend_from_slice(&guess);
            if used_mtp {
                sess.mtp_set_verify_snaps(true);
            }
            let res = sess.forward_into(&batch, true, &mut rows);
            if used_mtp {
                sess.mtp_set_verify_snaps(false);
            }
            res.map(|()| {
                logits.copy_from_slice(&rows[..vocab]);
                draft = guess;
                acc = 0;
            })
        };
        match read {
            Err(e) if e.code == crate::Code::Cancelled => break Stop::Cancelled,
            other => other?,
        }
    };
    // Guesses that were not taken leave the cache, which then holds what plain decoding leaves.
    if acc < draft.len() {
        if used_mtp {
            let _ = sess.mtp_restore_snap(acc, base + 1 + acc);
        } else {
            let _ = sess.truncate(base + 1 + acc);
        }
    }
    if mtp_stats && mtp_rounds > 0 {
        let pct = 100.0 * mtp_accepted as f64 / mtp_drafted.max(1) as f64;
        eprintln!("[mtp] rounds={mtp_rounds} drafted={mtp_drafted} accepted={mtp_accepted} ({pct:.1}%)");
    }
    Ok(GenStats { prompt_tokens: prompt.len(), reused_tokens: reused, new_tokens: n, prefill, decode: t1.elapsed(), stop })
}

#[cfg(test)]
mod tests {
    use super::lookup_draft;

    #[test]
    fn draft_follows_latest_match() {
        let ctx = [1, 2, 3, 9, 9, 1, 2, 3, 4, 5, 1, 2, 3];
        assert_eq!(lookup_draft(&ctx, 2), vec![4, 5]);
        assert_eq!(lookup_draft(&ctx, 0), Vec::<u32>::new());
        assert!(lookup_draft(&[1, 2, 3], 4).is_empty());
        assert_eq!(lookup_draft(&[7, 8, 5, 7, 8], 3), vec![5, 7, 8]);
    }
}
