//! The kernels for one token, made for two to eight. They read the weights once for all of them, so such a pass takes
//! little longer than one token. The kernels for many tokens compute at least 16 and take twice as long. Loading does not
//! wait for these: the first pass of a size has another thread compile and check its kernels, and passes of that size use
//! the kernels for many tokens until then, or for good when the check fails.

use super::vk::Pipeline;
use super::{check, vector_kernels, List, Net, Tiles, VectorKind};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

/// The most tokens these kernels take, as in llama.cpp.
const MOST: usize = 8;
/// The same beside the kernels for NVIDIA cards, whose smallest ones llama.cpp prefers from five tokens on.
const MOST_NV: usize = 4;
/// On an RTX 4070, models at least `WIDE` values wide still gain at five and six tokens, and narrower ones do not.
const MOST_NV_WIDE: usize = 6;
const WIDE: usize = 3072;

/// The most tokens for a model of this width, with or without the kernels for NVIDIA cards.
fn most(nv: bool, n_embd: usize) -> usize {
    match nv {
        true if n_embd >= WIDE => MOST_NV_WIDE,
        true => MOST_NV,
        false => MOST,
    }
}

/// A plain product or one plus the residual, and one that goes to the cache.
type Pair = (Arc<Pipeline>, Arc<Pipeline>);

/// The kernels for passes of one size.
pub struct Few {
    pub tokens: usize,
    by_kind: HashMap<VectorKind, Pair>,
}

impl Few {
    fn new(net: &Net, tokens: usize, stop: &AtomicBool) -> Result<Few, String> {
        let list = List::new(&net.gpu, &net.traits);
        // One token too few leaves the last one out, which the check must find.
        let n = tokens as u32 - net.traits.few_short as u32;
        let kinds = net.kernels.vectors.keys();
        let by_kind = kinds.map(|kind| Ok((*kind, vector_kernels(&list, *kind, n)?))).collect::<Result<_, String>>()?;
        // Half of the cores, as the model is running and one of its threads waits for the GPU.
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get() / 2).clamp(1, 8);
        list.compile(threads, stop)?;
        Ok(Few { tokens, by_kind })
    }

    pub fn get(&self, kind: VectorKind) -> &Pair {
        &self.by_kind[&kind]
    }
}

#[derive(Default)]
struct Size {
    ready: Arc<OnceLock<Few>>,
    begun: OnceLock<Mutex<Option<JoinHandle<()>>>>,
}

/// Makes the kernels of a model for each size of pass when the first one comes. Dropping it ends its threads, which takes
/// until the kernels being compiled are done.
#[derive(Default)]
pub struct Maker {
    /// From two tokens on.
    sizes: [Size; MOST - 1],
    stop: Arc<AtomicBool>,
}

impl Maker {
    /// The kernels for a pass of `n` tokens if they are ready and better than `tiles`. Starts making them if nothing has.
    pub fn get(&self, net: &Arc<Net>, tiles: &Tiles, n: usize) -> Option<&Few> {
        if !(2..=most(tiles.traits.nv_matrix, net.n_embd)).contains(&n) || !net.traits.few_tokens {
            return None;
        }
        let size = &self.sizes[n - 2];
        let thread = size.begun.get_or_init(|| {
            let (ready, stop, net) = (size.ready.clone(), self.stop.clone(), net.clone());
            let made = std::thread::Builder::new().name("few tokens".into()).spawn(move || make(&ready, &stop, &net, n));
            Mutex::new(made.inspect_err(|e| log::warn!("no thread for kernels: {e}")).ok())
        });
        if !net.traits.background {
            join(thread);
        }
        size.ready.get()
    }
}

impl Drop for Maker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.sizes.iter().filter_map(|s| s.begun.get()).for_each(join);
    }
}

fn join(thread: &Mutex<Option<JoinHandle<()>>>) {
    if let Some(t) = thread.lock().unwrap_or_else(PoisonError::into_inner).take() {
        let _ = t.join();
    }
}

fn make(ready: &OnceLock<Few>, stop: &AtomicBool, net: &Net, n: usize) {
    let (start, name) = (Instant::now(), &net.traits.name);
    let few = match Few::new(net, n, stop) {
        Ok(few) => few,
        Err(_) if stop.load(Ordering::Relaxed) => return,
        Err(e) => return log::warn!("{name} cannot compile the kernels for {n} tokens ({e}); using others"),
    };
    if stop.load(Ordering::Relaxed) {
        return;
    }
    match check::few(net, &few) {
        Ok(None) => {
            log::debug!("kernels: {} ms until those for {n} tokens took over", start.elapsed().as_millis());
            let _ = ready.set(few);
        }
        Ok(Some(wrong)) => log::warn!("{name} computes {} wrongly in a pass of {n}; using other kernels", wrong.what()),
        Err(e) => log::error!("the check of the kernels for {n} tokens failed: {e}"),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_wide_models_take_more_tokens_beside_the_kernels_for_nvidia_cards() {
        assert_eq!([2048, 3072, 4096].map(|width| super::most(true, width)), [4, 6, 6]);
        assert_eq!([2048, 4096].map(|width| super::most(false, width)), [8, 8]);
    }
}
