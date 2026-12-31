//! The matrix kernels for NVIDIA cards, whose driver takes half a minute to compile them the first time. That happens
//! on other threads while the model already answers with the usual kernels. The new ones take over once they are
//! compiled and the check found them right. Later loads get them from the driver's cache in milliseconds and wait.

use super::vk::{Gpu, Traits};
use super::{check, Net, Tiles};
use infer_core::quant::GgmlType;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Compiling,
    /// Compiled, and waiting for a model to check them with.
    Compiled,
    Checking,
    /// Ready, or given up.
    Done,
}

struct Shared {
    stage: Mutex<Stage>,
    changed: Condvar,
    stop: AtomicBool,
    ready: OnceLock<Tiles>,
}

impl Shared {
    fn set(&self, stage: Stage) {
        *self.stage.lock().unwrap_or_else(PoisonError::into_inner) = stage;
        self.changed.notify_all();
    }
}

/// The kernels once they are ready.
#[derive(Clone)]
pub struct Slot(Arc<Shared>);

impl Slot {
    pub fn get(&self) -> Option<&Tiles> {
        self.0.ready.get()
    }
}

/// The threads that compile the kernels. Dropping it ends them, which takes until the kernels being compiled are done.
pub struct Late {
    shared: Arc<Shared>,
    /// Lends the model for a check, or gives it for all further ones.
    nets: Option<Sender<(Arc<Net>, bool)>>,
    thread: Option<JoinHandle<()>>,
    /// The kernels in words.
    pub what: String,
}

impl Late {
    pub fn start(gpu: &Arc<Gpu>, t: &Traits, types: Vec<GgmlType>, q8_nv: bool) -> Result<Late, String> {
        let shared = Arc::new(Shared {
            stage: Mutex::new(Stage::Compiling),
            changed: Condvar::new(),
            stop: AtomicBool::new(false),
            ready: OnceLock::new(),
        });
        let (nets, from) = channel();
        let (what, s, gpu, t) = (t.matrices(), shared.clone(), gpu.clone(), t.clone());
        let work = move || {
            let done = Done(s);
            make(&done.0, &gpu, t, &types, q8_nv, &from);
        };
        let thread = std::thread::Builder::new().name("kernels".into()).spawn(work).map_err(|e| format!("no thread for kernels: {e}"))?;
        Ok(Late { shared, nets: Some(nets), thread: Some(thread), what })
    }

    pub fn slot(&self) -> Slot {
        Slot(self.shared.clone())
    }

    /// Whether the kernels may still take over.
    pub fn pending(&self) -> bool {
        *self.shared.stage.lock().unwrap_or_else(PoisonError::into_inner) != Stage::Done
    }

    /// Has the kernels checked with `net` if they are compiled, or with `wait` as soon as they are, and waits for the
    /// result. Nothing holds `net` afterwards.
    pub fn settle(&self, net: &Arc<Net>, wait: bool) {
        let mut stage = self.shared.stage.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            match *stage {
                Stage::Done => return,
                Stage::Compiling if !wait => return,
                Stage::Compiled => {
                    *stage = Stage::Checking;
                    self.send(net, false);
                }
                Stage::Compiling | Stage::Checking => {}
            }
            stage = self.shared.changed.wait(stage).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Leaves `net` with the kernels that are not compiled yet.
    pub fn give(&self, net: &Arc<Net>) {
        self.send(net, true);
    }

    fn send(&self, net: &Arc<Net>, keep: bool) {
        // It fails when the thread has ended, which then needs no model.
        let _ = self.nets.as_ref().expect("taken only by drop").send((net.clone(), keep));
    }
}

impl Drop for Late {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        self.nets = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Wakes who waits for the kernels when their thread ends, however it does.
struct Done(Arc<Shared>);

impl Drop for Done {
    fn drop(&mut self) {
        self.0.set(Stage::Done);
    }
}

fn make(shared: &Shared, gpu: &Arc<Gpu>, mut t: Traits, types: &[GgmlType], q8_nv: bool, nets: &Receiver<(Arc<Net>, bool)>) {
    let start = Instant::now();
    let mut kept = None;
    loop {
        // Half of the cores, as the model may be running and one of its threads waits for the GPU.
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get() / 2).clamp(1, 8);
        let tiles = match Tiles::new(gpu, &t, types, q8_nv, threads, &shared.stop) {
            Ok(tiles) => tiles,
            Err(_) if shared.stop.load(Ordering::Relaxed) => return,
            Err(e) => return log::warn!("{} cannot compile {} ({e}); using others", t.name, t.matrices()),
        };
        shared.set(Stage::Compiled);
        let net = match kept.take() {
            Some(net) => (net, true),
            None => match nets.recv() {
                Ok(net) => net,
                Err(_) => return,
            },
        };
        let wrong = match check::batches(&net.0, &tiles) {
            Ok(wrong) => wrong,
            Err(e) => return log::error!("the check of {} failed: {e}", t.matrices()),
        };
        kept = net.1.then_some(net.0);
        let Some(wrong) = wrong else {
            log::debug!("kernels: {} ms until {} took over", start.elapsed().as_millis(), t.matrices());
            let _ = shared.ready.set(tiles);
            return;
        };
        log::warn!("{} computes {} wrongly with {}; using others", t.name, wrong.what(), t.matrices());
        if !wrong.leave_out(&mut t) || !t.nv_matrix {
            return;
        }
        shared.set(Stage::Compiling);
    }
}
