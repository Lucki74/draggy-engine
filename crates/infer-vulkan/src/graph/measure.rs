//! Times every matrix kernel on the shapes of a loaded model, to see which one a card should use for which matrix, and
//! how fast weights get to the card.

use super::vk::{Gpu, Place, Slice};
use super::{Acts, Builder, Mat, Net, Out, BATCH};
use infer_core::graph::{StepTime, Timing};
use std::sync::Arc;
use std::time::Instant;

/// How often each kernel runs. The first time does not count.
const TIMES: usize = 9;
/// A larger matrix is the output, which prompts multiply with one token only.
const MOST_ROWS: usize = 32768;

/// The median time of each kernel, for a full batch and each kind of result.
pub fn kernels(net: &Net) -> Result<Vec<StepTime>, String> {
    let mut mats: Vec<&Mat> = Vec::new();
    for m in net.mats().filter(|m| m.rows <= MOST_ROWS) {
        if !mats.iter().any(|o| (o.ty, o.rows, o.cols) == (m.ty, m.rows, m.cols)) {
            mats.push(m);
        }
    }
    let widest = mats.iter().map(|m| m.rows.max(m.cols)).max().unwrap_or(0);
    let room = |bytes: usize| -> Result<Slice, String> { Ok(net.gpu.buffer((BATCH * widest * bytes) as u64, Place::Device)?.all()) };
    let (f, h, q, to, cache) = (room(4)?, room(2)?, room(2)?, room(4)?, room(2)?);
    let pos = net.gpu.buffer(BATCH as u64 * 4, Place::Host)?;
    pos.write(0, &(0..BATCH as u32).flat_map(u32::to_le_bytes).collect::<Vec<u8>>());
    net.gpu.clear(&[&f.buffer()])?;

    let mut times: Vec<(String, Vec<f64>)> = Vec::new();
    for mat in mats {
        let mut b = Builder { net, tiles: net.tiles(), few: None, steps: Vec::new(), tile: None };
        let acts = Acts { f: f.clone(), q: q.clone(), h: h.clone(), n: BATCH };
        b.convert(&acts, &[(mat, BATCH)]);
        let tiles = &b.tiles.by_type[&mat.ty];
        let used = b.tiles.pick(mat.ty, mat.rows, BATCH);
        for (i, tile) in tiles.iter().enumerate().filter(|(_, t)| t.tokens >= 64).cycle().take(TIMES * tiles.len()) {
            b.tile = Some(i);
            for out in [Out::Plain(&to), Out::Add(&to, &f), Out::Cache(&cache, &pos.all())] {
                b.mat(mat, &acts, BATCH, out);
                let label = &mut b.steps.last_mut().expect("just added").label;
                *label +=
                    &format!(", {} rows x {} tokens{}", tile.rows, tile.tokens, if std::ptr::eq(tile, used) { " (in use)" } else { "" });
            }
        }
        let mut run = net.gpu.record(b.steps, None, Timing::Each)?;
        run.run()?;
        for (label, ns) in run.times()?.into_iter().skip(1) {
            match times.iter_mut().find(|(l, _)| l == label) {
                Some((_, all)) => all.push(ns / 1e6),
                None => times.push((label.into(), Vec::new())),
            }
        }
    }
    Ok(times.into_iter().map(middle).collect())
}

fn middle((name, mut ms): (String, Vec<f64>)) -> StepTime {
    ms.sort_by(f64::total_cmp);
    StepTime { name, count: ms.len() as u64, ms: ms[ms.len() / 2] }
}

/// The median time to bring pieces of 2, 8 and 64 MiB to the card, each step on its own.
pub fn copies(gpu: &Arc<Gpu>) -> Result<Vec<StepTime>, String> {
    /// More than the caches of most processors hold, so that the pieces come from memory.
    const ALL: usize = 64 << 20;
    let data = vec![1u8; ALL];
    let host = gpu.buffer(ALL as u64, Place::Host)?;
    let card = gpu.buffer(ALL as u64, Place::Device)?.all();
    let mapped = if gpu.traits.mapped { Some(gpu.buffer(ALL as u64, Place::Upload)?) } else { None };
    // The system hands out memory when it is first used, which must not count.
    host.write(0, &data);
    gpu.fetch(&host, &card, 0, ALL as u64)?;
    if let Some(mapped) = &mapped {
        mapped.write(0, &data);
    }
    let mut out = Vec::new();
    for size in [2 << 20, 8 << 20, ALL] {
        let mut time = |what: &str, step: &dyn Fn(usize) -> Result<(), String>| {
            let mut ms = Vec::with_capacity(TIMES);
            for i in 0..TIMES {
                let start = Instant::now();
                step(i * size % ALL)?;
                ms.push(start.elapsed().as_secs_f64() * 1e3);
            }
            out.push(middle((format!("{what}, {} MiB", size >> 20), ms)));
            Ok::<_, String>(())
        };
        time("the CPU writes into CPU memory for the card", &|at| {
            host.write(at as u64, &data[at..at + size]);
            Ok(())
        })?;
        time("the card copies from CPU memory", &|at| gpu.fetch(&host, &card, at as u64, size as u64))?;
        if let Some(mapped) = &mapped {
            time("the CPU writes into card memory", &|at| {
                mapped.write(at as u64, &data[at..at + size]);
                Ok(())
            })?;
        }
    }
    Ok(out)
}
