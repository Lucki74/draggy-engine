//! Command buffers of kernel runs: recorded once, submitted for every token.

use super::{err, Gpu, Pipeline, Slice};
use ash::vk;
use infer_core::graph::{part, Timing};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Matrix products and attention in one submit, in multiply-adds. Windows resets a GPU that works on one submit for
/// two seconds. A Radeon 780M does this many in 40 ms, so a GPU with a tenth of its speed has time left.
const SUBMIT_WORK: u64 = 100_000_000_000;

/// A wait starts polling this long before the last run would have ended.
const POLL_BEFORE: Duration = Duration::from_millis(3);
/// It goes back to sleep this long after that.
const POLL_AFTER: Duration = Duration::from_millis(1);
/// Shorter sleeps are left out. An RTX 4070 needs 4 ms for a token, and timers of Windows may be 15 ms late.
const LEAST_SLEEP: Duration = Duration::from_millis(2);

impl Gpu {
    /// A recording of `steps` that a later `run` submits.
    pub fn record(self: &Arc<Self>, steps: Vec<Step>, copy: Option<(Slice, Slice)>, timing: Timing) -> Result<Recording, String> {
        let mut out = Recording::new(self)?;
        out.record(steps, copy, timing, false)?;
        Ok(out)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Use {
    Read,
    Write,
}

/// One dispatch: a kernel, what it is bound to, and how many workgroups it runs. A buffer that is
/// read and written in place counts as written.
pub struct Step {
    pub pipe: Arc<Pipeline>,
    pub bind: Vec<(Slice, Use)>,
    pub push: Vec<u32>,
    pub groups: [u32; 3],
    /// Multiply-adds it does, or 0 for a small step.
    pub work: u64,
    /// What it is called in a list of times.
    pub label: String,
}

pub struct Recording {
    gpu: Arc<Gpu>,
    pool: vk::CommandPool,
    sets: vk::DescriptorPool,
    /// Sets and descriptors that `sets` can hold.
    room: (usize, usize),
    fence: vk::Fence,
    /// The first `submits` are in use, one for each submit.
    pub(super) cmds: Vec<vk::CommandBuffer>,
    submits: usize,
    steps: Vec<Step>,
    /// Runs after the steps.
    copy: Option<(Slice, Slice)>,
    timing: Timing,
    clock: vk::QueryPool,
    /// How long the last run took after the submit calls.
    last: Duration,
    /// The GPU may be working on some of the command buffers.
    pending: bool,
    /// Just before the submit calls, and when the CPU knew that the GPU was done.
    pub began: Instant,
    ended: Instant,
}

impl Recording {
    /// Records nothing yet.
    pub fn new(gpu: &Arc<Gpu>) -> Result<Recording, String> {
        let mut out = Recording {
            gpu: gpu.clone(),
            pool: vk::CommandPool::null(),
            sets: vk::DescriptorPool::null(),
            room: (0, 0),
            fence: vk::Fence::null(),
            cmds: Vec::new(),
            submits: 0,
            steps: Vec::new(),
            copy: None,
            timing: Timing::Off,
            clock: vk::QueryPool::null(),
            last: Duration::ZERO,
            pending: false,
            began: Instant::now(),
            ended: Instant::now(),
        };
        let e = |e| err("recording", e);
        // SAFETY: plain creation calls on a live device. Handles go into `out` as they are made, whose drop
        // destroys them.
        unsafe {
            let d = &gpu.dev;
            out.pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None).map_err(e)?;
            out.fence = d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(e)?;
        }
        Ok(out)
    }

    /// Makes room for this many submits. Like `make_room`, it keeps the memory of what was recorded before: drivers map it
    /// at the first use, which can take longer than the recording itself.
    ///
    /// # Safety
    /// No command buffer may be pending.
    pub(super) unsafe fn commands(&mut self, submits: usize) -> Result<(), vk::Result> {
        let d = &self.gpu.dev;
        d.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())?;
        if submits > self.cmds.len() {
            let more = (submits - self.cmds.len()) as u32;
            let ai = vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(more);
            self.cmds.extend(d.allocate_command_buffers(&ai)?);
        }
        self.submits = submits;
        Ok(())
    }

    /// Makes room for this many submits, the steps and their bindings.
    ///
    /// # Safety
    /// `steps` must hold the steps to record next, and no command buffer may be pending.
    unsafe fn make_room(&mut self, submits: usize, bindings: usize) -> Result<(), vk::Result> {
        self.commands(submits)?;
        let d = &self.gpu.dev;
        let need = (self.steps.len(), bindings);
        if need.0 > self.room.0 || need.1 > self.room.1 {
            d.destroy_descriptor_pool(self.sets, None);
            (self.sets, self.room) = (vk::DescriptorPool::null(), (0, 0));
            let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: need.1 as u32 }];
            let di = vk::DescriptorPoolCreateInfo::default().max_sets(need.0 as u32).pool_sizes(&sizes);
            (self.sets, self.room) = (d.create_descriptor_pool(&di, None)?, need);
        } else {
            d.reset_descriptor_pool(self.sets, vk::DescriptorPoolResetFlags::empty())?;
        }
        d.destroy_query_pool(self.clock, None);
        self.clock = vk::QueryPool::null();
        d.reset_fences(&[self.fence])
    }

    /// Records `steps` once, with barriers only where a step touches what an earlier one wrote or
    /// writes what an earlier one read. After them comes `copy`, from the first slice to the second. The result
    /// can run any number of times. With `now` the first run starts here: the GPU gets each part as soon as it is
    /// recorded, beginning with a small one, and `run` waits for the end.
    /// After an error nothing is running.
    pub fn record(&mut self, steps: Vec<Step>, copy: Option<(Slice, Slice)>, timing: Timing, now: bool) -> Result<(), String> {
        let done = self.record_parts(steps, copy, timing, now);
        if done.is_err() {
            self.stop();
        }
        done
    }

    /// Waits for what was submitted.
    fn stop(&mut self) {
        if self.pending {
            // Vulkan wants no other use of the queue during this call.
            let _queue = self.gpu.queue.lock().unwrap_or_else(|p| p.into_inner());
            // SAFETY: a plain wait. If it fails, the device is lost and nothing runs on it.
            let _ = unsafe { self.gpu.dev.device_wait_idle() };
            self.pending = false;
        }
    }

    fn record_parts(&mut self, steps: Vec<Step>, copy: Option<(Slice, Slice)>, timing: Timing, now: bool) -> Result<(), String> {
        let gpu = &self.gpu.clone();
        let n_bind: usize = steps.iter().map(|s| s.bind.len()).sum();
        for s in &steps {
            assert!(s.bind.len() == s.pipe.bindings && s.push.len() == s.pipe.push, "step does not fit its kernel");
            assert!(s.groups.iter().all(|g| (1..=65535).contains(g)), "bad workgroup count {:?}", s.groups);
            for (b, _) in &s.bind {
                assert!(b.off + b.len <= b.buf.size && b.off % gpu.offset_align() == 0 && b.len <= gpu.max_range(), "bad binding");
            }
        }
        if let Some((from, to)) = &copy {
            let inside = |s: &Slice| s.off + s.len <= s.buf.size;
            assert!(from.len == to.len && from.len > 0 && inside(from) && inside(to) && !from.overlaps(to), "bad copy");
        }
        if timing != Timing::Off && gpu.clock.bits == 0 {
            return Err(format!("{} has no clock for its compute queue", gpu.name()));
        }
        // The first step of each submit. Barriers work across submits to one queue, so the split changes no result.
        // Emulated kernels take a hundred times as long.
        let most = if gpu.traits.emulate { SUBMIT_WORK / 100 } else { SUBMIT_WORK };
        let mut starts = vec![0];
        let mut work = 0;
        let small = if now { steps.len() / 16 } else { 0 };
        for (i, s) in steps.iter().enumerate() {
            if work > 0 && work + s.work > most || i > 0 && i == small {
                starts.push(i);
                work = 0;
            }
            work += s.work;
        }
        self.stop();
        (self.steps, self.copy, self.timing) = (steps, copy, timing);
        let stamps = self.stamps();
        let e = |e| {
            gpu.note(e);
            err("recording", e)
        };
        // SAFETY: every pipeline and buffer belongs to this device by construction, is checked above, and is kept
        // alive by `self.steps`, which is only replaced here, when no command buffer is pending.
        // Handles go into `self` as they are made, whose drop destroys them.
        unsafe {
            let d = &gpu.dev;
            self.make_room(starts.len(), n_bind).map_err(e)?;
            let layouts: Vec<_> = self.steps.iter().map(|s| s.pipe.set).collect();
            let sets = d
                .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.sets).set_layouts(&layouts))
                .map_err(e)?;
            if timing != Timing::Off {
                let qi = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(stamps);
                self.clock = d.create_query_pool(&qi, None).map_err(e)?;
            }
            let clock = self.clock;
            let stamp = |cmd, i| d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::ALL_COMMANDS, clock, i as u32);
            let mut cmds = self.cmds[..self.submits].iter();
            let mut cmd = vk::CommandBuffer::null();
            let mut open: Vec<(&Slice, Use)> = Vec::new();
            for (i, (s, set)) in self.steps.iter().zip(&sets).enumerate() {
                if starts.contains(&i) {
                    if i > 0 {
                        d.end_command_buffer(cmd).map_err(e)?;
                        if now {
                            if !self.pending {
                                (self.began, self.pending) = (Instant::now(), true);
                            }
                            gpu.submit(cmd, vk::Fence::null()).map_err(e)?;
                        }
                    }
                    cmd = *cmds.next().expect("one command buffer per start");
                    d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).map_err(e)?;
                    if i == 0 && timing != Timing::Off {
                        d.cmd_reset_query_pool(cmd, clock, 0, stamps);
                        stamp(cmd, 0);
                    }
                }
                let infos: Vec<_> =
                    s.bind.iter().map(|(b, _)| [vk::DescriptorBufferInfo { buffer: b.buf.buf, offset: b.off, range: b.len }]).collect();
                let writes: Vec<_> = infos
                    .iter()
                    .enumerate()
                    .map(|(i, info)| {
                        vk::WriteDescriptorSet::default()
                            .dst_set(*set)
                            .dst_binding(i as u32)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(info)
                    })
                    .collect();
                d.update_descriptor_sets(&writes, &[]);
                let clash = |(b, u): &(Slice, Use)| open.iter().any(|(o, ou)| (*u == Use::Write || *ou == Use::Write) && b.overlaps(o));
                if s.bind.iter().any(clash) {
                    gpu.barrier(cmd, vk::PipelineStageFlags::empty(), vk::AccessFlags::empty());
                    open.clear();
                }
                open.extend(s.bind.iter().map(|(b, u)| (b, *u)));
                let push: Vec<u8> = s.push.iter().flat_map(|v| v.to_le_bytes()).collect();
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, *s.pipe.pipe.get().expect("only finished kernels get into steps"));
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, s.pipe.layout, 0, &[*set], &[]);
                d.cmd_push_constants(cmd, s.pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                d.cmd_dispatch(cmd, s.groups[0], s.groups[1], s.groups[2]);
                if timing == Timing::Each {
                    gpu.barrier(cmd, vk::PipelineStageFlags::empty(), vk::AccessFlags::empty());
                    open.clear();
                    stamp(cmd, i + 1);
                }
            }
            if let Some((from, to)) = &self.copy {
                gpu.barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_READ);
                let region = [vk::BufferCopy { src_offset: from.off, dst_offset: to.off, size: from.len }];
                d.cmd_copy_buffer(cmd, from.buf.buf, to.buf.buf, &region);
                let b = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)];
                let (copied, next) =
                    (vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER);
                d.cmd_pipeline_barrier(cmd, copied, next | copied, vk::DependencyFlags::empty(), &b, &[], &[]);
            } else {
                // For the CPU, which reads the logits, and for the next run, which reads the cache.
                gpu.barrier(cmd, vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ);
            }
            if timing == Timing::Whole || self.copy.is_some() && timing != Timing::Off {
                stamp(cmd, stamps as usize - 1);
            }
            d.end_command_buffer(cmd).map_err(e)?;
            if now {
                if !self.pending {
                    (self.began, self.pending) = (Instant::now(), true);
                }
                gpu.submit(cmd, self.fence).map_err(e)?;
            }
        }
        Ok(())
    }

    /// Times taken with the clock on: before the first step, after each step and after the copy.
    fn stamps(&self) -> u32 {
        (self.steps.len() + 1 + self.copy.is_some() as usize) as u32
    }

    pub fn dispatches(&self) -> usize {
        self.steps.len()
    }

    pub fn submits(&self) -> usize {
        self.submits
    }

    /// Runs the steps and waits until the GPU is done, also when something fails.
    pub fn run(&mut self) -> Result<(), String> {
        self.submit_and_wait().map_err(|e| {
            self.gpu.note(e);
            self.stop();
            err(self.gpu.name(), e)
        })
    }

    /// A Radeon 780M left idle for more than about 0.1 ms runs the whole next submit 10% slower, and waking a
    /// sleeping thread takes longer than that, so the end of the wait polls.
    fn submit_and_wait(&mut self) -> Result<(), vk::Result> {
        // SAFETY: the command buffers are recorded and, as `run` always waits, not pending. `&mut self` keeps other
        // callers out and the lock orders queue access.
        unsafe {
            let d = &self.gpu.dev;
            if !self.pending {
                self.began = Instant::now();
                d.reset_fences(&[self.fence])?;
                self.pending = true;
                for (i, cmd) in self.cmds[..self.submits].iter().enumerate() {
                    let fence = if i + 1 == self.submits { self.fence } else { vk::Fence::null() };
                    self.gpu.submit(*cmd, fence)?;
                }
            }
            let start = Instant::now();
            let sleep = self.last.saturating_sub(POLL_BEFORE);
            if sleep >= LEAST_SLEEP {
                match d.wait_for_fences(&[self.fence], true, sleep.as_nanos() as u64) {
                    Err(vk::Result::TIMEOUT) => {}
                    done => done?,
                }
            }
            while !d.get_fence_status(self.fence)? {
                if !self.gpu.traits.polls || start.elapsed() > self.last + POLL_AFTER {
                    d.wait_for_fences(&[self.fence], true, u64::MAX)?;
                    break;
                }
                std::hint::spin_loop();
            }
            self.last = start.elapsed();
            self.ended = start + self.last;
            self.pending = false;
        }
        Ok(())
    }

    /// Labels and nanoseconds of the last run: one entry per step, or one for the whole and those for
    /// the time around it.
    pub fn times(&self) -> Result<Vec<(&str, f64)>, String> {
        let n = self.stamps() - 1;
        let at: Vec<u32> = match self.timing {
            Timing::Off => return Ok(Vec::new()),
            Timing::Whole => vec![0, n],
            Timing::Each => (0..=n).collect(),
        };
        let mut stamps = Vec::with_capacity(at.len());
        for i in at {
            let mut v = [0u64];
            let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
            // SAFETY: the pool has `stamps` queries, and the last run, which has ended, wrote this one.
            unsafe { self.gpu.dev.get_query_pool_results(self.clock, i, &mut v, flags) }.map_err(|e| err("GPU clock", e))?;
            stamps.push(v[0]);
        }
        let mask = u64::MAX >> (64 - self.gpu.clock.bits.min(64));
        let took = |w: &[u64]| (w[1].wrapping_sub(w[0]) & mask) as f64 * self.gpu.limits.timestamp_period as f64;
        if self.timing == Timing::Whole {
            let (gpu, all) = (took(&stamps), (self.ended - self.began).as_nanos() as f64);
            let Some(clock) = &self.gpu.clock.now else {
                return Ok(vec![(part::GPU, gpu), (part::AROUND, all - gpu)]);
            };
            let device = [vk::CalibratedTimestampInfoKHR::default().time_domain(vk::TimeDomainKHR::DEVICE)];
            // SAFETY: the device has the extension, whose one time domain that every driver offers is its own.
            let (now, _) = unsafe { clock.get_calibrated_timestamps(&device) }.map_err(|e| err("GPU clock", e))?;
            let since_end = took(&[stamps[1], now[0]]) - self.ended.elapsed().as_nanos() as f64;
            // The GPU ended this long before the CPU knew.
            return Ok(vec![(part::GPU, gpu), (part::START, all - gpu - since_end), (part::END, since_end)]);
        }
        let name = |i: usize| self.steps.get(i).map_or("copy for the CPU", |s| s.label.as_str());
        Ok(stamps.windows(2).enumerate().map(|(i, w)| (name(i), took(w))).collect())
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        self.stop();
        // SAFETY: no command buffer is pending. Null handles are allowed.
        unsafe {
            self.gpu.dev.destroy_query_pool(self.clock, None);
            self.gpu.dev.destroy_fence(self.fence, None);
            self.gpu.dev.destroy_descriptor_pool(self.sets, None);
            self.gpu.dev.destroy_command_pool(self.pool, None);
        }
    }
}
