//! Kernels and their compilation.

use super::{err, Gpu};
use ash::vk;
use infer_core::threads::on_threads;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

pub struct Kernel {
    pub name: &'static str,
    /// SPIR-V.
    pub code: Vec<u32>,
    pub bindings: usize,
    /// Push constants, in 32-bit words.
    pub push: usize,
    /// Specialization constants 0, 1, 2 and so on.
    pub consts: Vec<u32>,
    /// Subgroup size to run with full subgroups, or 0 to leave it to the driver.
    pub subgroup: u32,
}

pub struct Pipeline {
    gpu: Arc<Gpu>,
    pub(super) pipe: OnceLock<vk::Pipeline>,
    pub(super) layout: vk::PipelineLayout,
    pub(super) set: vk::DescriptorSetLayout,
    pub(super) bindings: usize,
    pub(super) push: usize,
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        // SAFETY: recordings keep their pipelines alive, so none uses this one. Null handles are allowed.
        unsafe {
            self.gpu.dev.destroy_pipeline(self.pipe.get().copied().unwrap_or_default(), None);
            self.gpu.dev.destroy_pipeline_layout(self.layout, None);
            self.gpu.dev.destroy_descriptor_set_layout(self.set, None);
        }
    }
}

impl Gpu {
    /// A pipeline that `compile` has to finish.
    pub fn pipeline(self: &Arc<Self>, k: &Kernel) -> Result<Arc<Pipeline>, String> {
        if let Some(c) = crate::graph::spirv::capabilities(&k.code).find(|c| !self.capabilities.contains(c)) {
            return Err(format!("{} needs the SPIR-V capability {c}, which is off", k.name));
        }
        let mut out = Pipeline {
            gpu: self.clone(),
            pipe: OnceLock::new(),
            layout: vk::PipelineLayout::null(),
            set: vk::DescriptorSetLayout::null(),
            bindings: k.bindings,
            push: k.push,
        };
        let binds: Vec<_> = (0..k.bindings)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(k.push as u32 * 4)];
        // SAFETY: plain calls with infos that outlive them. Handles go into `out` as soon as they exist, whose drop
        // destroys them.
        unsafe {
            let d = &self.dev;
            let e = |e| err(k.name, e);
            out.set = d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None).map_err(e)?;
            let sets = [out.set];
            let li = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&range);
            out.layout = d.create_pipeline_layout(&li, None).map_err(e)?;
        }
        Ok(Arc::new(out))
    }

    /// Has the driver compile kernels on up to `threads` threads, the first ones first. Ends early when one fails or
    /// `stop` is set.
    pub fn compile(&self, list: &[(Kernel, Arc<Pipeline>)], threads: usize, stop: &AtomicBool) -> Result<(), String> {
        let start = Instant::now();
        let next = AtomicUsize::new(0);
        let done = Mutex::new(Vec::with_capacity(list.len()));
        let threads = threads.clamp(1, list.len().max(1));
        on_threads(threads, "kernels", || {
            while let Some((k, p)) = list.get(next.fetch_add(1, Ordering::Relaxed)) {
                let start = Instant::now();
                let made = if stop.load(Ordering::Relaxed) { Err("stopped".into()) } else { self.finish(k, p) };
                if made.is_err() {
                    next.store(list.len(), Ordering::Relaxed);
                }
                done.lock().unwrap_or_else(|p| p.into_inner()).push((made, k, start.elapsed()));
            }
        });
        let done = done.into_inner().unwrap_or_else(|p| p.into_inner());
        for (_, k, took) in done.iter().filter(|(_, _, took)| took.as_millis() >= 100) {
            log::debug!("compiled {} {:?} in {} ms", k.name, &k.consts[..k.consts.len().min(5)], took.as_millis());
        }
        let sum: Duration = done.iter().map(|(_, _, took)| *took).sum();
        let (n, wall) = (done.len(), start.elapsed().as_millis());
        done.into_iter().try_for_each(|(made, ..)| made)?;
        log::debug!("compiled {n} kernels in {wall} ms on {threads} threads, {} ms in all", sum.as_millis());
        Ok(())
    }

    fn finish(&self, k: &Kernel, p: &Pipeline) -> Result<(), String> {
        let consts: Vec<u8> = k.consts.iter().flat_map(|v| v.to_le_bytes()).collect();
        let entries: Vec<_> =
            (0..k.consts.len() as u32).map(|i| vk::SpecializationMapEntry { constant_id: i, offset: i * 4, size: 4 }).collect();
        let spec = vk::SpecializationInfo::default().map_entries(&entries).data(&consts);
        let mut sub = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(k.subgroup);
        // SAFETY: the SPIR-V comes from this crate and was checked with spirv-val when it was built. The device has
        // every feature it declares, both subgroup sizes, and workgroup widths are multiples of the subgroup size.
        // Creating pipelines from several threads is allowed, and none of them shares a cache object.
        let pipe = unsafe {
            let d = &self.dev;
            let e = |e| err(k.name, e);
            let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&k.code), None).map_err(e)?;
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .specialization_info(&spec);
            if k.subgroup > 0 {
                stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS).push_next(&mut sub);
            }
            let ci = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(p.layout)];
            let made = d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None);
            d.destroy_shader_module(module, None);
            made.map_err(|(_, x)| e(x))?[0]
        };
        p.pipe.set(pipe).map_err(|_| format!("{} was compiled twice", k.name))
    }
}
