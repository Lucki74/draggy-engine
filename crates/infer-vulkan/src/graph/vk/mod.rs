//! The Vulkan calls behind the whole-token graph. All unsafe code of this crate is in this module, and the
//! functions it exports are safe to call with any arguments: sizes and offsets are checked,
//! and every object keeps the ones it was made from alive.

mod buffer;
mod device;
mod nv;
mod pipeline;
mod recording;

pub use buffer::{Buffer, Input, Place, Slice, Uploader};
pub use device::{Traits, Without};
pub use pipeline::{Kernel, Pipeline};
pub use recording::{Recording, Step, Use};

use ash::vk;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

fn err(what: &str, e: impl std::fmt::Display) -> String {
    format!("{what}: {e}")
}

pub struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    dev: ash::Device,
    /// The spec wants queue use synchronized by the caller.
    queue: Mutex<vk::Queue>,
    family: u32,
    memory: vk::PhysicalDeviceMemoryProperties,
    limits: vk::PhysicalDeviceLimits,
    /// SPIR-V capabilities whose features the device was created with.
    capabilities: Vec<u32>,
    /// A run ended because the device was lost. Nothing works on it any more.
    lost: AtomicBool,
    clock: Clock,
    /// What the kernels adapt to.
    pub traits: Traits,
}

/// The clock of the GPU.
struct Clock {
    /// Bits of a timestamp that count, or 0 when the queue has none.
    bits: u32,
    /// Reads the clock from the CPU, on drivers that allow it.
    now: Option<ash::ext::calibrated_timestamps::Device>,
}

/// SPIR-V capabilities of the kernels, by the features that allow them.
mod capability {
    use ash::vk;

    /// `PhysicalStorageBufferAddresses`, for `buffer_device_address`.
    pub const ADDRESSES: u32 = 5347;
    /// What every device needs that the graph accepts: `Shader`, `Int8`, `Int16`, `Float16`, `StorageBuffer16BitAccess`,
    /// `StorageBuffer8BitAccess`, `VulkanMemoryModel` and two for integer dot products.
    pub const ALWAYS: [u32; 9] = [1, 39, 22, 9, 4433, 4448, 5345, 6018, 6019];
    /// `GroupNonUniform`, and those for some kinds of its operations.
    pub const SUBGROUPS: [(u32, vk::SubgroupFeatureFlags); 5] = [
        (61, vk::SubgroupFeatureFlags::BASIC),
        (62, vk::SubgroupFeatureFlags::VOTE),
        (63, vk::SubgroupFeatureFlags::ARITHMETIC),
        (65, vk::SubgroupFeatureFlags::SHUFFLE),
        (67, vk::SubgroupFeatureFlags::CLUSTERED),
    ];
    /// Those of the modes in `HalfModes`, which need no feature but a property of the driver.
    pub use crate::graph::spirv::{KEEP_SMALL, ROUND_EVEN};
    /// `CooperativeMatrixKHR`.
    pub const MATRICES: u32 = 6022;
    /// `TensorAddressingNV`, and those of VK_NV_cooperative_matrix2 for its operations per element, tensor addressing
    /// and block loads.
    pub const NV_MATRIX: [u32; 4] = [5439, 5432, 5433, 5434];
    /// `CooperativeMatrixDecodeVectorNV`.
    pub const NV_DECODE_VECTOR: u32 = 5447;
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: buffers, pipelines and recordings each hold an `Arc<Gpu>`, so none is left here.
        unsafe {
            self.dev.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

impl Gpu {
    pub fn name(&self) -> &str {
        &self.traits.name
    }

    /// Largest range one binding can cover.
    pub fn max_range(&self) -> u64 {
        self.limits.max_storage_buffer_range as u64
    }

    /// Remembers a lost device.
    fn note(&self, e: vk::Result) {
        if e == vk::Result::ERROR_DEVICE_LOST {
            self.lost.store(true, Ordering::Relaxed);
        }
    }

    pub fn lost(&self) -> bool {
        self.lost.load(Ordering::Relaxed)
    }

    pub fn offset_align(&self) -> u64 {
        self.limits.min_storage_buffer_offset_alignment
    }

    /// Hands a command buffer to the GPU.
    ///
    /// # Safety
    /// It must be recorded and not pending. `fence` must be null, or reset and not in use.
    unsafe fn submit(&self, cmd: vk::CommandBuffer, fence: vk::Fence) -> Result<(), vk::Result> {
        let q = self.queue.lock().unwrap_or_else(|p| p.into_inner());
        self.dev.queue_submit(*q, &[vk::SubmitInfo::default().command_buffers(&[cmd])], fence)
    }

    /// Makes what the steps so far wrote visible to later steps, and to the stage `also`.
    ///
    /// # Safety
    /// `cmd` must be recording.
    unsafe fn barrier(&self, cmd: vk::CommandBuffer, also: vk::PipelineStageFlags, access: vk::AccessFlags) {
        let from = vk::AccessFlags::SHADER_WRITE;
        let to = vk::PipelineStageFlags::COMPUTE_SHADER | also;
        let access = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | access;
        let b = [vk::MemoryBarrier::default().src_access_mask(from).dst_access_mask(access)];
        self.dev.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, to, vk::DependencyFlags::empty(), &b, &[], &[]);
    }
}
