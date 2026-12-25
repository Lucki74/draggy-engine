//! The Vulkan calls behind the whole-token graph. All unsafe code of this crate is here, and the
//! functions this file exports are safe to call with any arguments: sizes and offsets are checked,
//! and every object keeps the ones it was made from alive.

use ash::vk;
use infer_core::graph::{part, Timing};
use infer_core::threads::on_threads;
use std::ffi::{c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Matrix products and attention in one submit, in multiply-adds. Windows resets a GPU that works on one submit for
/// two seconds. A Radeon 780M does this many in 40 ms, so a GPU with a tenth of its speed has time left.
const SUBMIT_WORK: u64 = 100_000_000_000;
/// Shared memory and invocations of a workgroup that every card needs to have.
const LEAST_SHARED: u32 = 32 << 10;
const LEAST_INVOCATIONS: u32 = 256;
/// Shared memory of the kernels for `Traits::nv_matrix`: 8 scales and offsets for each of 128 rows and 2 spare ones.
const SCALES: u32 = 8 * 130 * 8;
/// A wait starts polling this long before the last run would have ended.
const POLL_BEFORE: Duration = Duration::from_millis(3);
/// It goes back to sleep this long after that.
const POLL_AFTER: Duration = Duration::from_millis(1);
/// Shorter sleeps are left out. An RTX 4070 needs 4 ms for a token, and timers of Windows may be 15 ms late.
const LEAST_SLEEP: Duration = Duration::from_millis(2);
const MAPPED: vk::MemoryPropertyFlags =
    vk::MemoryPropertyFlags::from_raw(vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw() | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw());
const MAPPED_CARD: vk::MemoryPropertyFlags =
    vk::MemoryPropertyFlags::from_raw(MAPPED.as_raw() | vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw());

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

/// How the kernels run on a card.
#[derive(Clone, Debug)]
pub struct Traits {
    pub name: String,
    /// Compute units, or 0 when the driver does not say.
    pub cores: u32,
    /// Subgroup size of the kernels that work with any: 64 where the card has it, else 32, or less without a card.
    pub subgroup: u32,
    /// Attention uses 16 x 16 x 16 products of 16-bit float matrices.
    pub float_matrix: bool,
    /// Attention of many tokens uses the variant in which each subgroup owns 16 of them.
    pub wide_attention: bool,
    /// Matrix kernels use 16 x 16 x 16 products of 8-bit integer matrices. Vulkan lets a driver choose which
    /// invocation holds which element of a matrix, and the kernels rely on the choice RDNA3 drivers make.
    pub int_matrix: bool,
    /// Matrix kernels use VK_NV_cooperative_matrix2: matrices of 16-bit floats that a whole workgroup shares, into
    /// which the driver loads the weights with a function that decodes them.
    pub nv_matrix: bool,
    /// The driver can call a function that decodes four weights at a time.
    pub decode_vector: bool,
    /// Those kernels add up in 16 bits instead of 32, as llama.cpp does.
    pub half_sums: bool,
    /// Those kernels and the ones for few tokens may take over while the model already runs. See `late.rs` and `few.rs`.
    pub background: bool,
    /// Every thread that copies weights reads the file through its own handle.
    pub own_handles: bool,
    /// Goes into every kernel, so that the driver does not know it from an earlier run.
    pub mark: Option<u32>,
    /// Runs those kernels on a card without the extension. See `emulate.rs`.
    pub emulate: bool,
    /// The kernels for 8-bit integer matrices keep sums as floats with an offset, which AMD's own driver runs faster.
    pub offset_sums: bool,
    /// Tells those and emulated kernels the wrong element order, to test that the check at loading finds it.
    pub wrong_order: bool,
    /// Has the wide kernels for one token compute only half of the rows, for the same test.
    pub half_wide: bool,
    /// Two to eight tokens use the kernels for one. See `few.rs`.
    pub few_tokens: bool,
    /// Has those kernels leave out the last token, to test that their check finds it.
    pub few_short: bool,
    /// One token times Q4_K weights reads float activations for up to 4096 columns, and 8-bit ones beyond.
    pub float_vectors: bool,
    /// One token times a matrix of few rows spreads each row over a workgroup of four subgroups.
    pub wide_vectors: bool,
    /// Attention reads the cache directly instead of through shared memory, which NVIDIA cards do faster.
    pub direct_reads: bool,
    /// Weights are written straight into card memory instead of through a copy on the GPU.
    pub mapped: bool,
    /// The input of each token is written into card memory instead of read by the GPU from CPU memory.
    pub card_inputs: bool,
    /// Logits are written into card memory and then copied, instead of written into CPU memory by the kernel.
    pub card_logits: bool,
    /// Shared memory and invocations a workgroup may have.
    pub shared_bytes: u32,
    pub invocations: u32,
}

impl Traits {
    /// The matrix kernels in words.
    pub fn matrices(&self) -> String {
        if self.nv_matrix {
            let sums = if self.half_sums { 16 } else { 32 };
            let decode = if self.decode_vector { "4 weights" } else { "1 weight" };
            let how = if self.emulate { "emulated " } else { "" };
            format!("{how}workgroup matrices with {sums}-bit sums decoding {decode} at a time")
        } else if self.int_matrix {
            "integer matrices".into()
        } else {
            "integer dot products".into()
        }
    }
}

/// Leaves out features the card has, to test the paths other cards take.
#[derive(Clone, Copy, Default)]
pub struct Without {
    pub subgroup_64: bool,
    pub float_matrix: bool,
    pub wide_attention: bool,
    pub int_matrix: bool,
    pub nv_matrix: bool,
    pub decode_vector: bool,
    pub half_sums: bool,
    pub direct_reads: bool,
    pub mapping: bool,
    pub wide_vectors: bool,
    pub float_vectors: bool,
    /// Shared memory past the 32 KB that AMD's Windows driver has, and workgroups past 256.
    pub large_groups: bool,
    pub few_tokens: bool,
    /// These three leave out what the graph does by default.
    pub int_vectors: bool,
    pub host_inputs: bool,
    pub host_logits: bool,
    /// Goes without the hardware for the kernels that need VK_NV_cooperative_matrix2 and runs them slowly.
    pub nv_hardware: bool,
    /// Finishes the kernels that compile in the background before a model counts as loaded, or before the first pass that
    /// wants them.
    pub background: bool,
    /// Reads the model file through one handle for all threads.
    pub own_handles: bool,
    /// Changes the kernels a little, so that the driver finds none in its cache and compiles them all.
    pub driver_cache: bool,
    /// See `Traits::wrong_order`.
    pub right_order: bool,
    /// See `Traits::half_wide`.
    pub whole_wide: bool,
    /// See `Traits::few_short`.
    pub last_of_few: bool,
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
    /// `CooperativeMatrixKHR`.
    pub const MATRICES: u32 = 6022;
    /// `TensorAddressingNV`, and those of VK_NV_cooperative_matrix2 for its operations per element, tensor addressing
    /// and block loads.
    pub const NV_MATRIX: [u32; 4] = [5439, 5432, 5433, 5434];
    /// `CooperativeMatrixDecodeVectorNV`.
    pub const NV_DECODE_VECTOR: u32 = 5447;
}

/// VK_NV_cooperative_matrix2 and VK_NV_cooperative_matrix_decode_vector are newer than `ash`, so what the graph needs
/// of them is written out here, after vulkan_core.h.
const NV_MATRIX: &CStr = c"VK_NV_cooperative_matrix2";
const NV_DECODE_VECTOR: &CStr = c"VK_NV_cooperative_matrix_decode_vector";

/// VkPhysicalDeviceCooperativeMatrix2FeaturesNV with seven features and
/// VkPhysicalDeviceCooperativeMatrixDecodeVectorFeaturesNV with one.
#[repr(C)]
struct NvFeatures<const N: usize> {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    on: [vk::Bool32; N],
}

impl NvFeatures<7> {
    fn matrix(on: vk::Bool32) -> Self {
        NvFeatures { s_type: vk::StructureType::from_raw(1000593000), p_next: std::ptr::null_mut(), on: [on; 7] }
    }
}

impl NvFeatures<1> {
    fn decode_vector(on: vk::Bool32) -> Self {
        NvFeatures { s_type: vk::StructureType::from_raw(1000689000), p_next: std::ptr::null_mut(), on: [on] }
    }
}

// SAFETY: Vulkan allows both structs in this chain, and they start with a type and a pointer like all of them.
unsafe impl<const N: usize> vk::ExtendsPhysicalDeviceFeatures2 for NvFeatures<N> {}

/// VkPhysicalDeviceCooperativeMatrix2PropertiesNV.
#[repr(C)]
struct NvLimits {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    invocations: u32,
    dimension: u32,
    reserved_shared: u32,
}

// SAFETY: as above.
unsafe impl vk::ExtendsPhysicalDeviceProperties2 for NvLimits {}

/// VkCooperativeMatrixFlexibleDimensionsPropertiesNV.
#[repr(C)]
#[derive(Clone, Copy)]
struct NvShape {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    /// What the rows, columns and depth of a product must be multiples of.
    steps: [u32; 3],
    /// A, B, the sums and the result.
    types: [vk::ComponentTypeKHR; 4],
    saturating: vk::Bool32,
    scope: vk::ScopeKHR,
    invocations: u32,
}

type NvShapes = unsafe extern "system" fn(vk::PhysicalDevice, *mut u32, *mut NvShape) -> vk::Result;

/// The matrix shapes a card with `NV_MATRIX` can share between a workgroup.
fn nv_shapes(entry: &ash::Entry, instance: &ash::Instance, pd: vk::PhysicalDevice) -> Result<Vec<NvShape>, String> {
    let name = c"vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV";
    // SAFETY: the name is a string and the instance is live.
    let Some(f) = (unsafe { entry.get_instance_proc_addr(instance.handle(), name.as_ptr()) }) else {
        return Ok(Vec::new());
    };
    // SAFETY: this is the type vulkan_core.h gives the function of that name.
    let f: NvShapes = unsafe { std::mem::transmute(f) };
    let mut n = 0;
    // SAFETY: without an array the function writes only the count.
    unsafe { f(pd, &mut n, std::ptr::null_mut()) }.result().map_err(|e| err("matrix shapes", e))?;
    let float = vk::ComponentTypeKHR::FLOAT16;
    let empty = NvShape {
        s_type: vk::StructureType::from_raw(1000593001),
        p_next: std::ptr::null_mut(),
        steps: [0; 3],
        types: [float; 4],
        saturating: vk::TRUE,
        scope: vk::ScopeKHR::DEVICE,
        invocations: 0,
    };
    let mut shapes = vec![empty; n as usize];
    // SAFETY: the array has room for `n` structs with their types set. The driver lowers `n` if it has fewer.
    unsafe { f(pd, &mut n, shapes.as_mut_ptr()) }.result().map_err(|e| err("matrix shapes", e))?;
    shapes.truncate(n as usize);
    Ok(shapes)
}

/// Whether the shapes cover the tiles of the kernels, with the conditions of llama.cpp.
fn nv_shapes_fit(shapes: &[NvShape]) -> bool {
    let (half, float) = (vk::ComponentTypeKHR::FLOAT16, vk::ComponentTypeKHR::FLOAT32);
    let has = |sum, invocations, most: [u32; 3]| {
        shapes.iter().any(|s| {
            s.saturating == vk::FALSE
                && s.scope == vk::ScopeKHR::WORKGROUP
                && s.invocations == invocations
                && s.types == [half, half, sum, sum]
                && s.steps.iter().zip(most).all(|(step, most)| *step <= most)
        })
    };
    [half, float].iter().all(|sum| has(*sum, 128, [32, 16, 16]) && has(*sum, 256, [32, 32, 16]))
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

/// Where a buffer lives and who touches it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Place {
    /// Only the GPU reads and writes it.
    Device,
    /// Card memory the CPU fills once, through a mapping when the card allows it.
    Upload,
    /// What the CPU writes for each token: CPU memory, or mapped card memory with `Traits::card_inputs`.
    Input,
    /// CPU memory with a cached mapping, for the logits.
    Host,
}

/// The device with the number `sel`, else the first with `sel` in its name. With "" or "auto" it is the first discrete
/// GPU, else the first that is not a CPU driver.
fn choose(devices: &[(String, vk::PhysicalDeviceType)], sel: &str) -> Result<usize, String> {
    let sel = sel.trim();
    let part = sel.to_lowercase();
    let first = |fits: &dyn Fn(&str, vk::PhysicalDeviceType) -> bool| devices.iter().position(|(name, kind)| fits(name, *kind));
    if matches!(sel, "" | "auto") {
        let card = first(&|_, kind| kind == vk::PhysicalDeviceType::DISCRETE_GPU);
        return card.or_else(|| first(&|_, kind| kind != vk::PhysicalDeviceType::CPU)).ok_or("no Vulkan GPU found".into());
    }
    let numbered = sel.parse().ok().filter(|i| *i < devices.len());
    numbered.or_else(|| first(&|name, _| name.to_lowercase().contains(&part))).ok_or_else(|| format!("no Vulkan GPU '{sel}'"))
}

impl Gpu {
    /// Opens the device that `choose` picks.
    pub fn open(sel: &str, without: Without) -> Result<Arc<Gpu>, String> {
        // SAFETY: loads the system's Vulkan loader, whose initializers we have to trust like any driver's.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| err("no Vulkan loader", e))?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        // SAFETY: the create info only points at `app`, which outlives the call.
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }
            .map_err(|e| err("no Vulkan instance", e))?;
        let made = Self::open_on(&entry, &instance, sel, without);
        match made {
            Ok((dev, family, memory, limits, clock, capabilities, traits)) => {
                // SAFETY: `family` was requested with one queue when the device was created.
                let queue = Mutex::new(unsafe { dev.get_device_queue(family, 0) });
                Ok(Arc::new(Gpu {
                    _entry: entry,
                    instance,
                    dev,
                    queue,
                    family,
                    memory,
                    limits,
                    capabilities,
                    lost: AtomicBool::new(false),
                    clock,
                    traits,
                }))
            }
            Err(e) => {
                // SAFETY: nothing made from the instance is left when `open_on` fails.
                unsafe { instance.destroy_instance(None) };
                Err(e)
            }
        }
    }

    #[allow(clippy::type_complexity)]
    fn open_on(
        entry: &ash::Entry,
        instance: &ash::Instance,
        sel: &str,
        without: Without,
    ) -> Result<(ash::Device, u32, vk::PhysicalDeviceMemoryProperties, vk::PhysicalDeviceLimits, Clock, Vec<u32>, Traits), String> {
        // SAFETY: plain queries on a live instance.
        let all = unsafe { instance.enumerate_physical_devices() }.map_err(|e| err("no Vulkan device", e))?;
        let describe = |p: &vk::PhysicalDevice| {
            // SAFETY: as above.
            let p = unsafe { instance.get_physical_device_properties(*p) };
            (p.device_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), p.device_type)
        };
        let pd = all[choose(&all.iter().map(describe).collect::<Vec<_>>(), sel)?];

        // SAFETY: as above; the names are NUL-terminated arrays filled by the driver.
        let ext = unsafe { instance.enumerate_device_extension_properties(pd) }.map_err(|e| err("no device extensions", e))?;
        let has = |n: &CStr| ext.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
        let mut sizes = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut subgroups = vk::PhysicalDeviceSubgroupProperties::default();
        let mut amd = vk::PhysicalDeviceShaderCorePropertiesAMD::default();
        let mut nv = vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV::default();
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut dots = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
        let mut props = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut sizes)
            .push_next(&mut subgroups)
            .push_next(&mut driver)
            .push_next(&mut dots);
        if has(ash::amd::shader_core_properties::NAME) {
            props = props.push_next(&mut amd);
        }
        if has(ash::nv::shader_sm_builtins::NAME) {
            props = props.push_next(&mut nv);
        }
        let mut nv_limits = NvLimits {
            s_type: vk::StructureType::from_raw(1000593002),
            p_next: std::ptr::null_mut(),
            invocations: 0,
            dimension: 0,
            reserved_shared: 0,
        };
        if has(NV_MATRIX) {
            props = props.push_next(&mut nv_limits);
        }
        // SAFETY: every struct in the chain is a valid output struct for this query.
        unsafe { instance.get_physical_device_properties2(pd, &mut props) };
        let p = props.properties;
        let name = p.device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        let cores =
            (amd.shader_engine_count * amd.shader_arrays_per_engine_count * amd.compute_units_per_shader_array).max(nv.shader_sm_count);
        let lacks = |what: &str| Err(format!("{name} lacks {what}"));

        if vk::api_version_major(p.api_version) < 1 || vk::api_version_minor(p.api_version) < 3 {
            return lacks("Vulkan 1.3");
        }
        // Lavapipe, which runs the kernels on the CPU for tests, has only subgroups of 8. No card has been tested with
        // fewer than 32.
        let least = if p.device_type == vk::PhysicalDeviceType::CPU { 8 } else { 32 };
        if sizes.min_subgroup_size > 32 || sizes.max_subgroup_size < least {
            return lacks(&format!("subgroups of {least}"));
        }
        if p.limits.max_compute_shared_memory_size < LEAST_SHARED || p.limits.max_compute_work_group_invocations < LEAST_INVOCATIONS {
            return lacks("workgroups large enough for the kernels");
        }
        // How llama.cpp tells these generations apart, and what it leaves out on them.
        let is_amd = p.vendor_id == 0x1002;
        let rdna = is_amd && (sizes.min_subgroup_size, sizes.max_subgroup_size) == (32, 64);
        let rdna4 = rdna && has(c"VK_EXT_shader_float8");
        let rdna3 = rdna
            && !rdna4
            && amd.wavefronts_per_simd != 20
            && dots.integer_dot_product4x8_bit_packed_mixed_signedness_accelerated == vk::TRUE;
        let amd_own = driver.driver_id == vk::DriverId::AMD_PROPRIETARY;
        // AMD's own drivers list matrices on every GPU, also those that lack the hardware.
        let listed_only = is_amd && (amd_own || driver.driver_id == vk::DriverId::AMD_OPEN_SOURCE) && !rdna3 && !rdna4;
        // On Turing the driver compiles the float matrix kernels wrongly (llama.cpp pull request 19075).
        let turing = p.vendor_id == 0x10de && nv.shader_warps_per_sm == 32;

        let (mut h11, mut h12, mut h13, mut hcm) = Default::default();
        let mut have = vk::PhysicalDeviceFeatures2::default()
            .push_next::<vk::PhysicalDeviceVulkan11Features>(&mut h11)
            .push_next::<vk::PhysicalDeviceVulkan12Features>(&mut h12)
            .push_next::<vk::PhysicalDeviceVulkan13Features>(&mut h13);
        if has(ash::khr::cooperative_matrix::NAME) {
            have = have.push_next::<vk::PhysicalDeviceCooperativeMatrixFeaturesKHR>(&mut hcm);
        }
        let (mut hnv, mut hnv_vector) = (NvFeatures::matrix(vk::FALSE), NvFeatures::decode_vector(vk::FALSE));
        if has(NV_MATRIX) {
            have = have.push_next(&mut hnv);
        }
        if has(NV_DECODE_VECTOR) {
            have = have.push_next(&mut hnv_vector);
        }
        // SAFETY: a chain of valid output structs.
        unsafe { instance.get_physical_device_features2(pd, &mut have) };
        let int16 = have.features.shader_int16;
        let matrices = hcm.cooperative_matrix == vk::TRUE;
        let cm = ash::khr::cooperative_matrix::Instance::new(entry, instance);
        let mut shapes = Vec::new();
        if matrices {
            // SAFETY: the device has the extension.
            shapes = unsafe { cm.get_physical_device_cooperative_matrix_properties(pd) }.map_err(|e| err("cooperative matrices", e))?;
        }
        let shape = |ab: vk::ComponentTypeKHR, cr: vk::ComponentTypeKHR| {
            shapes.iter().any(|s| {
                (s.m_size, s.n_size, s.k_size, s.scope) == (16, 16, 16, vk::ScopeKHR::SUBGROUP)
                    && (s.a_type, s.b_type, s.c_type, s.result_type) == (ab, ab, cr, cr)
                    && s.saturating_accumulation == vk::FALSE
            })
        };
        let float_matrix = shape(vk::ComponentTypeKHR::FLOAT16, vk::ComponentTypeKHR::FLOAT32) && !listed_only && !turing;
        let int_matrix = shape(vk::ComponentTypeKHR::SINT8, vk::ComponentTypeKHR::SINT32) && rdna3;
        let nv = if has(NV_MATRIX) { nv_shapes(entry, instance, pd)? } else { Vec::new() };
        let nv_matrix = matrices
            && hnv.on == [vk::TRUE; 7]
            && [h12.buffer_device_address, h13.maintenance4] == [vk::TRUE; 2]
            && nv_limits.invocations >= 256
            && nv_limits.dimension >= 512
            && SCALES + nv_limits.reserved_shared <= p.limits.max_compute_shared_memory_size
            && nv_shapes_fit(&nv);
        let decode_vector = nv_matrix && hnv_vector.on == [vk::TRUE];
        if has(NV_MATRIX) {
            // All that decides, for a card nobody here has.
            log::debug!(
                "workgroup matrices {}: features {:?}, vector decoding {:?}, addresses {}, maintenance4 {}, invocations {}, \
                 dimension {}, shared memory {} of which {} reserved, 16-bit shapes {:?}",
                if nv_matrix { "fit" } else { "do not fit" },
                hnv.on,
                hnv_vector.on,
                h12.buffer_device_address,
                h13.maintenance4,
                nv_limits.invocations,
                nv_limits.dimension,
                p.limits.max_compute_shared_memory_size,
                nv_limits.reserved_shared,
                nv.iter()
                    .filter(|s| s.types[..2] == [vk::ComponentTypeKHR::FLOAT16; 2])
                    .map(|s| (s.steps, s.types[2].as_raw(), s.scope.as_raw(), s.invocations, s.saturating))
                    .collect::<Vec<_>>()
            );
        }
        if without.nv_hardware && h13.maintenance4 == vk::FALSE {
            return lacks("workgroup sizes from constants");
        }
        let all_there = [
            int16,
            h11.storage_buffer16_bit_access,
            h12.shader_float16,
            h12.shader_int8,
            h12.shader_subgroup_extended_types,
            h12.storage_buffer8_bit_access,
            h12.vulkan_memory_model,
            h13.subgroup_size_control,
            h13.compute_full_subgroups,
            h13.shader_integer_dot_product,
            h13.synchronization2,
        ];
        if all_there.contains(&vk::FALSE) {
            return lacks("a shader feature the kernels use");
        }

        // SAFETY: plain query.
        let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let family = families.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE)).ok_or("no compute queue")?;
        let family = family as u32;
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&[1.0])];
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .shader_float16(true)
            .shader_int8(true)
            .shader_subgroup_extended_types(true)
            .storage_buffer8_bit_access(true)
            .vulkan_memory_model(true)
            .buffer_device_address(nv_matrix);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .subgroup_size_control(true)
            .compute_full_subgroups(true)
            .shader_integer_dot_product(true)
            .synchronization2(true)
            .maintenance4(h13.maintenance4 == vk::TRUE);
        let mut fcm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut want = vk::PhysicalDeviceFeatures2::default()
            .features(vk::PhysicalDeviceFeatures::default().shader_int16(true))
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13);
        let mut names = Vec::new();
        let mut capabilities = capability::ALWAYS.to_vec();
        let offered = |op: &&(u32, vk::SubgroupFeatureFlags)| subgroups.supported_operations.contains(op.1);
        if subgroups.supported_stages.contains(vk::ShaderStageFlags::COMPUTE) {
            capabilities.extend(capability::SUBGROUPS.iter().filter(offered).map(|op| op.0));
        }
        if matrices {
            want = want.push_next(&mut fcm);
            capabilities.push(capability::MATRICES);
            names.push(ash::khr::cooperative_matrix::NAME.as_ptr());
        }
        let (mut fnv, mut fnv_vector) = (NvFeatures::matrix(vk::TRUE), NvFeatures::decode_vector(vk::TRUE));
        if nv_matrix {
            want = want.push_next(&mut fnv);
            capabilities.push(capability::ADDRESSES);
            capabilities.extend(capability::NV_MATRIX);
            names.push(NV_MATRIX.as_ptr());
        }
        if decode_vector {
            want = want.push_next(&mut fnv_vector);
            capabilities.push(capability::NV_DECODE_VECTOR);
            names.push(NV_DECODE_VECTOR.as_ptr());
        }
        if has(ash::ext::calibrated_timestamps::NAME) {
            names.push(ash::ext::calibrated_timestamps::NAME.as_ptr());
        }
        let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&names).push_next(&mut want);
        // SAFETY: every feature and extension asked for was reported by the device above.
        let dev = unsafe { instance.create_device(pd, &info, None) }.map_err(|e| err(&name, e))?;
        // SAFETY: plain query.
        let memory = unsafe { instance.get_physical_device_memory_properties(pd) };
        let on_card = |i: usize| memory.memory_heaps[memory.memory_types[i].heap_index as usize].size;
        let of = |want: vk::MemoryPropertyFlags| {
            let types = &memory.memory_types[..memory.memory_type_count as usize];
            (0..types.len()).filter(|i| types[*i].property_flags.contains(want)).map(on_card).max().unwrap_or(0)
        };
        // Without a resizable BAR the CPU sees 256 MB of the card, which the display may need.
        let mapped = !without.mapping && of(MAPPED_CARD) == of(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let traits = Traits {
            cores,
            subgroup: if sizes.max_subgroup_size >= 64 && !without.subgroup_64 { 64 } else { sizes.max_subgroup_size.min(32) },
            float_matrix: float_matrix && !without.float_matrix,
            // AMD's own driver crashes on this kernel, says llama.cpp.
            wide_attention: !amd_own && !without.wide_attention,
            int_matrix: int_matrix && !without.int_matrix,
            nv_matrix: (nv_matrix || without.nv_hardware) && !without.nv_matrix,
            decode_vector: (decode_vector || without.nv_hardware) && !without.decode_vector,
            half_sums: !without.half_sums,
            background: !without.background,
            own_handles: !without.own_handles,
            mark: without.driver_cache.then(|| SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_micros() as u32)),
            emulate: without.nv_hardware,
            offset_sums: amd_own,
            wrong_order: without.right_order,
            half_wide: without.whole_wide,
            few_tokens: !without.few_tokens,
            few_short: without.last_of_few,
            // An RTX 4070 generated 1% faster with floats, in all of five rounds. A Radeon 780M is equally fast.
            float_vectors: without.int_vectors || (p.vendor_id == 0x10de && !without.float_vectors),
            wide_vectors: !without.wide_vectors,
            direct_reads: p.vendor_id != 0x10de && !without.direct_reads,
            mapped,
            card_inputs: mapped && without.host_inputs,
            card_logits: without.host_logits,
            shared_bytes: p.limits.max_compute_shared_memory_size.min(if without.large_groups { LEAST_SHARED } else { u32::MAX }),
            invocations: p.limits.max_compute_work_group_invocations.min(if without.large_groups { LEAST_INVOCATIONS } else { u32::MAX }),
            name,
        };
        let now = has(ash::ext::calibrated_timestamps::NAME).then(|| ash::ext::calibrated_timestamps::Device::new(instance, &dev));
        let clock = Clock { bits: families[family as usize].timestamp_valid_bits, now };
        Ok((dev, family, memory, p.limits, clock, capabilities, traits))
    }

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

    pub fn buffer(self: &Arc<Self>, size: u64, place: Place) -> Result<Arc<Buffer>, String> {
        use vk::MemoryPropertyFlags as F;
        let size = size.max(16);
        let want = match place {
            Place::Upload if self.traits.mapped => MAPPED_CARD,
            Place::Input if self.traits.card_inputs => MAPPED_CARD,
            Place::Device | Place::Upload => F::DEVICE_LOCAL,
            Place::Input | Place::Host => F::HOST_CACHED | MAPPED,
        };
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let mut flags = vk::MemoryAllocateFlagsInfo::default();
        if self.capabilities.contains(&capability::ADDRESSES) {
            // Kernels with this capability turn any buffer they are given into pointers.
            usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
            flags = flags.flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        }
        let info = vk::BufferCreateInfo::default().size(size).usage(usage);
        // SAFETY: a valid create info; the handles go straight into `out`, whose drop frees them on every path.
        let buf = unsafe { self.dev.create_buffer(&info, None) }.map_err(|e| err("buffer", e))?;
        let mut out = Buffer { gpu: self.clone(), buf, mem: vk::DeviceMemory::null(), map: std::ptr::null_mut(), size };
        // SAFETY: `buf` was just created by this device.
        let req = unsafe { self.dev.get_buffer_memory_requirements(buf) };
        let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
        let heap = |i: usize| self.memory.memory_heaps[types[i].heap_index as usize].size;
        let ty = (0..types.len())
            .filter(|i| req.memory_type_bits >> i & 1 == 1 && types[*i].property_flags.contains(want) && heap(*i) >= req.size)
            .max_by_key(|i| (heap(*i), std::cmp::Reverse(*i)))
            .ok_or_else(|| format!("{} has no memory of the right kind for {} MiB", self.name(), req.size >> 20))?;
        let alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty as u32).push_next(&mut flags);
        // SAFETY: size and type come from the requirements of `buf`, which has no memory yet. The mapping covers
        // the whole allocation and lives until the memory is freed.
        unsafe {
            out.mem = self.dev.allocate_memory(&alloc, None).map_err(|e| err(&format!("{} MiB of GPU memory", req.size >> 20), e))?;
            self.dev.bind_buffer_memory(buf, out.mem, 0).map_err(|e| err("buffer memory", e))?;
            if want.contains(MAPPED) {
                let p = self.dev.map_memory(out.mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(|e| err("mapping", e))?;
                out.map = p.cast();
            }
        }
        Ok(Arc::new(out))
    }

    /// Copies `data` to `off` bytes into `to`, part of an `Upload` buffer.
    pub fn upload(self: &Arc<Self>, to: &Slice, off: u64, data: &[u8]) -> Result<(), String> {
        let len = data.len() as u64;
        assert!(off + len <= to.len, "upload outside its slice");
        let (buf, dst_offset) = (&to.buf, to.off + off);
        if !buf.map.is_null() {
            buf.write(dst_offset, data);
            return Ok(());
        }
        let host = self.buffer(len, Place::Host)?;
        host.write(0, data);
        self.fetch(&host, to, off, len)
    }

    /// Lets the card copy the first `len` bytes of `from` to `off` bytes into `to`.
    fn fetch(self: &Arc<Self>, from: &Buffer, to: &Slice, off: u64, len: u64) -> Result<(), String> {
        assert!(len <= from.size && off + len <= to.len, "copy outside a buffer");
        let region = [vk::BufferCopy { src_offset: 0, dst_offset: to.off + off, size: len }];
        // SAFETY: both buffers belong to this device, hold the region, have transfer usage like every buffer
        // and outlive the run, which waits for the GPU.
        self.transfer(|d, cmd| unsafe { d.cmd_copy_buffer(cmd, from.buf, to.buf.buf, &region) })
    }

    /// Fills whole buffers with zeros.
    pub fn clear(self: &Arc<Self>, bufs: &[&Arc<Buffer>]) -> Result<(), String> {
        self.transfer(|d, cmd| {
            for b in bufs {
                // SAFETY: the buffer belongs to this device, has transfer usage like every buffer and outlives the
                // run, which waits for the GPU.
                unsafe { d.cmd_fill_buffer(cmd, b.buf, 0, vk::WHOLE_SIZE, 0) };
            }
        })
    }

    /// Copies the whole of `from`, which is as large as `to`, once every run before is over.
    pub fn copy(self: &Arc<Self>, from: &Arc<Buffer>, to: &Arc<Buffer>) -> Result<(), String> {
        assert!(from.size == to.size && !Arc::ptr_eq(from, to), "bad copy");
        self.transfer(|d, cmd| {
            let written = vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE;
            let next = vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE;
            let b = [vk::MemoryBarrier::default().src_access_mask(written).dst_access_mask(next)];
            let before = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
            let region = [vk::BufferCopy { src_offset: 0, dst_offset: 0, size: from.size }];
            // SAFETY: both buffers belong to this device, have transfer usage like every buffer and outlive the run, which
            // waits for the GPU. The region is all of both, and they are not the same.
            unsafe {
                d.cmd_pipeline_barrier(cmd, before, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &b, &[], &[]);
                d.cmd_copy_buffer(cmd, from.buf, to.buf, &region);
            }
        })
    }

    /// Runs the transfers `write` records and waits for them.
    fn transfer(self: &Arc<Self>, write: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<(), String> {
        let mut once = Recording::new(self)?;
        let e = |e| err("copy to the card", e);
        // SAFETY: nothing was submitted yet.
        unsafe { once.commands(1) }.map_err(e)?;
        let (d, cmd) = (&self.dev, once.cmds[0]);
        let b = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        let (from, to) = (vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER);
        // SAFETY: the command buffer is new and only used here.
        unsafe { d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()) }.map_err(e)?;
        write(d, cmd);
        // SAFETY: as above; it is recording since the call before.
        unsafe {
            d.cmd_pipeline_barrier(cmd, from, to, vk::DependencyFlags::empty(), &b, &[], &[]);
            d.end_command_buffer(cmd).map_err(e)?;
        }
        once.run()
    }

    /// A pipeline that `compile` has to finish.
    pub fn pipeline(self: &Arc<Self>, k: &Kernel) -> Result<Arc<Pipeline>, String> {
        if let Some(c) = super::spirv::capabilities(&k.code).find(|c| !self.capabilities.contains(c)) {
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

    /// A recording of `steps` that a later `run` submits.
    pub fn record(self: &Arc<Self>, steps: Vec<Step>, copy: Option<(Slice, Slice)>, timing: Timing) -> Result<Recording, String> {
        let mut out = Recording::new(self)?;
        out.record(steps, copy, timing, false)?;
        Ok(out)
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

pub struct Buffer {
    gpu: Arc<Gpu>,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    /// Start of the mapping, or null for memory the CPU does not see.
    map: *mut u8,
    pub size: u64,
}

// SAFETY: the handles are plain ids and the mapping stays valid for the life of the buffer. Reads and writes
// through it only copy bytes, and callers wait for the GPU before touching a buffer it uses.
unsafe impl Send for Buffer {}
// SAFETY: as above. Several threads may write to one buffer at the same time, as when a model loads, but never to the
// same bytes: a writer only gets a part of the buffer that nobody else writes or reads until all of them are done.
// `Packer::place` gives every weight its own slice, and `copy_weights` gives every piece of one to a single thread.
unsafe impl Sync for Buffer {}

/// Copies to the card in pieces, each made in a small block that stays in the CPU's cache.
pub struct Uploader<'a> {
    gpu: &'a Arc<Gpu>,
    block: Vec<u8>,
    /// Holds a piece for the card to fetch when the CPU can't write to its memory.
    staging: Option<Arc<Buffer>>,
}

impl<'a> Uploader<'a> {
    pub fn new(gpu: &'a Arc<Gpu>) -> Uploader<'a> {
        Uploader { gpu, block: vec![0; 256 << 10], staging: None }
    }

    /// Fills `len` bytes from `off` within `to`, part of an `Upload` buffer. `fill` gets a block and where in the piece
    /// it lies.
    pub fn copy(&mut self, to: &Slice, off: u64, len: usize, fill: impl Fn(usize, &mut [u8]) -> Result<(), String>) -> Result<(), String> {
        assert!(off + len as u64 <= to.len, "upload outside its slice");
        let direct = !to.buf.map.is_null();
        if !direct && self.staging.as_ref().map_or(0, |b| b.size) < len as u64 {
            self.staging = Some(self.gpu.buffer(len as u64, Place::Host)?);
        }
        let (buf, base) = match &self.staging {
            Some(b) if !direct => (b, 0),
            _ => (&to.buf, to.off + off),
        };
        for at in (0..len).step_by(self.block.len()) {
            let n = self.block.len().min(len - at);
            fill(at, &mut self.block[..n])?;
            buf.write(base + at as u64, &self.block[..n]);
        }
        match direct {
            true => Ok(()),
            false => self.gpu.fetch(buf, to, off, len as u64),
        }
    }
}

/// Floats that only the CPU writes, in place, and that kernels read.
pub struct Input(Arc<Buffer>);

impl Input {
    pub fn new(gpu: &Arc<Gpu>, n: usize) -> Result<Input, String> {
        Ok(Input(gpu.buffer(n as u64 * 4, Place::Input)?))
    }

    /// For kernels to read. A run must have ended before the next `floats`.
    pub fn all(&self) -> Slice {
        self.0.all()
    }

    pub fn floats(&mut self, n: usize) -> &mut [f32] {
        assert!(!self.0.map.is_null() && n as u64 * 4 <= self.0.size, "write outside a mapped buffer");
        // SAFETY: the mapping lives as long as the buffer, is aligned to at least 64 bytes as the spec requires, and
        // every bit pattern is a valid f32. `&mut self` keeps other slices of it out, as nothing else here writes it.
        unsafe { std::slice::from_raw_parts_mut(self.0.map.cast(), n) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: recordings keep their buffers alive and wait for the GPU, so nothing uses this one any more.
        // Destroying null handles is allowed, and freeing memory unmaps it.
        unsafe {
            self.gpu.dev.destroy_buffer(self.buf, None);
            self.gpu.dev.free_memory(self.mem, None);
        }
    }
}

impl Buffer {
    pub fn write(&self, off: u64, data: &[u8]) {
        assert!(!self.map.is_null() && off + data.len() as u64 <= self.size, "write outside a mapped buffer");
        // SAFETY: the range is inside the mapping by the check above and cannot overlap a Rust slice.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.map.add(off as usize), data.len()) }
    }

    pub fn write_f32(&self, off: u64, data: &[f32]) {
        // SAFETY: any f32 is four initialized bytes, and u8 has no alignment needs.
        self.write(off, unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data)) });
    }

    /// Appends `n` floats from the start of the buffer to `out`.
    pub fn read_f32(&self, n: usize, out: &mut Vec<f32>) {
        assert!(!self.map.is_null() && n as u64 * 4 <= self.size, "read outside a mapped buffer");
        out.reserve(n);
        // SAFETY: source and reserved space both hold `n` floats, the mapping is aligned to at least 64 bytes as the
        // spec requires, and every bit pattern is a valid f32, so the new elements are initialized.
        unsafe {
            std::ptr::copy_nonoverlapping(self.map.cast::<f32>(), out.as_mut_ptr().add(out.len()), n);
            out.set_len(out.len() + n);
        }
    }

    pub fn all(self: &Arc<Self>) -> Slice {
        self.at(0, self.size)
    }

    pub fn at(self: &Arc<Self>, off: u64, len: u64) -> Slice {
        Slice { buf: self.clone(), off, len }
    }
}

/// A byte range of a buffer.
#[derive(Clone)]
pub struct Slice {
    buf: Arc<Buffer>,
    off: u64,
    len: u64,
}

impl Slice {
    pub fn buffer(&self) -> Arc<Buffer> {
        self.buf.clone()
    }

    /// `len` bytes from `off` within this slice.
    pub fn part(&self, off: u64, len: u64) -> Slice {
        assert!(off + len <= self.len, "part outside its slice");
        Slice { buf: self.buf.clone(), off: self.off + off, len }
    }

    fn overlaps(&self, o: &Slice) -> bool {
        self.buf.buf == o.buf.buf && self.off < o.off + o.len && o.off < self.off + self.len
    }
}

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
    pipe: OnceLock<vk::Pipeline>,
    layout: vk::PipelineLayout,
    set: vk::DescriptorSetLayout,
    bindings: usize,
    push: usize,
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
    cmds: Vec<vk::CommandBuffer>,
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
    unsafe fn commands(&mut self, submits: usize) -> Result<(), vk::Result> {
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
                if start.elapsed() > self.last + POLL_AFTER {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_card_is_chosen_by_number_or_name() {
        use vk::PhysicalDeviceType as Kind;
        let list = |all: &[(&str, Kind)]| all.iter().map(|(name, kind)| (name.to_string(), *kind)).collect::<Vec<_>>();
        let (cpu, inside) = (("llvmpipe (LLVM 21.1.8, 256 bits)", Kind::CPU), ("AMD Radeon 780M Graphics", Kind::INTEGRATED_GPU));
        let card = ("NVIDIA GeForce RTX 4070 Laptop GPU", Kind::DISCRETE_GPU);
        let all = list(&[cpu, inside, card]);
        for (sel, want) in
            [("0", 0), ("1", 1), ("4070", 2), ("780", 1), ("780m", 1), ("RTX 4070", 2), (" llvmpipe ", 0), ("", 2), ("auto", 2)]
        {
            assert_eq!(choose(&all, sel), Ok(want), "{sel:?}");
        }
        for sel in ["3", "4080", "Arc", "-1"] {
            assert_eq!(choose(&all, sel), Err(format!("no Vulkan GPU '{sel}'")));
        }
        assert_eq!(choose(&list(&[cpu, inside]), "auto"), Ok(1));
        for sel in ["", "auto"] {
            assert_eq!(choose(&list(&[cpu]), sel), Err("no Vulkan GPU found".into()));
        }
        assert!(choose(&[], "0").is_err() && choose(&[], "").is_err());
    }
}
