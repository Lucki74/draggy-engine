//! Which card to use, what it can do and how the kernels run on it.

use super::nv::{nv_shapes, nv_shapes_fit, NvFeatures, NvLimits, NV_DECODE_VECTOR, NV_MATRIX};
use super::{capability, err, Clock, Gpu};
use crate::graph::spirv::HalfModes;
use ash::vk;
use std::ffi::CStr;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

/// Shared memory and invocations of a workgroup that every card needs to have.
const LEAST_SHARED: u32 = 32 << 10;
const LEAST_INVOCATIONS: u32 = 256;
/// Distinct storage buffer bindings the attention kernels need in one compute stage.
const LEAST_STORAGE_BUFFERS: u32 = 10;
/// Shared memory of the kernels for `Traits::nv_matrix`: 8 scales and offsets for each of 128 rows and 2 spare ones.
const SCALES: u32 = 8 * 130 * 8;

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
    /// Those kernels have a tile of 256 tokens beside the ones of up to 128. Nobody has measured whether it is faster.
    pub long_tiles: bool,
    /// Matrix kernels use VK_NV_cooperative_matrix2: matrices of 16-bit floats that a whole workgroup shares, into
    /// which the driver loads the weights with a function that decodes them.
    pub nv_matrix: bool,
    /// The driver can call a function that decodes four weights at a time.
    pub decode_vector: bool,
    /// Those kernels add up in 16 bits instead of 32, as llama.cpp does.
    pub half_sums: bool,
    /// What every kernel asks of its 16-bit floats, as far as the driver can do it.
    pub half_modes: HalfModes,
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
    /// Waits ask the GPU all the time near their end, which wakes the thread sooner than the driver does.
    pub polls: bool,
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
    pub half_modes: bool,
    pub direct_reads: bool,
    pub mapping: bool,
    pub wide_vectors: bool,
    pub float_vectors: bool,
    /// Shared memory past the 32 KB that AMD's Windows driver has, and workgroups past 256.
    pub large_groups: bool,
    pub few_tokens: bool,
    /// These four leave out what the graph does by default.
    pub int_vectors: bool,
    pub host_inputs: bool,
    pub host_logits: bool,
    /// See `Traits::long_tiles`.
    pub tile_limit: bool,
    /// Sleeps until the GPU is done instead of asking all the time near the end.
    pub polling: bool,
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

fn device_name(p: &vk::PhysicalDeviceProperties) -> String {
    p.device_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

fn pick(instance: &ash::Instance, sel: &str) -> Result<vk::PhysicalDevice, String> {
    // SAFETY: plain queries on a live instance.
    let all = unsafe { instance.enumerate_physical_devices() }.map_err(|e| err("no Vulkan device", e))?;
    let describe = |p: &vk::PhysicalDevice| {
        // SAFETY: as above.
        let p = unsafe { instance.get_physical_device_properties(*p) };
        (device_name(&p), p.device_type)
    };
    Ok(all[choose(&all.iter().map(describe).collect::<Vec<_>>(), sel)?])
}

/// The extensions a device offers.
struct Extensions(Vec<vk::ExtensionProperties>);

impl Extensions {
    fn has(&self, name: &CStr) -> bool {
        self.0.iter().any(|e| e.extension_name_as_c_str() == Ok(name))
    }
}

/// What a device says about itself.
struct Card {
    pd: vk::PhysicalDevice,
    ext: Extensions,
    name: String,
    p: vk::PhysicalDeviceProperties,
    /// Compute units, or 0 when the driver does not say.
    cores: u32,
    /// The smallest and the largest subgroup.
    subgroup_sizes: (u32, u32),
    subgroup_stages: vk::ShaderStageFlags,
    subgroup_operations: vk::SubgroupFeatureFlags,
    driver: vk::DriverId,
    /// Mixed-sign dot products of packed bytes are accelerated.
    packed_dots: bool,
    amd_wavefronts: u32,
    nv_warps: u32,
    nv_limits: NvLimits,
    half_modes: HalfModes,
}

impl Card {
    fn query(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Result<Card, String> {
        // SAFETY: plain query; the names are NUL-terminated arrays filled by the driver.
        let ext = unsafe { instance.enumerate_device_extension_properties(pd) }.map_err(|e| err("no device extensions", e))?;
        let ext = Extensions(ext);
        let mut sizes = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut subgroups = vk::PhysicalDeviceSubgroupProperties::default();
        let mut amd = vk::PhysicalDeviceShaderCorePropertiesAMD::default();
        let mut nv = vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV::default();
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut dots = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
        let mut floats = vk::PhysicalDeviceFloatControlsProperties::default();
        let mut props = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut sizes)
            .push_next(&mut subgroups)
            .push_next(&mut driver)
            .push_next(&mut dots)
            .push_next(&mut floats);
        if ext.has(ash::amd::shader_core_properties::NAME) {
            props = props.push_next(&mut amd);
        }
        if ext.has(ash::nv::shader_sm_builtins::NAME) {
            props = props.push_next(&mut nv);
        }
        let mut nv_limits = NvLimits::empty();
        if ext.has(NV_MATRIX) {
            props = props.push_next(&mut nv_limits);
        }
        // SAFETY: every struct in the chain is a valid output struct for this query.
        unsafe { instance.get_physical_device_properties2(pd, &mut props) };
        let p = props.properties;
        let cores =
            (amd.shader_engine_count * amd.shader_arrays_per_engine_count * amd.compute_units_per_shader_array).max(nv.shader_sm_count);
        Ok(Card {
            pd,
            ext,
            name: device_name(&p),
            p,
            cores,
            subgroup_sizes: (sizes.min_subgroup_size, sizes.max_subgroup_size),
            subgroup_stages: subgroups.supported_stages,
            subgroup_operations: subgroups.supported_operations,
            driver: driver.driver_id,
            packed_dots: dots.integer_dot_product4x8_bit_packed_mixed_signedness_accelerated == vk::TRUE,
            amd_wavefronts: amd.wavefronts_per_simd,
            nv_warps: nv.shader_warps_per_sm,
            nv_limits,
            half_modes: half_modes(&floats),
        })
    }

    fn lacks<T>(&self, what: &str) -> Result<T, String> {
        Err(format!("{} lacks {what}", self.name))
    }

    /// The limits every card needs.
    fn check_limits(&self) -> Result<(), String> {
        if vk::api_version_major(self.p.api_version) < 1 || vk::api_version_minor(self.p.api_version) < 3 {
            return self.lacks("Vulkan 1.3");
        }
        // Lavapipe, which runs the kernels on the CPU for tests, has only subgroups of 8. No card has been tested with
        // fewer than 32.
        let least = if self.p.device_type == vk::PhysicalDeviceType::CPU { 8 } else { 32 };
        if self.subgroup_sizes.0 > 32 || self.subgroup_sizes.1 < least {
            return self.lacks(&format!("subgroups of {least}"));
        }
        let limits = &self.p.limits;
        if limits.max_compute_shared_memory_size < LEAST_SHARED || limits.max_compute_work_group_invocations < LEAST_INVOCATIONS {
            return self.lacks("workgroups large enough for the kernels");
        }
        if !has_enough_storage_buffers(limits) {
            return self.lacks(&format!("{LEAST_STORAGE_BUFFERS} storage buffers per stage"));
        }
        Ok(())
    }

    /// AMD's own driver, not Mesa's and not the open one.
    fn amd_own(&self) -> bool {
        self.driver == vk::DriverId::AMD_PROPRIETARY
    }
}

/// The features of a device that the graph asks about.
struct Features {
    cooperative_matrix: bool,
    nv_matrix: [vk::Bool32; 7],
    nv_decode_vector: vk::Bool32,
    buffer_device_address: vk::Bool32,
    maintenance4: vk::Bool32,
    /// Every one of the features that all kernels use.
    all_there: bool,
}

impl Features {
    fn query(instance: &ash::Instance, card: &Card) -> Features {
        let (mut h11, mut h12, mut h13, mut hcm) = Default::default();
        let mut have = vk::PhysicalDeviceFeatures2::default()
            .push_next::<vk::PhysicalDeviceVulkan11Features>(&mut h11)
            .push_next::<vk::PhysicalDeviceVulkan12Features>(&mut h12)
            .push_next::<vk::PhysicalDeviceVulkan13Features>(&mut h13);
        if card.ext.has(ash::khr::cooperative_matrix::NAME) {
            have = have.push_next::<vk::PhysicalDeviceCooperativeMatrixFeaturesKHR>(&mut hcm);
        }
        let (mut hnv, mut hnv_vector) = (NvFeatures::matrix(vk::FALSE), NvFeatures::decode_vector(vk::FALSE));
        if card.ext.has(NV_MATRIX) {
            have = have.push_next(&mut hnv);
        }
        if card.ext.has(NV_DECODE_VECTOR) {
            have = have.push_next(&mut hnv_vector);
        }
        // SAFETY: a chain of valid output structs.
        unsafe { instance.get_physical_device_features2(card.pd, &mut have) };
        let all_there = [
            have.features.shader_int16,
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
        Features {
            cooperative_matrix: hcm.cooperative_matrix == vk::TRUE,
            nv_matrix: hnv.on,
            nv_decode_vector: hnv_vector.on[0],
            buffer_device_address: h12.buffer_device_address,
            maintenance4: h13.maintenance4,
            all_there: !all_there.contains(&vk::FALSE),
        }
    }
}

/// The cooperative matrices whose kernels work on a card.
struct Matrices {
    float: bool,
    int: bool,
    nv: bool,
    decode_vector: bool,
}

impl Matrices {
    fn query(entry: &ash::Entry, instance: &ash::Instance, card: &Card, have: &Features) -> Result<Matrices, String> {
        let p = &card.p;
        // How llama.cpp tells these generations apart, and what it leaves out on them.
        let is_amd = p.vendor_id == 0x1002;
        let rdna = is_amd && card.subgroup_sizes == (32, 64);
        let rdna4 = rdna && card.ext.has(c"VK_EXT_shader_float8");
        let rdna3 = rdna && !rdna4 && card.amd_wavefronts != 20 && card.packed_dots;
        // AMD's own drivers list matrices on every GPU, also those that lack the hardware.
        let listed_only = is_amd && (card.amd_own() || card.driver == vk::DriverId::AMD_OPEN_SOURCE) && !rdna3 && !rdna4;
        // On Turing the driver compiles the float matrix kernels wrongly (llama.cpp pull request 19075).
        let turing = p.vendor_id == 0x10de && card.nv_warps == 32;

        let cm = ash::khr::cooperative_matrix::Instance::new(entry, instance);
        let mut shapes = Vec::new();
        if have.cooperative_matrix {
            // SAFETY: the device has the extension.
            let listed = unsafe { cm.get_physical_device_cooperative_matrix_properties(card.pd) };
            shapes = listed.map_err(|e| err("cooperative matrices", e))?;
        }
        let shape = |ab: vk::ComponentTypeKHR, cr: vk::ComponentTypeKHR| {
            shapes.iter().any(|s| {
                (s.m_size, s.n_size, s.k_size, s.scope) == (16, 16, 16, vk::ScopeKHR::SUBGROUP)
                    && (s.a_type, s.b_type, s.c_type, s.result_type) == (ab, ab, cr, cr)
                    && s.saturating_accumulation == vk::FALSE
            })
        };
        let float = shape(vk::ComponentTypeKHR::FLOAT16, vk::ComponentTypeKHR::FLOAT32) && !listed_only && !turing;
        let int = shape(vk::ComponentTypeKHR::SINT8, vk::ComponentTypeKHR::SINT32) && rdna3;
        let has_nv = card.ext.has(NV_MATRIX);
        let nv_listed = if has_nv { nv_shapes(entry, instance, card.pd)? } else { Vec::new() };
        let limits = &card.nv_limits;
        let nv = have.cooperative_matrix
            && have.nv_matrix == [vk::TRUE; 7]
            && [have.buffer_device_address, have.maintenance4] == [vk::TRUE; 2]
            && limits.invocations >= 256
            && limits.dimension >= 512
            && SCALES + limits.reserved_shared <= p.limits.max_compute_shared_memory_size
            && nv_shapes_fit(&nv_listed);
        let decode_vector = nv && have.nv_decode_vector == vk::TRUE;
        if has_nv {
            // All that decides, for a card nobody here has.
            log::debug!(
                "workgroup matrices {}: features {:?}, vector decoding {:?}, addresses {}, maintenance4 {}, invocations {}, \
                 dimension {}, shared memory {} of which {} reserved, 16-bit shapes {:?}",
                if nv { "fit" } else { "do not fit" },
                have.nv_matrix,
                [have.nv_decode_vector],
                have.buffer_device_address,
                have.maintenance4,
                limits.invocations,
                limits.dimension,
                p.limits.max_compute_shared_memory_size,
                limits.reserved_shared,
                nv_listed
                    .iter()
                    .filter(|s| s.types[..2] == [vk::ComponentTypeKHR::FLOAT16; 2])
                    .map(|s| (s.steps, s.types[2].as_raw(), s.scope.as_raw(), s.invocations, s.saturating))
                    .collect::<Vec<_>>()
            );
        }
        Ok(Matrices { float, int, nv, decode_vector })
    }
}

/// What a `Gpu` keeps of the device it opened.
struct Opened {
    dev: ash::Device,
    family: u32,
    memory: vk::PhysicalDeviceMemoryProperties,
    limits: vk::PhysicalDeviceLimits,
    clock: Clock,
    capabilities: Vec<u32>,
    traits: Traits,
}

/// Creates the device with every feature the kernels for this card need. Returns it with the SPIR-V capabilities
/// those features allow.
fn create(
    instance: &ash::Instance,
    card: &Card,
    have: &Features,
    matrices: &Matrices,
    family: u32,
) -> Result<(ash::Device, Vec<u32>), String> {
    let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&[1.0])];
    let mut f11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
        .shader_float16(true)
        .shader_int8(true)
        .shader_subgroup_extended_types(true)
        .storage_buffer8_bit_access(true)
        .vulkan_memory_model(true)
        .buffer_device_address(matrices.nv);
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
        .subgroup_size_control(true)
        .compute_full_subgroups(true)
        .shader_integer_dot_product(true)
        .synchronization2(true)
        .maintenance4(have.maintenance4 == vk::TRUE);
    let mut fcm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
    let mut want = vk::PhysicalDeviceFeatures2::default()
        .features(vk::PhysicalDeviceFeatures::default().shader_int16(true))
        .push_next(&mut f11)
        .push_next(&mut f12)
        .push_next(&mut f13);
    let mut names = Vec::new();
    let mut capabilities = capability::ALWAYS.to_vec();
    let offered = |op: &&(u32, vk::SubgroupFeatureFlags)| card.subgroup_operations.contains(op.1);
    if card.subgroup_stages.contains(vk::ShaderStageFlags::COMPUTE) {
        capabilities.extend(capability::SUBGROUPS.iter().filter(offered).map(|op| op.0));
    }
    if card.half_modes.round_even {
        capabilities.push(capability::ROUND_EVEN);
    }
    if card.half_modes.keep_small {
        capabilities.push(capability::KEEP_SMALL);
    }
    if have.cooperative_matrix {
        want = want.push_next(&mut fcm);
        capabilities.push(capability::MATRICES);
        names.push(ash::khr::cooperative_matrix::NAME.as_ptr());
    }
    let (mut fnv, mut fnv_vector) = (NvFeatures::matrix(vk::TRUE), NvFeatures::decode_vector(vk::TRUE));
    if matrices.nv {
        want = want.push_next(&mut fnv);
        capabilities.push(capability::ADDRESSES);
        capabilities.extend(capability::NV_MATRIX);
        names.push(NV_MATRIX.as_ptr());
    }
    if matrices.decode_vector {
        want = want.push_next(&mut fnv_vector);
        capabilities.push(capability::NV_DECODE_VECTOR);
        names.push(NV_DECODE_VECTOR.as_ptr());
    }
    if card.ext.has(ash::ext::calibrated_timestamps::NAME) {
        names.push(ash::ext::calibrated_timestamps::NAME.as_ptr());
    }
    let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&names).push_next(&mut want);
    // SAFETY: every feature and extension asked for was reported by the device in `have` and `card`.
    let dev = unsafe { instance.create_device(card.pd, &info, None) }.map_err(|e| err(&card.name, e))?;
    Ok((dev, capabilities))
}

/// The modes for 16-bit floats that a kernel may ask for on this driver.
fn half_modes(p: &vk::PhysicalDeviceFloatControlsProperties) -> HalfModes {
    // With `NONE`, 32-bit floats would need the same mode. With `_32_BIT_ONLY`, 64-bit ones would, and no kernel has any.
    let apart = |i: vk::ShaderFloatControlsIndependence| i != vk::ShaderFloatControlsIndependence::NONE;
    HalfModes {
        round_even: p.shader_rounding_mode_rte_float16 == vk::TRUE && apart(p.rounding_mode_independence),
        keep_small: p.shader_denorm_preserve_float16 == vk::TRUE && apart(p.denorm_behavior_independence),
    }
}

/// How the kernels run on this card.
fn traits(card: Card, matrices: &Matrices, mapped: bool, without: Without) -> Traits {
    let p = card.p;
    let amd_own = card.amd_own();
    let most_subgroup = card.subgroup_sizes.1;
    Traits {
        cores: card.cores,
        subgroup: if most_subgroup >= 64 && !without.subgroup_64 { 64 } else { most_subgroup.min(32) },
        float_matrix: matrices.float && !without.float_matrix,
        // AMD's own driver crashes on this kernel, says llama.cpp.
        wide_attention: !amd_own && !without.wide_attention,
        int_matrix: matrices.int && !without.int_matrix,
        long_tiles: without.tile_limit,
        nv_matrix: (matrices.nv || without.nv_hardware) && !without.nv_matrix,
        decode_vector: (matrices.decode_vector || without.nv_hardware) && !without.decode_vector,
        half_sums: !without.half_sums,
        half_modes: if without.half_modes { HalfModes::default() } else { card.half_modes },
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
        polls: !without.polling,
        shared_bytes: p.limits.max_compute_shared_memory_size.min(if without.large_groups { LEAST_SHARED } else { u32::MAX }),
        invocations: p.limits.max_compute_work_group_invocations.min(if without.large_groups { LEAST_INVOCATIONS } else { u32::MAX }),
        name: card.name,
    }
}

/// Creates a device on the card that `sel` picks.
fn open_on(entry: &ash::Entry, instance: &ash::Instance, sel: &str, without: Without) -> Result<Opened, String> {
    let card = Card::query(instance, pick(instance, sel)?)?;
    card.check_limits()?;
    let have = Features::query(instance, &card);
    let matrices = Matrices::query(entry, instance, &card, &have)?;
    if without.nv_hardware && have.maintenance4 == vk::FALSE {
        return card.lacks("workgroup sizes from constants");
    }
    if !have.all_there {
        return card.lacks("a shader feature the kernels use");
    }

    // SAFETY: plain query.
    let families = unsafe { instance.get_physical_device_queue_family_properties(card.pd) };
    let family = families.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE)).ok_or("no compute queue")?;
    let (dev, capabilities) = create(instance, &card, &have, &matrices, family as u32)?;
    // SAFETY: plain query.
    let memory = unsafe { instance.get_physical_device_memory_properties(card.pd) };
    let on_card = |i: usize| memory.memory_heaps[memory.memory_types[i].heap_index as usize].size;
    let of = |want: vk::MemoryPropertyFlags| {
        let types = &memory.memory_types[..memory.memory_type_count as usize];
        (0..types.len()).filter(|i| types[*i].property_flags.contains(want)).map(on_card).max().unwrap_or(0)
    };
    // Without a resizable BAR the CPU sees 256 MB of the card, which the display may need.
    let mapped = !without.mapping && of(super::buffer::MAPPED_CARD) == of(vk::MemoryPropertyFlags::DEVICE_LOCAL);
    let now = card.ext.has(ash::ext::calibrated_timestamps::NAME).then(|| ash::ext::calibrated_timestamps::Device::new(instance, &dev));
    let clock = Clock { bits: families[family].timestamp_valid_bits, now };
    let limits = card.p.limits;
    let traits = traits(card, &matrices, mapped, without);
    Ok(Opened { dev, family: family as u32, memory, limits, clock, capabilities, traits })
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
        match open_on(&entry, &instance, sel, without) {
            Ok(Opened { dev, family, memory, limits, clock, capabilities, traits }) => {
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
}

fn has_enough_storage_buffers(limits: &vk::PhysicalDeviceLimits) -> bool {
    limits.max_per_stage_descriptor_storage_buffers >= LEAST_STORAGE_BUFFERS
        && limits.max_descriptor_set_storage_buffers >= LEAST_STORAGE_BUFFERS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_devices_with_fewer_than_ten_storage_buffers() {
        let with = |per_stage, per_set| {
            vk::PhysicalDeviceLimits::default()
                .max_per_stage_descriptor_storage_buffers(per_stage)
                .max_descriptor_set_storage_buffers(per_set)
        };
        assert!(!has_enough_storage_buffers(&with(9, 16)));
        assert!(!has_enough_storage_buffers(&with(16, 9)));
        assert!(has_enough_storage_buffers(&with(10, 10)));
        assert!(has_enough_storage_buffers(&with(16, 16)));
    }

    #[test]
    fn modes_for_halves_need_a_driver_that_sets_them_apart() {
        use vk::ShaderFloatControlsIndependence as Apart;
        let modes = |round, keep, rounding, small| {
            let p = vk::PhysicalDeviceFloatControlsProperties::default()
                .shader_rounding_mode_rte_float16(round)
                .shader_denorm_preserve_float16(keep)
                .rounding_mode_independence(rounding)
                .denorm_behavior_independence(small);
            let m = half_modes(&p);
            (m.round_even, m.keep_small)
        };
        for apart in [Apart::ALL, Apart::TYPE_32_ONLY] {
            for (round, keep) in [(true, true), (true, false), (false, true), (false, false)] {
                assert_eq!(modes(round, keep, apart, apart), (round, keep));
            }
        }
        assert_eq!(modes(true, true, Apart::NONE, Apart::ALL), (false, true));
        assert_eq!(modes(true, true, Apart::ALL, Apart::NONE), (true, false));
    }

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
