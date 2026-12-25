//! What the graph needs of the NVIDIA extensions that `ash` does not have.

use super::err;
use ash::vk;
use std::ffi::{c_void, CStr};

/// VK_NV_cooperative_matrix2 and VK_NV_cooperative_matrix_decode_vector are newer than `ash`, so what the graph needs
/// of them is written out here, after vulkan_core.h.
pub(super) const NV_MATRIX: &CStr = c"VK_NV_cooperative_matrix2";
pub(super) const NV_DECODE_VECTOR: &CStr = c"VK_NV_cooperative_matrix_decode_vector";

/// VkPhysicalDeviceCooperativeMatrix2FeaturesNV with seven features and
/// VkPhysicalDeviceCooperativeMatrixDecodeVectorFeaturesNV with one.
#[repr(C)]
pub(super) struct NvFeatures<const N: usize> {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    pub(super) on: [vk::Bool32; N],
}

impl NvLimits {
    pub(super) fn empty() -> NvLimits {
        let s_type = vk::StructureType::from_raw(1000593002);
        NvLimits { s_type, p_next: std::ptr::null_mut(), invocations: 0, dimension: 0, reserved_shared: 0 }
    }
}

impl NvFeatures<7> {
    pub(super) fn matrix(on: vk::Bool32) -> Self {
        NvFeatures { s_type: vk::StructureType::from_raw(1000593000), p_next: std::ptr::null_mut(), on: [on; 7] }
    }
}

impl NvFeatures<1> {
    pub(super) fn decode_vector(on: vk::Bool32) -> Self {
        NvFeatures { s_type: vk::StructureType::from_raw(1000689000), p_next: std::ptr::null_mut(), on: [on] }
    }
}

// SAFETY: Vulkan allows both structs in this chain, and they start with a type and a pointer like all of them.
unsafe impl<const N: usize> vk::ExtendsPhysicalDeviceFeatures2 for NvFeatures<N> {}

/// VkPhysicalDeviceCooperativeMatrix2PropertiesNV.
#[repr(C)]
pub(super) struct NvLimits {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    pub(super) invocations: u32,
    pub(super) dimension: u32,
    pub(super) reserved_shared: u32,
}

// SAFETY: as above.
unsafe impl vk::ExtendsPhysicalDeviceProperties2 for NvLimits {}

/// VkCooperativeMatrixFlexibleDimensionsPropertiesNV.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct NvShape {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    /// What the rows, columns and depth of a product must be multiples of.
    pub(super) steps: [u32; 3],
    /// A, B, the sums and the result.
    pub(super) types: [vk::ComponentTypeKHR; 4],
    pub(super) saturating: vk::Bool32,
    pub(super) scope: vk::ScopeKHR,
    pub(super) invocations: u32,
}

type NvShapes = unsafe extern "system" fn(vk::PhysicalDevice, *mut u32, *mut NvShape) -> vk::Result;

/// The matrix shapes a card with `NV_MATRIX` can share between a workgroup.
pub(super) fn nv_shapes(entry: &ash::Entry, instance: &ash::Instance, pd: vk::PhysicalDevice) -> Result<Vec<NvShape>, String> {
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
pub(super) fn nv_shapes_fit(shapes: &[NvShape]) -> bool {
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
