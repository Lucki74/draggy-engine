// From llama.cpp, ggml/src/ggml-vulkan/vulkan-shaders/mul_weight_scale.glsl
// at commit 4ad6576f7e67ee72ca812e6619a0333302aafc8f.
// MIT License, Copyright (c) 2023-2026 The ggml authors. Full text in LICENSE in this folder.
// Changes are marked "draggy-engine".
#if defined(DATA_D_BF16)
// Folds the weight scale into the bf16 store, before the single rounding.
// Requires the data_scale buffer and the scale_* push constants of the
// bf16-dst matmul variants (see mul_mm.comp for the layout).
float apply_weight_scale(const float val, const uint i0, const uint expert) {
    if (p.scale_ne0 == 0) {
        return val;
    }
#ifdef MUL_MAT_ID
    if (p.scale_per_expert == 1) {
        return val * data_scale[expert];
    }
    if (p.scale_per_expert == 2) {
        return val * data_scale[i0 + expert * p.scale_ne0];
    }
#endif
    return val * data_scale[p.scale_ne0 == 1 ? 0 : i0];
}
#else
#define apply_weight_scale(val, i0, expert) (val)
#endif
