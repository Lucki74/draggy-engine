#!/bin/sh
# Compiles the GLSL kernels to spv/ and records the hash of their sources.
# Needs glslc from shaderc. CI has no glslc, so the results are checked in and a test
# compares the hash with the sources.
# The mat_nv kernels for Q4_K and Q6_K need glslang 16.4 or newer for GL_NV_cooperative_matrix_decode_vector. GLSLANG
# names it. Its releases are at https://github.com/KhronosGroup/glslang/releases.
set -eu
export LC_ALL=C
cd "$(dirname "$0")"
mkdir -p spv
c() {
    out=$1 src=$2
    shift 2
    glslc -fshader-stage=compute --target-env=vulkan1.2 -O -Iggml "$@" "ggml/$src" -o "spv/$out.spv"
}
nv() {
    out=$1
    shift
    # llama.cpp compiles these for Vulkan 1.3 too.
    "${GLSLANG:-glslang}" -V --quiet -g0 --spirv-val --target-env vulkan1.3 -Iggml \
        "-P#extension GL_GOOGLE_include_directive : enable" "$@" ggml/mul_mm_cm2.comp -o "spv/$out.spv"
}
# The same kernels decoding one weight at a time, which needs no glslang. Without -O, as in llama.cpp.
nv1() {
    out=$1
    shift
    glslc -fshader-stage=compute --target-env=vulkan1.3 -Iggml "$@" ggml/mul_mm_cm2.comp -o "spv/$out.spv"
}
f32="-DA_TYPE=float -DB_TYPE=float -DD_TYPE=float -DFLOAT_TYPE=float -DFLOAT_TYPEV2=vec2"
b32="-DB_TYPE=float -DB_TYPEV2=vec2 -DB_TYPEV4=vec4"
mm="-DFLOAT16=1 -DCOOPMAT=1 -DACC_TYPE=float -DACC_TYPEV2=vec2 -DACC_TYPE_VEC4=vec4 -DFLOAT_TYPE=float16_t -DFLOAT_TYPEV2=f16vec2 -DFLOAT_TYPEV4=f16vec4 -DFLOAT_TYPEV8=f16mat2x4 -DD_TYPE_VEC4=vec4"
md="-DFLOAT16=1 -DACC_TYPE=float -DFLOAT_TYPE=float16_t -DFLOAT_TYPEV2=f16vec2 -DFLOAT_TYPEV4=f16vec4"
fa="-DFLOAT16=1 -DACC_TYPE=float -DACC_TYPEV2=vec2 -DACC_TYPEV4=vec4 -DFLOAT_TYPE=float16_t -DFLOAT_TYPEV2=f16vec2 -DFLOAT_TYPEV4=f16vec4 -DFLOAT_TYPE_MAX=float16_t(65504.0) -DQ_TYPE=float -DD_TYPE=float -DD_TYPEV4=vec4 -DDRAGGY_CAUSAL=1"
mf="-DFLOAT_TYPE=float -DFLOAT_TYPEV2=vec2 -DFLOAT_TYPEV4=vec4 -DACC_TYPE=float -DACC_TYPEV2=vec2 -DB_TYPE=float -DB_TYPE_SCALAR=float"
cm2="-DFLOAT16=1 -DFLOAT_TYPE=float16_t -DFLOAT_TYPEV2=f16vec2 -DFLOAT_TYPEV4=f16vec4 -DFLOAT_TYPEV8=f16mat2x4 -DLOAD_VEC_A=1 -DLOAD_VEC_B=1 -DB_TYPE=float16_t -DB_TYPE_SCALAR=float16_t -DB_TYPEV4=f16vec4"
kv="-DDRAGGY_KV_STORE=1 -DD_TYPE=float16_t"

# shellcheck disable=SC2086
{
    c rms_norm rms_norm.comp $f32 -DUSE_SUBGROUP_ADD=1
    c rms_norm_add rms_norm.comp $f32 -DUSE_SUBGROUP_ADD=1 -DRMS_NORM_ADD_FUSION=1 -DC_TYPE=float
    c quantize quantize_q8_1.comp -DQBLOCK_X4=1 -DUSE_SUBGROUPS=1
    # One subgroup per workgroup, or several that add up through shared memory.
    for w in "" _wide; do
        sum=$([ -z "$w" ] && echo _NO_SHMEM || true)
        mv="-DFLOAT_TYPE=float -DFLOAT_TYPEV2=vec2 -DACC_TYPE=float -DUSE_SUBGROUP_ADD$sum=1"
        for d in "" _kv; do
            to=$([ -z "$d" ] && echo "-DD_TYPE=float" || echo "$kv")
            c mat_vec_q4_k$w$d mul_mat_vecq.comp $mv -DDATA_A_Q4_K=1 $to
            c mat_vec_q4_k_float$w$d mul_mat_vec_q4_k.comp $mv -DDATA_A_Q4_K=1 $b32 $to
            c mat_vec_q6_k$w$d mul_mat_vec_q6_k.comp $mv -DDATA_A_Q6_K=1 $b32 $to
            c mat_vec_q5_k$w$d mul_mat_vecq.comp $mv -DDATA_A_Q5_K=1 $to
            c mat_vec_q8_0$w$d mul_mat_vecq.comp $mv -DDATA_A_Q8_0=1 $to
            c mat_vec_f16$w$d mul_mat_vec.comp $mv -DDATA_A_F16=1 $b32 $to
            c mat_vec_bf16$w$d mul_mat_vec.comp $mv -DDATA_A_BF16=1 $b32 $to
            c mat_vec_f32$w$d mul_mat_vec.comp $mv -DDATA_A_F32=1 $b32 $to
        done
    done
    for t in q4_k q5_k q6_k q8_0 f16; do
        T=$(echo $t | tr a-z A-Z)
        case $t in
            q4_k | q6_k) nv="nv" vectors="-DGGML_VULKAN_COOPMAT2_DECODE_VECTOR=1" ;;
            *) nv="nv1" vectors="" ;;
        esac
        for s in "" _half; do
            a="$cm2 $vectors -DDATA_A_$T=1 -DACC_TYPE=float -DACC_TYPEV2=vec2 -DACC_TYPE_VEC4=vec4"
            [ -z "$s" ] || a="$cm2 $vectors -DDATA_A_$T=1 -DACC_TYPE=float16_t -DACC_TYPEV2=f16vec2 -DACC_TYPE_VEC4=f16vec4 -DACC_F16=1 -DACC_TYPE_MAX=float16_t(65504.0)"
            $nv mat_nv_$t$s $a -DD_TYPE=float
            $nv mat_nv_$t${s}_add $a -DD_TYPE=float -DDRAGGY_RESIDUAL=1
            $nv mat_nv_$t${s}_kv $a $kv
        done
    done
    for t in q4_k q5_k q6_k q8_0; do
        T=$(echo $t | tr a-z A-Z)
        c mat_mul_$t mul_mmq_cm1.comp $mm -DDATA_A_$T=1 -DD_TYPE=float
        c mat_mul_${t}_add mul_mmq_cm1.comp $mm -DDATA_A_$T=1 -DD_TYPE=float -DDRAGGY_RESIDUAL=1
        c mat_mul_${t}_kv mul_mmq_cm1.comp $mm -DDATA_A_$T=1 -DD_TYPE=float16_t -DDRAGGY_KV_STORE=1
        # For tiles of 256 tokens. Those for Q6_K have half as many rows instead.
        if [ $t != q6_k ]; then
            c mat_mul_${t}_short mul_mmq_cm1.comp $mm -DBK_STEP=2 -DDATA_A_$T=1 -DD_TYPE=float
            c mat_mul_${t}_short_add mul_mmq_cm1.comp $mm -DBK_STEP=2 -DDATA_A_$T=1 -DD_TYPE=float -DDRAGGY_RESIDUAL=1
            c mat_mul_${t}_short_kv mul_mmq_cm1.comp $mm -DBK_STEP=2 -DDATA_A_$T=1 -DD_TYPE=float16_t -DDRAGGY_KV_STORE=1
        fi
        c mat_dot_$t mul_mmq.comp $md -DDATA_A_$T=1 -DD_TYPE=float
        c mat_dot_${t}_add mul_mmq.comp $md -DDATA_A_$T=1 -DD_TYPE=float -DDRAGGY_RESIDUAL=1
        c mat_dot_${t}_kv mul_mmq.comp $md -DDATA_A_$T=1 -DD_TYPE=float16_t -DDRAGGY_KV_STORE=1
    done
    # These read float activations.
    for t in f16 bf16 f32; do
        T=$(echo $t | tr a-z A-Z)
        a="$mf -DDATA_A_$T=1"
        [ $t != bf16 ] || a="$a -DTO_FLOAT_TYPE=bf16_to_fp32"
        c mat_float_$t mul_mm.comp $a -DD_TYPE=float
        c mat_float_${t}_add mul_mm.comp $a -DD_TYPE=float -DDRAGGY_RESIDUAL=1
        c mat_float_${t}_kv mul_mm.comp $a $kv
    done
    c halve contig_copy.comp -DA_TYPE=float -DD_TYPE=float16_t
    c rope rope_norm.comp -DA_TYPE=float -DROPE_D_TYPE=float
    c rope_kv rope_norm.comp -DA_TYPE=float -DROPE_D_TYPE=float16_t
    c rope_halves rope_neox.comp -DA_TYPE=float -DROPE_D_TYPE=float
    c rope_halves_kv rope_neox.comp -DA_TYPE=float -DROPE_D_TYPE=float16_t
    c attention_one flash_attn_cm1.comp $fa -DCOOPMAT=1 -DDATA_A_IQ4_NL=1
    c attention flash_attn_cm1_flip.comp $fa -DCOOPMAT=1
    c attention_plain flash_attn.comp $fa -DDATA_A_IQ4_NL=1
    c attention_reduce flash_attn_split_k_reduce.comp
    c swiglu swiglu.comp -DA_TYPE=float -DD_TYPE=float
    c geglu geglu.comp -DA_TYPE=float -DD_TYPE=float
    c add add.comp $f32
    c delta_conv delta_conv.comp
    c delta_keep delta_keep.comp
    c gated_delta_net gated_delta_net.comp
    c delta_gate delta_gate.comp
    c ngram_gate ngram_gate.comp
    c ngram_add ngram_add.comp
    c hyper_repeat hyper_connection.comp -DHYPER_STEP=REPEAT
    c hyper_low hyper_connection.comp -DHYPER_STEP=LOW
    c hyper_mix hyper_connection.comp -DHYPER_STEP=MIX
    c hyper_share hyper_connection.comp -DHYPER_STEP=SHARE
    c attention_gate attention_gate.comp
}
cat build.sh ggml/*.comp ggml/*.glsl | sha256sum | cut -d' ' -f1 > spv/SOURCES.sha256
