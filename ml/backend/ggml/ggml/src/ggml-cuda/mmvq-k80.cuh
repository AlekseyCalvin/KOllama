#pragma once

#include "common.cuh"

// IQ4_NL's 16 values (kvalues_iq4nl) plus 128, as the bytes of 4 words. For the 4 indices in the low 16 bits of
// sel, one 4-bit index each, it returns their 4 values plus 128 as bytes: a PRMT selects by the low 3 bits of
// an index, so one looks among values 0..7 and one among 8..15, and a third, on the bits one place down, turns
// bit 3 of each index into a byte mask that picks between them.
static __device__ __forceinline__ uint32_t k80_iq4nl_lookup4(const uint32_t sel) {
    const uint32_t lo = __byte_perm(0x3F2D1801u, 0x766A5D4Fu, sel); // -127 -104 -83 -65 | -49 -35 -22 -10
    const uint32_t hi = __byte_perm(0xA6998D81u, 0xF1D9C5B5u, sel); //    1   13  25  38 |  53  69  89 113
    const uint32_t m  = __byte_perm(0x00000000u, 0xFFFFFFFFu, sel >> 1);
    return (lo & ~m) | (hi & m);
}

// Even-parity 8-bit sign mask from 7 bits (exact equivalent of ksigns_iq2xs[s7 & 127], 1 POPC, zero memory load).
static __device__ __forceinline__ uint32_t k80_ksigns(const uint32_t s7) {
    const uint32_t x = s7 & 0x7Fu;
    return x | ((uint32_t) (__popc(x) & 1) << 7);
}

// Batch-1 mat-vec for Kepler (Q4_0, Q5_0, Q5_1, Q8_0, Q2_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
// MXFP4, NVFP4, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M, BF16).
// Kepler has no dp4a and converts int to float at 1/6 of its FP32 FMA rate, so this path decodes each quant to FP32
// with PRMT magic-float + branchless sign-XOR instead.
bool ggml_cuda_should_use_mmvq_k80(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_vec_q_k80(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// The same kernels over MUL_MAT_ID's selected experts at small batches (1..MMVQ_MAX_BATCH_SIZE).
bool ggml_cuda_should_use_mmvq_k80_id(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_vec_q_k80_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);

// Q4_K, Q5_K, Q6_K, Q8_0, and IQ4_XS at batch 2-MMVQ_K80_MAX_NY, with the inputs staged in shared memory (#461).
static constexpr int MMVQ_K80_MAX_NY = 4;

// Batches up to ggml's MMVQ_MAX_BATCH_SIZE run as two of those launches.
static constexpr int MMVQ_K80_MAX_NY_SPLIT = 8;

bool ggml_cuda_should_use_mmvq_k80_ny(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_vec_q_k80_ny(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
