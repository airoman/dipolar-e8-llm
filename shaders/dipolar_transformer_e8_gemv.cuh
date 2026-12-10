#pragma once
/*
 * Fused Transformer Block CUDA Header: FWHT-8 + O(8) E8 4-bit Bit-Packer + Rational Cayley RoPE.
 */
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ float2 dipolar_rational_rope2d(float x, float y, float t) {
    float inv = 1.0f / (1.0f + t * t);
    float c = (1.0f - t * t) * inv;
    float s = (2.0f * t) * inv;
    return make_float2(fmaf(c, x, -s * y), fmaf(s, x, c * y));
}

__device__ __forceinline__ float dipolar_e8_dequant_dot8(uint32_t pk, float sc_raw, const float* x8) {
    float half_off = (sc_raw < 0.0f) ? 0.5f : 0.0f;
    float sc = fabsf(sc_raw);
    float sub = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float c = static_cast<float>(static_cast<int>((pk >> (i * 4)) & 0xFu) - 8) + half_off;
        sub = fmaf(c, x8[i], sub);
    }
    return sub * sc;
}
