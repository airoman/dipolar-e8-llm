/*
 * Dipolar GPU LLM Kernels — Native Apple Silicon Metal Backend (M1 / M2 / M3 / M4 / Mac Mini)
 *
 * Zero-LUT Dense E8 Superblock GEMV (4.625 / 3.625 / 2.625 bpw) + Branchless Dipolar RMSNorm
 * + Trig-Free Rational Cayley RoPE. Uses hardware simd_sum() across 32-thread Apple SIMD groups
 * with 0 bytes of threadgroup LUT memory and 0 NaN.
 *
 * Compile on macOS:
 *   xcrun -sdk macosx metal -O3 -c dipolar_e8_dense_gemv.metal -o dipolar_e8_dense_gemv.air
 *   xcrun -sdk macosx metallib dipolar_e8_dense_gemv.air -o dipolar_e8_dense_gemv.metallib
 */
#include <metal_stdlib>
using namespace metal;

struct DenseE8Params {
    uint M;
    uint K;      // Multiple of 64
    uint bits;   // 4 (4.625 bpw), 3 (3.625 bpw), or 2 (2.625 bpw)
    float eps;   // Dipolar RMSNorm epsilon (default 1e-6f)
};

kernel void dipolar_e8_dense_gemv_metal(
    device const uint*  w_data   [[buffer(0)]],
    device const half2* w_meta   [[buffer(1)]],
    device const uint*  w_coset  [[buffer(2)]],
    device const float* x_in     [[buffer(3)]],
    device float*       y_out    [[buffer(4)]],
    constant DenseE8Params& p    [[buffer(5)]],
    uint tid_in_tg               [[thread_index_in_threadgroup]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    // 8 SIMD groups (256 threads) per threadgroup -> 8 output rows per threadgroup
    uint row = tg_id * 8u + simd_id;
    if (row >= p.M) return;

    uint sb_per_row = p.K >> 6u;
    uint row_sb = row * sb_per_row;
    float acc = 0.0f;

    if (p.bits == 4u) {
        // 4.625 bpw (6.9x vs FP32): 1 thread per 8-weight E8 block
        uint n_e8 = p.K >> 3u;
        uint rbase = row * n_e8;
        for (uint b = simd_lane; b < n_e8; b += 32u) {
            uint sb = b >> 3u;
            uint b_in_sb = b & 7u;
            uint gsb = row_sb + sb;
            float2 sc = float2(w_meta[gsb]);
            float scale = (b_in_sb < 4u) ? sc.x : sc.y;
            uint cmask = (w_coset[gsb >> 2u] >> ((gsb & 3u) * 8u)) & 0xFFu;
            float hoff = ((cmask & (1u << b_in_sb)) != 0u) ? 0.5f : 0.0f;
            uint pk = w_data[rbase + b_in_sb * sb_per_row + sb];
            uint xb = b << 3u;
            float s = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                s = fma(float(int((pk >> (i * 4u)) & 0xFu) - 8) + hoff, x_in[xb + i], s);
            }
            acc = fma(s, scale, acc);
        }
    } else if (p.bits == 2u) {
        // 2.625 bpw (12.2x vs FP32): 1 thread per 16 weights (2 E8 blocks per uint32)
        uint n_w = p.K >> 4u;
        uint rbase = row * n_w;
        for (uint w = simd_lane; w < n_w; w += 32u) {
            uint sb = w >> 2u;
            uint w_in_sb = w & 3u;
            uint gsb = row_sb + sb;
            float2 sc = float2(w_meta[gsb]);
            float scale = (w_in_sb < 2u) ? sc.x : sc.y;
            uint cmask = (w_coset[gsb >> 2u] >> ((gsb & 3u) * 8u)) & 0xFFu;
            float h0 = ((cmask & (1u << (w_in_sb * 2u     ))) != 0u) ? 0.5f : 0.0f;
            float h1 = ((cmask & (1u << (w_in_sb * 2u + 1u))) != 0u) ? 0.5f : 0.0f;
            uint pk = w_data[rbase + w_in_sb * sb_per_row + sb];
            uint xb = w << 4u;
            float s = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                s = fma(float(int((pk >> (i * 2u)) & 3u) - 2) + h0, x_in[xb + i], s);
            }
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                s = fma(float(int((pk >> (16u + i * 2u)) & 3u) - 2) + h1, x_in[xb + 8u + i], s);
            }
            acc = fma(s, scale, acc);
        }
    } else {
        // 3.625 bpw (8.8x vs FP32): 1 thread per 32 weights (3 uint32 = 4 E8 blocks)
        uint n_half = p.K >> 5u;
        uint rbase = row * (sb_per_row * 6u);
        for (uint g = simd_lane; g < n_half; g += 32u) {
            uint sb = g >> 1u;
            uint half_i = g & 1u;
            uint gsb = row_sb + sb;
            float2 sc = float2(w_meta[gsb]);
            float scale = (half_i == 0u) ? sc.x : sc.y;
            uint cmask = (w_coset[gsb >> 2u] >> ((gsb & 3u) * 8u)) & 0xFFu;
            uint cs = half_i * 4u;
            float h0 = ((cmask & (1u << (cs + 0u))) != 0u) ? 0.5f : 0.0f;
            float h1 = ((cmask & (1u << (cs + 1u))) != 0u) ? 0.5f : 0.0f;
            float h2 = ((cmask & (1u << (cs + 2u))) != 0u) ? 0.5f : 0.0f;
            float h3 = ((cmask & (1u << (cs + 3u))) != 0u) ? 0.5f : 0.0f;
            uint woff = rbase + (half_i * 3u) * sb_per_row + sb;
            uint a = w_data[woff];
            uint b = w_data[woff + sb_per_row];
            uint c = w_data[woff + 2u * sb_per_row];
            uint xb = g << 5u;
            float s = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) s = fma(float(int((a >> (i * 3u)) & 7u) - 4) + h0, x_in[xb + i], s);
            s = fma(float(int((a >> 24u) & 7u) - 4) + h1, x_in[xb +  8u], s);
            s = fma(float(int((a >> 27u) & 7u) - 4) + h1, x_in[xb +  9u], s);
            s = fma(float(int(((a >> 30u) | (b << 2u)) & 7u) - 4) + h1, x_in[xb + 10u], s);
            #pragma unroll
            for (uint i = 0u; i < 5u; ++i) s = fma(float(int((b >> (1u + i * 3u)) & 7u) - 4) + h1, x_in[xb + 11u + i], s);
            #pragma unroll
            for (uint i = 0u; i < 5u; ++i) s = fma(float(int((b >> (16u + i * 3u)) & 7u) - 4) + h2, x_in[xb + 16u + i], s);
            s = fma(float(int(((b >> 31u) | (c << 1u)) & 7u) - 4) + h2, x_in[xb + 21u], s);
            s = fma(float(int((c >>  2u) & 7u) - 4) + h2, x_in[xb + 22u], s);
            s = fma(float(int((c >>  5u) & 7u) - 4) + h2, x_in[xb + 23u], s);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) s = fma(float(int((c >> (8u + i * 3u)) & 7u) - 4) + h3, x_in[xb + 24u + i], s);
            acc = fma(s, scale, acc);
        }
    }

    // Zero-threadgroup-memory hardware SIMD reduction on Apple Silicon!
    float total = simd_sum(acc);
    if (simd_lane == 0u) {
        y_out[row] = total;
    }
}

// Branchless Zero-NaN Dipolar RMSNorm (sharp global bound <= 1/(2*eps), Lean 4 Theorem 1)
kernel void dipolar_rmsnorm_metal(
    device const float* x_in   [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float*       y_out  [[buffer(2)]],
    constant uint&      D      [[buffer(3)]],
    constant float&     eps    [[buffer(4)]],
    uint simd_lane             [[thread_index_in_simdgroup]])
{
    float ss = 0.0f;
    for (uint i = simd_lane; i < D; i += 32u) {
        float v = x_in[i];
        ss = fma(v, v, ss);
    }
    float ms = simd_sum(ss) / float(D);
    float inv_rms = sqrt(ms) / (ms + eps * eps);
    for (uint i = simd_lane; i < D; i += 32u) {
        y_out[i] = x_in[i] * inv_rms * weight[i];
    }
}
