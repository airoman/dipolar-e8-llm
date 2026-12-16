/*
 * Dipolar E8 LLM v1.1.0 — Native Apple Silicon Metal Backend (M1 / M2 / M3 / M4 / Mac Mini)
 *
 * Zero-LUT Dense E8 Superblock GEMV (4.625 / 3.625 / 2.625 bpw) + Branchless Dipolar RMSNorm.
 * v1.1.0 Apple Silicon optimizations:
 *   - 100% unit-stride coalesced SoA loads (`sb = simd_lane`, 32 lanes = 128-byte cache line!)
 *   - 1x `w_meta` + 1x `w_coset` load per 64-weight superblock (8x fewer metadata reads!)
 *   - Vectorized `float4` activation loads + folded `bias_h = hoff - bias` dot-product trick
 *   - Zero threadgroup memory (`simd_sum()` hardware reduction) & 0 NaN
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

static inline float dot_u4_block8(uint pk, float4 x0, float4 x1, float hoff) {
    float4 q0 = float4(
        float((pk       ) & 0xFu),
        float((pk >>  4u) & 0xFu),
        float((pk >>  8u) & 0xFu),
        float((pk >> 12u) & 0xFu));
    float4 q1 = float4(
        float((pk >> 16u) & 0xFu),
        float((pk >> 20u) & 0xFu),
        float((pk >> 24u) & 0xFu),
        float((pk >> 28u) & 0xFu));
    float sum_x = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
    return fma(hoff - 8.0f, sum_x, dot(q0, x0) + dot(q1, x1));
}

static inline float dot_u2_block16(uint pk, device const float4* xv, float h0, float h1) {
    float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
    float4 q0 = float4(float((pk       ) & 3u), float((pk >>  2u) & 3u), float((pk >>  4u) & 3u), float((pk >>  6u) & 3u));
    float4 q1 = float4(float((pk >>  8u) & 3u), float((pk >> 10u) & 3u), float((pk >> 12u) & 3u), float((pk >> 14u) & 3u));
    float4 q2 = float4(float((pk >> 16u) & 3u), float((pk >> 18u) & 3u), float((pk >> 20u) & 3u), float((pk >> 22u) & 3u));
    float4 q3 = float4(float((pk >> 24u) & 3u), float((pk >> 26u) & 3u), float((pk >> 28u) & 3u), float((pk >> 30u) & 3u));
    float sx0 = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
    float sx1 = (x2.x + x2.y) + (x2.z + x2.w) + (x3.x + x3.y) + (x3.z + x3.w);
    float s0 = fma(h0 - 2.0f, sx0, dot(q0, x0) + dot(q1, x1));
    float s1 = fma(h1 - 2.0f, sx1, dot(q2, x2) + dot(q3, x3));
    return s0 + s1;
}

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
    device const float4* x4 = (device const float4*)x_in;
    float acc = 0.0f;

    if (p.bits == 4u) {
        // 4.625 bpw: 1 thread per 64-weight superblock -> 100% unit-stride coalesced loads across 32 lanes!
        uint rbase = row * (sb_per_row * 8u);
        for (uint sb = simd_lane; sb < sb_per_row; sb += 32u) {
            uint gsb = row_sb + sb;
            float2 sc = float2(w_meta[gsb]);
            uint cmask = (w_coset[gsb >> 2u] >> ((gsb & 3u) * 8u)) & 0xFFu;
            uint x4b = sb << 4u; // 64 floats = 16 float4s
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (uint blk = 0u; blk < 4u; ++blk) {
                uint pk = w_data[rbase + blk * sb_per_row + sb];
                float hoff = ((cmask & (1u << blk)) != 0u) ? 0.5f : 0.0f;
                s0 += dot_u4_block8(pk, x4[x4b + blk * 2u], x4[x4b + blk * 2u + 1u], hoff);
            }
            #pragma unroll
            for (uint blk = 4u; blk < 8u; ++blk) {
                uint pk = w_data[rbase + blk * sb_per_row + sb];
                float hoff = ((cmask & (1u << blk)) != 0u) ? 0.5f : 0.0f;
                s1 += dot_u4_block8(pk, x4[x4b + blk * 2u], x4[x4b + blk * 2u + 1u], hoff);
            }
            acc = fma(s0, sc.x, fma(s1, sc.y, acc));
        }
    } else if (p.bits == 2u) {
        // 2.625 bpw: 1 thread per 64-weight superblock (4 uint32s, 100% unit-stride coalesced!)
        uint rbase = row * (sb_per_row * 4u);
        for (uint sb = simd_lane; sb < sb_per_row; sb += 32u) {
            uint gsb = row_sb + sb;
            float2 sc = float2(w_meta[gsb]);
            uint cmask = (w_coset[gsb >> 2u] >> ((gsb & 3u) * 8u)) & 0xFFu;
            uint x4b = sb << 4u;
            float h0 = ((cmask & 0x01u) != 0u) ? 0.5f : 0.0f;
            float h1 = ((cmask & 0x02u) != 0u) ? 0.5f : 0.0f;
            float h2 = ((cmask & 0x04u) != 0u) ? 0.5f : 0.0f;
            float h3 = ((cmask & 0x08u) != 0u) ? 0.5f : 0.0f;
            float h4 = ((cmask & 0x10u) != 0u) ? 0.5f : 0.0f;
            float h5 = ((cmask & 0x20u) != 0u) ? 0.5f : 0.0f;
            float h6 = ((cmask & 0x40u) != 0u) ? 0.5f : 0.0f;
            float h7 = ((cmask & 0x80u) != 0u) ? 0.5f : 0.0f;
            uint pk0 = w_data[rbase + 0u * sb_per_row + sb];
            uint pk1 = w_data[rbase + 1u * sb_per_row + sb];
            uint pk2 = w_data[rbase + 2u * sb_per_row + sb];
            uint pk3 = w_data[rbase + 3u * sb_per_row + sb];
            float s0 = dot_u2_block16(pk0, x4 + x4b +  0u, h0, h1)
                     + dot_u2_block16(pk1, x4 + x4b +  4u, h2, h3);
            float s1 = dot_u2_block16(pk2, x4 + x4b +  8u, h4, h5)
                     + dot_u2_block16(pk3, x4 + x4b + 12u, h6, h7);
            acc = fma(s0, sc.x, fma(s1, sc.y, acc));
        }
    } else {
        // 3.625 bpw: 1 thread per 64-weight superblock (6 uint32s, 100% unit-stride coalesced!)
        uint rbase = row * (sb_per_row * 6u);
        for (uint sb = simd_lane; sb < sb_per_row; sb += 32u) {
            uint gsb = row_sb + sb;
            float2 sc = float2(w_meta[gsb]);
            uint cmask = (w_coset[gsb >> 2u] >> ((gsb & 3u) * 8u)) & 0xFFu;
            #pragma unroll
            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                float scale = (half_i == 0u) ? sc.x : sc.y;
                uint cs = half_i * 4u;
                float h0 = ((cmask & (1u << (cs + 0u))) != 0u) ? 0.5f : 0.0f;
                float h1 = ((cmask & (1u << (cs + 1u))) != 0u) ? 0.5f : 0.0f;
                float h2 = ((cmask & (1u << (cs + 2u))) != 0u) ? 0.5f : 0.0f;
                float h3 = ((cmask & (1u << (cs + 3u))) != 0u) ? 0.5f : 0.0f;
                uint woff = rbase + (half_i * 3u) * sb_per_row + sb;
                uint a = w_data[woff];
                uint b = w_data[woff + sb_per_row];
                uint c = w_data[woff + 2u * sb_per_row];
                uint xb = (sb << 6u) + (half_i << 5u);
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

// ============================================================================
// v1.2.0 GPU-Resident 1-CommandBuffer/Token Metal Transformer Ops (0 B LUT, 0 NaN)
// Eliminates all 96 per-layer CPU<->GPU syncs and the single-core CPU LM-head!
// ============================================================================
struct MetalOpsPush {
    uint  op;
    uint  p0;
    uint  p1;
    uint  p2;
    uint  p3;
    float f0;
    uint  sign_lo;
    uint  sign_hi;
};

static inline bool mtl_sign_bit(uint i, uint slo, uint shi) {
    uint idx = i & 63u;
    return (idx < 32u) ? (((slo >> idx) & 1u) != 0u) : (((shi >> (idx - 32u)) & 1u) != 0u);
}

static inline void mtl_fwht64_shared_4blocks(threadgroup float* s_sb, uint lid, bool is_act, uint slo, uint shi) {
    uint base = lid & ~63u;
    uint lane = lid & 63u;
    if (is_act && (slo != 0u || shi != 0u)) {
        if (mtl_sign_bit(lane, slo, shi)) s_sb[lid] = -s_sb[lid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 1u; h < 64u; h <<= 1u) {
        float val = s_sb[lid];
        float pval = s_sb[base + (lane ^ h)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_sb[lid] = ((lane & h) == 0u) ? (val + pval) : (pval - val);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (is_act) s_sb[lid] *= 0.125f;
}

kernel void dipolar_e8_transformer_ops_metal(
    device float* a [[buffer(0)]],
    device float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    device float* d [[buffer(3)]],
    device float* e [[buffer(4)]],
    device float* f [[buffer(5)]],
    device atomic_uint* u [[buffer(6)]],
    constant MetalOpsPush& pc [[buffer(7)]],
    uint lid  [[thread_index_in_threadgroup]],
    uint wgid [[threadgroup_position_in_grid]])
{
    threadgroup float s_red[256];
    threadgroup uint  s_idx[256];
    threadgroup float s_sb[256];

    if (pc.op == 0u) {
        uint D = pc.p0;
        float ss = 0.0f;
        for (uint i = lid; i < D; i += 256u) { float v = a[i]; ss = fma(v, v, ss); }
        s_red[lid] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (lid < s) s_red[lid] += s_red[lid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float ms = s_red[0] / float(D);
        float inv_rms = sqrt(ms) / (ms + pc.f0 * pc.f0);
        for (uint base = 0u; base < D; base += 256u) {
            uint idx = base + lid;
            bool act = (idx < D);
            float val = act ? (a[idx] * inv_rms * b[idx]) : 0.0f;
            if (pc.p1 == 64u) {
                s_sb[lid] = val;
                mtl_fwht64_shared_4blocks(s_sb, lid, act, pc.sign_lo, pc.sign_hi);
                if (act) c[idx] = s_sb[lid];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else if (act) {
                c[idx] = val;
            }
        }
    } else if (pc.op == 1u) {
        uint D = pc.p0;
        float ss = 0.0f;
        for (uint i = lid; i < D; i += 256u) { float v = a[i] + c[i]; a[i] = v; ss = fma(v, v, ss); }
        threadgroup_barrier(mem_flags::mem_device);
        s_red[lid] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (lid < s) s_red[lid] += s_red[lid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float ms = s_red[0] / float(D);
        float inv_rms = sqrt(ms) / (ms + pc.f0 * pc.f0);
        for (uint base = 0u; base < D; base += 256u) {
            uint idx = base + lid;
            bool act = (idx < D);
            float val = act ? (a[idx] * inv_rms * b[idx]) : 0.0f;
            if (pc.p1 == 64u) {
                s_sb[lid] = val;
                mtl_fwht64_shared_4blocks(s_sb, lid, act, pc.sign_lo, pc.sign_hi);
                if (act) d[idx] = s_sb[lid];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else if (act) {
                d[idx] = val;
            }
        }
    } else if (pc.op == 2u) {
        uint n_heads = pc.p0, n_kv = pc.p1, hd = pc.p2, pos = pc.p3;
        uint D = n_heads * hd, kv_dim = n_kv * hd, half_hd = hd >> 1u;
        bool has_bias = ((pc.sign_lo & 1u) != 0u);
        bool is_neox  = ((pc.sign_lo & 2u) != 0u);
        if (has_bias) {
            for (uint i = lid; i < D; i += 256u) a[i] += f[i];
            for (uint i = lid; i < kv_dim; i += 256u) { b[i] += f[D + i]; c[i] += f[D + kv_dim + i]; }
        }
        threadgroup_barrier(mem_flags::mem_device);
        for (uint p = lid; p < n_heads * half_hd; p += 256u) {
            uint h = p / half_hd, i = p - h * half_hd;
            float ang = float(pos) / pow(pc.f0, float(2u * i) / float(hd));
            float co = cos(ang), si = sin(ang);
            uint b0 = h * hd;
            uint idx0 = is_neox ? (b0 + i) : (b0 + 2u * i);
            uint idx1 = is_neox ? (b0 + i + half_hd) : (b0 + 2u * i + 1u);
            float x0 = a[idx0], x1 = a[idx1];
            a[idx0] = x0 * co - x1 * si; a[idx1] = x0 * si + x1 * co;
        }
        for (uint p = lid; p < n_kv * half_hd; p += 256u) {
            uint h = p / half_hd, i = p - h * half_hd;
            float ang = float(pos) / pow(pc.f0, float(2u * i) / float(hd));
            float co = cos(ang), si = sin(ang);
            uint b0 = h * hd;
            uint idx0 = is_neox ? (b0 + i) : (b0 + 2u * i);
            uint idx1 = is_neox ? (b0 + i + half_hd) : (b0 + 2u * i + 1u);
            float x0 = b[idx0], x1 = b[idx1];
            b[idx0] = x0 * co - x1 * si; b[idx1] = x0 * si + x1 * co;
        }
        threadgroup_barrier(mem_flags::mem_device);
        // FP16-packed KV-cache (2x memory reduction -> 8K-16K context on 8 GB Apple Silicon!)
        uint kv_half = kv_dim >> 1u;
        uint kv_off = pc.sign_hi + pos * kv_half;
        device half2* kd_h2 = (device half2*)d;
        device half2* vd_h2 = (device half2*)e;
        for (uint j = lid; j < kv_half; j += 256u) {
            kd_h2[kv_off + j] = half2(clamp(float2(b[2u * j], b[2u * j + 1u]), float2(-65504.0f), float2(65504.0f)));
            vd_h2[kv_off + j] = half2(clamp(float2(c[2u * j], c[2u * j + 1u]), float2(-65504.0f), float2(65504.0f)));
        }
    } else if (pc.op == 3u) {
        uint h = wgid, n_heads = pc.p0, n_kv = pc.p1, hd = pc.p2, pos = pc.p3;
        if (h >= n_heads) return;
        uint kvh = h / (n_heads / n_kv), kv_half = (n_kv * hd) >> 1u, hd_half = hd >> 1u, q_base = h * hd, kv_layer = pc.sign_hi;
        device const half2* kb_h2 = (device const half2*)b;
        device const half2* vc_h2 = (device const half2*)c;
        float inv_sqrt_hd = rsqrt(float(hd));
        float running_max = -1e30f, running_sum = 0.0f, out_val = 0.0f;
        for (uint t0 = 0u; t0 <= pos; t0 += 256u) {
            uint t = t0 + lid;
            float score = -1e30f;
            if (t <= pos) {
                uint k_off = kv_layer + t * kv_half + kvh * hd_half;
                float dot_qk = 0.0f;
                for (uint j = 0u; j < hd_half; ++j) {
                    float2 k2 = float2(kb_h2[k_off + j]);
                    dot_qk = fma(a[q_base + 2u * j], k2.x, dot_qk);
                    dot_qk = fma(a[q_base + 2u * j + 1u], k2.y, dot_qk);
                }
                score = dot_qk * inv_sqrt_hd;
            }
            s_sb[lid] = score; s_red[lid] = score;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 128u; s > 0u; s >>= 1u) {
                if (lid < s) s_red[lid] = max(s_red[lid], s_red[lid + s]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float tile_max = s_red[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float new_max = max(running_max, tile_max);
            float rescale_old = exp(running_max - new_max);
            float p_val = (t <= pos) ? exp(score - new_max) : 0.0f;
            s_sb[lid] = p_val; s_red[lid] = p_val;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 128u; s > 0u; s >>= 1u) {
                if (lid < s) s_red[lid] += s_red[lid + s];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float tile_sum = s_red[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            running_sum = running_sum * rescale_old + tile_sum;
            if (lid < hd) {
                out_val *= rescale_old;
                uint t_end = min(pos + 1u, t0 + 256u);
                uint pair_j = lid >> 1u;
                bool is_hi = ((lid & 1u) != 0u);
                for (uint tt = t0; tt < t_end; ++tt) {
                    float2 v2 = float2(vc_h2[kv_layer + tt * kv_half + kvh * hd_half + pair_j]);
                    out_val = fma(s_sb[tt - t0], is_hi ? v2.y : v2.x, out_val);
                }
            }
            running_max = new_max;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lid < hd) d[q_base + lid] = out_val / max(running_sum, 1e-12f);
    } else if (pc.op == 4u) {
        uint H = pc.p0, idx = wgid * 256u + lid;
        bool act = (idx < H);
        float val = 0.0f;
        if (act) {
            float g = a[idx];
            float ex = exp(-fabs(g));
            float sig = (g >= 0.0f) ? (1.0f / (1.0f + ex)) : (ex / (1.0f + ex));
            val = (g * sig) * b[idx];
        }
        if (pc.p1 == 64u) {
            s_sb[lid] = val;
            mtl_fwht64_shared_4blocks(s_sb, lid, act, pc.sign_lo, pc.sign_hi);
            if (act) a[idx] = s_sb[lid];
        } else if (act) {
            a[idx] = val;
        }
    } else if (pc.op == 5u) {
        uint D = pc.p0, idx = wgid * 256u + lid;
        if (idx < D) {
            float v = a[idx] + b[idx];
            a[idx] = v;
            if (!isfinite(v)) atomic_fetch_add_explicit(&u[1], 1u, memory_order_relaxed);
        }
    } else if (pc.op == 6u) {
        uint V = pc.p0;
        float best_v = -1e30f; uint best_i = 0u;
        for (uint i = lid; i < V; i += 256u) { float v = a[i]; if (v > best_v) { best_v = v; best_i = i; } }
        if (pc.p1 == 1u) {
            atomic_store_explicit(&u[2u + lid], best_i, memory_order_relaxed);
            atomic_store_explicit(&u[258u + lid], as_type<uint>(best_v), memory_order_relaxed);
        }
        s_red[lid] = best_v; s_idx[lid] = best_i;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (lid < s && s_red[lid + s] > s_red[lid]) { s_red[lid] = s_red[lid + s]; s_idx[lid] = s_idx[lid + s]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lid == 0u) atomic_store_explicit(&u[0], s_idx[0], memory_order_relaxed);
    } else if (pc.op == 7u) {
        uint N = pc.p0, idx = wgid * 256u + lid;
        bool act = (idx < N);
        s_sb[lid] = act ? a[idx] : 0.0f;
        mtl_fwht64_shared_4blocks(s_sb, lid, act, pc.sign_lo, pc.sign_hi);
        if (act) a[idx] = s_sb[lid];
    } else if (pc.op == 8u) {
        // v1.4.0: Zero-copy GPU FP16 embedding lookup (Unified Memory M1-M5, eliminates CPU->GPU memcpy!)
        uint D = pc.p0, tok_id = pc.p1, idx = wgid * 256u + lid;
        if (idx < D) {
            device const half* emb = (device const half*)a;
            b[idx] = float(emb[(size_t)tok_id * D + idx]);
        }
    }
}
