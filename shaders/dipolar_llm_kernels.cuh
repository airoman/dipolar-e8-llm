// ============================================================================
// dipolar_llm_kernels.cuh
// Single-Header CUDA / C++20 GPU Kernels for Massive-Scale LLM Inference & Training:
//   1. e8_quantize_o8()       : O(8) Conway-Sloane Table-Free E8 Quantizer (0 B LUT)
//   2. dipolar_rmsnorm_block(): Branchless Zero-NaN RMSNorm (dead-neuron safe)
//   3. dipolar_adamw_step()   : Branchless Zero-NaN AdamW Step (|step| <= lr*|m|/(2*eps))
//
// License: Apache-2.0 | Part of the Dipolar Geometry Series
// ============================================================================
#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define DIP_HD __host__ __device__ __forceinline__
#else
#define DIP_HD inline
#endif

namespace dipolar_llm {

struct Vec8 {
    float v[8];
};

DIP_HD float dipolar_inv(float x, float eps2) {
    return x / (x * x + eps2);
}

// Nearest D8 integer lattice point in O(8) register ops (0 B LUT)
DIP_HD Vec8 nearest_d8(const Vec8& x) {
    Vec8 r{}, d{};
    int parity = 0;
    int worst_idx = 0;
    float worst_abs = -1.0f;
    for (int i = 0; i < 8; ++i) {
        r.v[i] = std::nearbyint(x.v[i]);
        d.v[i] = x.v[i] - r.v[i];
        parity ^= (static_cast<int>(r.v[i]) & 1);
        float ad = std::fabs(d.v[i]);
        if (ad > worst_abs) { worst_abs = ad; worst_idx = i; }
    }
    if (parity != 0) {
        r.v[worst_idx] += (d.v[worst_idx] >= 0.0f) ? 1.0f : -1.0f;
    }
    return r;
}

// Exact O(8) Conway-Sloane E8 = D8 U (D8 + 1/2) nearest lattice point
DIP_HD Vec8 e8_quantize_o8(const Vec8& x) {
    Vec8 a = nearest_d8(x);
    Vec8 shifted{};
    for (int i = 0; i < 8; ++i) shifted.v[i] = x.v[i] - 0.5f;
    Vec8 b = nearest_d8(shifted);
    float da = 0.0f, db = 0.0f;
    for (int i = 0; i < 8; ++i) {
        b.v[i] += 0.5f;
        float ea = x.v[i] - a.v[i];
        float eb = x.v[i] - b.v[i];
        da += ea * ea;
        db += eb * eb;
    }
    return (db < da) ? b : a;
}

// Branchless Zero-NaN Dipolar RMSNorm on an 8D activation tile
// Guarantee: inv_rms = sqrt(ms) / (ms + eps2) <= 1/(2*eps), exactly 0 at ms == 0.
DIP_HD Vec8 dipolar_rmsnorm_block(const Vec8& x, const Vec8& gamma, float eps2 = 1e-10f) {
    float ms = 0.0f;
    for (int i = 0; i < 8; ++i) ms += x.v[i] * x.v[i];
    ms *= 0.125f;
    float inv_rms = std::sqrt(ms) / (ms + eps2);
    Vec8 out{};
    for (int i = 0; i < 8; ++i) out.v[i] = x.v[i] * inv_rms * gamma.v[i];
    return out;
}

// Branchless Zero-NaN Dipolar AdamW scalar parameter update
DIP_HD void dipolar_adamw_step(float& w, float& m, float& v, float g,
                               float lr, float wd, float b1, float b2, float eps2 = 1e-10f) {
    m = b1 * m + (1.0f - b1) * g;
    v = b2 * v + (1.0f - b2) * (g * g);
    float inv_std = std::sqrt(v) / (v + eps2);
    w = w * (1.0f - lr * wd) - lr * m * inv_std;
}

} // namespace dipolar_llm
