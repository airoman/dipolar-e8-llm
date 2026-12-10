// ============================================================================
// dipolar_llm_kernels.wgsl
// WebGPU Compute Kernels for E8 Table-Free LLM Quantization, Branchless
// Dipolar RMSNorm, and Dipolar AdamW Optimizer Steps.
// License: Apache-2.0 | Part of the Dipolar Geometry Series
// ============================================================================

struct Push {
    count: u32,
    mode: u32,
    iters: u32,
    eps2: f32,
};

@group(0) @binding(0) var<storage, read> data_in: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> data_out: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> pc: Push;

struct Vec8 {
    a: vec4<f32>,
    b: vec4<f32>,
};

fn nearest_d8(x0: vec4<f32>, x1: vec4<f32>) -> Vec8 {
    let r0 = round(x0);
    let r1 = round(x1);
    let d0 = x0 - r0;
    let d1 = x1 - r1;
    let a0 = abs(d0);
    let a1 = abs(d1);

    let s = i32(r0.x) + i32(r0.y) + i32(r0.z) + i32(r0.w)
          + i32(r1.x) + i32(r1.y) + i32(r1.z) + i32(r1.w);
    let odd = f32(s & 1);

    let m01 = max(a0.x, a0.y);
    let m23 = max(a0.z, a0.w);
    let m45 = max(a1.x, a1.y);
    let m67 = max(a1.z, a1.w);
    let mmax = max(max(m01, m23), max(m45, m67));

    let mask0 = vec4<f32>(
        select(0.0, 1.0, a0.x == mmax),
        select(0.0, 1.0, a0.y == mmax && a0.x < mmax),
        select(0.0, 1.0, a0.z == mmax && m01 < mmax),
        select(0.0, 1.0, a0.w == mmax && m01 < mmax && a0.z < mmax)
    );
    let hit0 = mask0.x + mask0.y + mask0.z + mask0.w;
    let mask1 = vec4<f32>(
        select(0.0, 1.0, hit0 == 0.0 && a1.x == mmax),
        select(0.0, 1.0, hit0 == 0.0 && a1.y == mmax && a1.x < mmax),
        select(0.0, 1.0, hit0 == 0.0 && a1.z == mmax && m45 < mmax),
        select(0.0, 1.0, hit0 == 0.0 && a1.w == mmax && m45 < mmax && a1.z < mmax)
    );
    let sgn0 = select(vec4<f32>(-1.0), vec4<f32>(1.0), d0 >= vec4<f32>(0.0));
    let sgn1 = select(vec4<f32>(-1.0), vec4<f32>(1.0), d1 >= vec4<f32>(0.0));

    return Vec8(r0 + (odd * mask0) * sgn0, r1 + (odd * mask1) * sgn1);
}

fn quantize_e8_o8(x0: vec4<f32>, x1: vec4<f32>) -> Vec8 {
    let qa = nearest_d8(x0, x1);
    let qb_raw = nearest_d8(x0 - vec4<f32>(0.5), x1 - vec4<f32>(0.5));
    let qb0 = qb_raw.a + vec4<f32>(0.5);
    let qb1 = qb_raw.b + vec4<f32>(0.5);
    let da = dot(x0 - qa.a, x0 - qa.a) + dot(x1 - qa.b, x1 - qa.b);
    let db = dot(x0 - qb0, x0 - qb0) + dot(x1 - qb1, x1 - qb1);
    let pick_b = select(0.0, 1.0, db < da);
    return Vec8(mix(qa.a, qb0, pick_b), mix(qa.b, qb1, pick_b));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid_vec: vec3<u32>) {
    let gid = gid_vec.x;
    if (gid >= pc.count) { return; }
    let x0 = data_in[2u * gid + 0u];
    let x1 = data_in[2u * gid + 1u];

    if (pc.mode == 1u) {
        let q = quantize_e8_o8(x0, x1);
        data_out[2u * gid + 0u] = q.a;
        data_out[2u * gid + 1u] = q.b;
    } else if (pc.mode == 3u) {
        let ms = 0.125 * (dot(x0, x0) + dot(x1, x1));
        let inv_rms = sqrt(ms) / (ms + pc.eps2);
        data_out[2u * gid + 0u] = x0 * inv_rms;
        data_out[2u * gid + 1u] = x1 * inv_rms;
    } else {
        let v = 0.001 * (x1 * x1);
        let step_scale = sqrt(v) / (v + vec4<f32>(pc.eps2));
        data_out[2u * gid + 0u] = x0 - 1e-3 * (0.1 * x1 * step_scale);
        data_out[2u * gid + 1u] = x1;
    }
}
