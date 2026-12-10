// WebGPU WGSL: Fused E8 4-bit Dequant-in-Register Dot8 + Rational Cayley RoPE (0 trig, 0 LUT)
fn dipolar_rational_rope2d(x: f32, y: f32, t: f32) -> vec2<f32> {
    let inv = 1.0 / (1.0 + t * t);
    let c = (1.0 - t * t) * inv;
    let s = (2.0 * t) * inv;
    return vec2<f32>(fma(c, x, -s * y), fma(s, x, c * y));
}

fn dipolar_e8_unpack_lane(pk: u32, lane: u32, half_off: f32) -> f32 {
    return f32(i32((pk >> (lane * 4u)) & 0xFu) - 8) + half_off;
}
