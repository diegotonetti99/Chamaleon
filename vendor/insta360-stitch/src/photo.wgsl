// The photo stitch on the GPU (see photo_gpu.rs). One invocation makes 4 output pixels of one row: 12 bytes, thus
// 3 full words. The steps are the steps of `stitch_row` in stitch.rs, in f32.

struct P {
    width: u32,
    height: u32,
    first_row: u32,
    rows: u32,
}

@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src0: array<u32>;
@group(0) @binding(2) var<storage, read> src1: array<u32>;
@group(0) @binding(3) var<storage, read> t: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<u32>;

// The level rotation in the head of the table `t` (the other fields are in lens.wgsl).
const LEVEL: u32 = 0u;

fn col_at() -> u32 { return HEAD; }
fn row_at() -> u32 { return HEAD + 2u * p.width; }
fn alpha_at() -> u32 { return row_at() + 2u * p.height; }
fn mask_at() -> u32 { return alpha_at() + GW * GH; }
fn flow_at() -> u32 { return mask_at() + 2u * MASK * MASK; }
fn gain_at() -> u32 { return flow_at() + 4u * GW * GH; }

// Bilinear sample of a map of sx x sy values at t[at..], as blend::bilinear.
fn bilinear(at: u32, sx: u32, sy: u32, x_in: f32, y_in: f32, wrap: bool) -> f32 {
    var x = x_in;
    if (wrap) {
        x = x - floor(x / f32(sx)) * f32(sx);
        if (x >= f32(sx)) { x = 0.0; }
    } else {
        x = clamp(x, 0.0, f32(sx - 1u));
    }
    let y = clamp(y_in, 0.0, f32(sy - 1u));
    let x0 = u32(floor(x));
    let y0 = u32(floor(y));
    let fx = x - f32(x0);
    let fy = y - f32(y0);
    var x1 = min(x0 + 1u, sx - 1u);
    if (wrap) { x1 = (x0 + 1u) % sx; }
    let y1 = min(y0 + 1u, sy - 1u);
    let a = t[at + y0 * sx + x0];
    let b = t[at + y0 * sx + x1];
    let c = t[at + y1 * sx + x0];
    let d = t[at + y1 * sx + x1];
    return (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy;
}

// Blend::weight.
fn blend_weight_at(d: vec3f, u0: f32, v0: f32, u1: f32, v1: f32) -> f32 {
    let g = grid_position(d);
    let alpha = bilinear(alpha_at(), GW, GH, g.y, g.x, true);
    let s = f32(MASK) / t[BLEND_SIZE];
    let m0 = bilinear(mask_at(), MASK, MASK, (u0 + 0.5) * s - 0.5, (v0 + 0.5) * s - 0.5, false);
    let m1 = bilinear(mask_at() + MASK * MASK, MASK, MASK, (u1 + 0.5) * s - 0.5, (v1 + 0.5) * s - 0.5, false);
    let left = alpha * m0;
    let right = (1.0 - alpha) * m1;
    if (left > 0.0 || right > 0.0) {
        return left / (left + right);
    }
    return alpha;
}

fn byte_of(l: u32, i: u32) -> f32 {
    return f32((word(l, i >> 2u) >> ((i & 3u) * 8u)) & 255u);
}

// Word w of lens l.
fn word(l: u32, w: u32) -> u32 {
    if (l == 0u) { return src0[w]; }
    return src1[w];
}

// Byte k (0 to 11) of the 3 words a, b and c.
fn byte_in(a: u32, b: u32, c: u32, k: u32) -> f32 {
    let w = select(select(a, b, k >= 4u), c, k >= 8u);
    return f32((w >> ((k & 3u) * 8u)) & 255u);
}

// Bilinear sample of lens l at (u, v); a neighbour outside the lens crop is black. The two neighbours of a row are 6
// bytes in 3 words: 3 loads in place of 6. On a Mali GPU, the loads are the slowest step of the stitch. The sum has
// the order of `stitch.rs`: (x0, y0), (x1, y0), (x0, y1), (x1, y1).
fn sample(l: u32, u: f32, v: f32) -> vec3f {
    let h = i32(p.height);
    // As `sample` in stitch.rs: far outside the crop, all neighbours are black (the i32 sums below would wrap).
    if (!(u > -1.0 && v > -1.0 && u < f32(h) && v < f32(h))) { return vec3f(0.0); }
    let x0f = floor(u);
    let y0f = floor(v);
    let fx = u - x0f;
    let fy = v - y0f;
    let x0 = i32(x0f);
    let y0 = i32(y0f);
    var acc = vec3f(0.0);
    for (var dy = 0; dy < 2; dy++) {
        let y = y0 + dy;
        if (y < 0 || y >= h) { continue; }
        var wy = 1.0 - fy;
        if (dy == 1) { wy = fy; }
        if (x0 >= 0 && x0 + 1 < h) {
            let i = (u32(y) * p.height + u32(x0)) * 3u;
            let at = i >> 2u;
            let a = word(l, at);
            let b = word(l, at + 1u);
            let c = word(l, at + 2u);
            let o = i & 3u;
            acc = acc + vec3f(byte_in(a, b, c, o), byte_in(a, b, c, o + 1u), byte_in(a, b, c, o + 2u)) * ((1.0 - fx) * wy);
            acc = acc + vec3f(byte_in(a, b, c, o + 3u), byte_in(a, b, c, o + 4u), byte_in(a, b, c, o + 5u)) * (fx * wy);
            continue;
        }
        // At the left or the right edge of the lens crop: one neighbour.
        for (var dx = 0; dx < 2; dx++) {
            let x = x0 + dx;
            if (x < 0 || x >= h) { continue; }
            var w = fx;
            if (dx == 0) { w = 1.0 - fx; }
            let i = (u32(y) * p.height + u32(x)) * 3u;
            acc = acc + vec3f(byte_of(l, i), byte_of(l, i + 1u), byte_of(l, i + 2u)) * (w * wy);
        }
    }
    return acc;
}

// FusionMaps::gains_at for lens l.
fn gains(l: u32, d: vec3f) -> vec3f {
    let q = vec3f(-d.z, -d.x, d.y);
    let theta = acos(clamp(q.z, -1.0, 1.0));
    var phi = atan2(q.y, q.x);
    if (phi < 0.0) { phi = phi + TAU; }
    let r = clamp(theta * f32(GH - 1u) / PI, 0.0, f32(GH - 1u));
    let c = phi * f32(GW) / TAU;
    let r0 = u32(floor(r));
    let c0 = u32(floor(c));
    let fr = r - f32(r0);
    let fc = c - f32(c0);
    let r1 = min(r0 + 1u, GH - 1u);
    let base = gain_at() + l * GW * GH * 3u;
    var g: vec3f;
    for (var k = 0u; k < 3u; k++) {
        let a = t[base + (r0 * GW + c0 % GW) * 3u + k];
        let b = t[base + (r0 * GW + (c0 + 1u) % GW) * 3u + k];
        let c2 = t[base + (r1 * GW + c0 % GW) * 3u + k];
        let d2 = t[base + (r1 * GW + (c0 + 1u) % GW) * 3u + k];
        let top = a * (1.0 - fc) + b * fc;
        let bottom = c2 * (1.0 - fc) + d2 * fc;
        g[k] = top * (1.0 - fr) + bottom * fr;
    }
    return g;
}

fn pixel(x: u32, y: u32) -> vec3f {
    let rs = vec2f(t[row_at() + 2u * y], t[row_at() + 2u * y + 1u]);
    let cs = vec2f(t[col_at() + 2u * x], t[col_at() + 2u * x + 1u]);
    let pos = vec3f(-rs.x * cs.x, rs.y, rs.x * cs.y);
    let d = mat(LEVEL, pos);
    let l0 = lens_ray(0u, pos);
    let l1 = lens_ray(1u, pos);
    var uv0 = l0.xy;
    var uv1 = l1.xy;
    let valid0 = l0.z <= t[HALF_FOV];
    let valid1 = l1.z <= t[HALF_FOV];
    var alpha = blend_weight_at(d, uv0.x, uv0.y, uv1.x, uv1.y);
    // SeamFlow::shift: the flow is 0 at more than 12 degrees from the seam circle (sin 12 degrees).
    if (t[FLAGS + 1u] > 0.5 && abs(d.z) <= 0.20791169081775934) {
        let g = grid_position(d);
        let f = flow_at();
        uv0 = uv0 + vec2f(bilinear(f, GW, GH, g.y, g.x, true), bilinear(f + GW * GH, GW, GH, g.y, g.x, true));
        uv1 = uv1 + vec2f(bilinear(f + 2u * GW * GH, GW, GH, g.y, g.x, true), bilinear(f + 3u * GW * GH, GW, GH, g.y, g.x, true));
        if (valid0 && valid1) {
            alpha = blend_weight_at(d, uv0.x, uv0.y, uv1.x, uv1.y);
        }
    }
    var a = vec3f(0.0);
    var b = vec3f(0.0);
    if (valid0) { a = sample(0u, uv0.x, uv0.y); }
    if (valid1) { b = sample(1u, uv1.x, uv1.y); }
    if (t[FLAGS + 2u] > 0.5) {
        a = clamp((a + 255.0) * gains(0u, d) - 255.0, vec3f(0.0), vec3f(255.0));
        b = clamp((b + 255.0) * gains(1u, d) - 255.0, vec3f(0.0), vec3f(255.0));
    }
    let w0 = select(0.0, alpha, valid0);
    let w1 = select(0.0, 1.0 - alpha, valid1);
    var w = 0.0;
    if (w0 + w1 > 0.0) { w = w0 / (w0 + w1); } else if (valid0) { w = 1.0; }
    return floor(a * w + b * (1.0 - w) + 0.5);
}

@compute @workgroup_size(64)
fn stitch(@builtin(global_invocation_id) id: vec3u) {
    let quads = p.width / 4u;
    if (id.x >= quads || id.y >= p.rows) { return; }
    let y = p.first_row + id.y;
    var bytes: array<u32, 12>;
    for (var k = 0u; k < 4u; k++) {
        let c = min(pixel(id.x * 4u + k, y), vec3f(255.0));
        bytes[k * 3u] = u32(c.x);
        bytes[k * 3u + 1u] = u32(c.y);
        bytes[k * 3u + 2u] = u32(c.z);
    }
    let o = (id.y * p.width * 3u + id.x * 12u) / 4u;
    for (var w = 0u; w < 3u; w++) {
        out[o + w] = bytes[w * 4u] | (bytes[w * 4u + 1u] << 8u) | (bytes[w * 4u + 2u] << 16u) | (bytes[w * 4u + 3u] << 24u);
    }
}
