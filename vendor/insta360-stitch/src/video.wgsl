// The video stitch of FrameStitcher::stitch_yuv420_full on the GPU, with the grid of `FrameStitcher::grid`
// and the gains of `FrameStitcher::fused` made on the GPU too. The lens model functions are those of lens.wgsl.

struct Params {
    width: u32,   // output width (luma)
    height: u32,  // output height (luma)
    size: u32,    // lens size (luma)
    step: u32,    // grid step
    gw: u32,      // grid points in a row
    gh: u32,      // grid rows
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
// The lens planes of the frame: luma (layers lens 0, lens 1) and chroma (Cb 0, Cb 1, Cr 0, Cr 1), R8.
@group(0) @binding(1) var luma_tex: texture_2d_array<f32>;
@group(0) @binding(7) var chroma_tex: texture_2d_array<f32>;
@group(0) @binding(8) var edge: sampler;
// 13 floats for each grid point: u0, v0, u1, v1, alpha, in0, in1, gains lens 0 (rgb), gains lens 1 (rgb).
@group(0) @binding(2) var<storage, read_write> grid: array<f32>;
@group(0) @binding(3) var<storage, read_write> cells_on: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<u32>;
// The model (head as in lens.wgsl), the grid angles, the alpha map and the lens masks: one time for each video.
@group(0) @binding(5) var<storage, read> t: array<f32>;
// For each frame: the rotations, the flags, the seam flow and the colour gains (see FRAME_*).
@group(0) @binding(6) var<storage, read> fr: array<f32>;

const WIDE: u32 = 13u;
// The fields of `fr`.
const F_CENTRE: u32 = 0u;
const F_ROWS: u32 = 9u;      // number of row rotations of lens 0 and lens 1
const F_FLOW: u32 = 11u;     // 1: seam flow
const F_FUSION: u32 = 12u;   // 1: colour fusion
const F_REACH: u32 = 13u;    // the seam flow is 0 where |d.z| is more than this (the sine of the reach angle)
const F_FLAT: u32 = 14u;     // 1: the output is a flat view
const F_VIEW: u32 = 16u;     // its matrix
const F_PANINI: u32 = 25u;   // FlatView: distance and edge
const F_MAPS: u32 = 32u;     // flow du0, dv0, du1, dv1 (GW x GH each), then gains lens 0, lens 1 (3 x GW x GH each)
const GAIN_EPSILON: f32 = 0.001;

fn col_at() -> u32 { return HEAD; }
fn row_at() -> u32 { return HEAD + 2u * params.gw; }
fn alpha_at() -> u32 { return row_at() + 2u * params.gh; }
fn mask_at() -> u32 { return alpha_at() + GW * GH; }
fn flow_at() -> u32 { return F_MAPS; }
fn gain_at() -> u32 { return F_MAPS + 4u * GW * GH; }
fn rows_at() -> u32 { return gain_at() + 6u * GW * GH; }

fn fmat(at: u32, v: vec3f) -> vec3f {
    return vec3f(
        fr[at] * v.x + fr[at + 1u] * v.y + fr[at + 2u] * v.z,
        fr[at + 3u] * v.x + fr[at + 4u] * v.y + fr[at + 5u] * v.z,
        fr[at + 6u] * v.x + fr[at + 7u] * v.y + fr[at + 8u] * v.z,
    );
}

// Bilinear sample of a map of sx x sy values at t[at..] (or fr[at..] if `frame`), as blend::bilinear.
fn bilinear(frame: bool, at: u32, sx: u32, sy: u32, x_in: f32, y_in: f32, wrap: bool) -> f32 {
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
    var a: f32; var b: f32; var c: f32; var d: f32;
    if (frame) {
        a = fr[at + y0 * sx + x0]; b = fr[at + y0 * sx + x1]; c = fr[at + y1 * sx + x0]; d = fr[at + y1 * sx + x1];
    } else {
        a = t[at + y0 * sx + x0]; b = t[at + y0 * sx + x1]; c = t[at + y1 * sx + x0]; d = t[at + y1 * sx + x1];
    }
    return (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy;
}

fn blend_weight_at(d: vec3f, u0: f32, v0: f32, u1: f32, v1: f32) -> f32 {
    let g = grid_position(d);
    let alpha = bilinear(false, alpha_at(), GW, GH, g.y, g.x, true);
    let s = f32(MASK) / t[BLEND_SIZE];
    let m0 = bilinear(false, mask_at(), MASK, MASK, (u0 + 0.5) * s - 0.5, (v0 + 0.5) * s - 0.5, false);
    let m1 = bilinear(false, mask_at() + MASK * MASK, MASK, MASK, (u1 + 0.5) * s - 0.5, (v1 + 0.5) * s - 0.5, false);
    let left = alpha * m0;
    let right = (1.0 - alpha) * m1;
    if (left > 0.0 || right > 0.0) {
        return left / (left + right);
    }
    return alpha;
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
    let fr_ = r - f32(r0);
    let fc = c - f32(c0);
    let r1 = min(r0 + 1u, GH - 1u);
    let base = gain_at() + l * GW * GH * 3u;
    var g: vec3f;
    for (var k = 0u; k < 3u; k++) {
        let a = fr[base + (r0 * GW + c0 % GW) * 3u + k];
        let b = fr[base + (r0 * GW + (c0 + 1u) % GW) * 3u + k];
        let c2 = fr[base + (r1 * GW + c0 % GW) * 3u + k];
        let d2 = fr[base + (r1 * GW + (c0 + 1u) % GW) * 3u + k];
        let top = a * (1.0 - fc) + b * fc;
        let bottom = c2 * (1.0 - fc) + d2 * fc;
        g[k] = top * (1.0 - fr_) + bottom * fr_;
    }
    return g;
}

// FlatView::ray.
fn flat_ray(x: f32, y: f32) -> vec3f {
    let d = fr[F_PANINI];
    let q = x * fr[F_PANINI + 1u];
    let k = q * q;
    let c = (sqrt(1.0 + k * (1.0 - d * d)) - k * d) / (1.0 + k);
    let s = (d + c) / (d + 1.0);
    return vec3f(x * s, y * s, c);
}

// row_rotation of lens l at fraction f, applied to pos.
fn row_ray(l: u32, f: f32, pos: vec3f) -> vec3f {
    let n0 = u32(fr[F_ROWS]);
    let n = u32(fr[F_ROWS + l]);
    let first = rows_at() + select(0u, 9u * n0, l == 1u);
    let x = f * f32(n - 1u);
    let i = min(u32(x), n - 2u);
    let w = x - f32(i);
    let a = fmat(first + 9u * i, pos);
    let b = fmat(first + 9u * (i + 1u), pos);
    // The matrices are interpolated linearly: the product with pos is linear in the matrix.
    return a * (1.0 - w) + b * w;
}

// FrameStitcher::grid and the gains of FrameStitcher::fused: one grid point.
@compute @workgroup_size(64)
fn make_grid(@builtin(global_invocation_id) id: vec3<u32>) {
    let k = id.x;
    if k >= params.gw * params.gh { return; }
    let j = k / params.gw;
    let i = k % params.gw;
    let rs = vec2f(t[row_at() + 2u * j], t[row_at() + 2u * j + 1u]);
    let cs = vec2f(t[col_at() + 2u * i], t[col_at() + 2u * i + 1u]);
    var pos = vec3f(-rs.x * cs.x, rs.y, rs.x * cs.y);
    if fr[F_FLAT] > 0.5 { pos = normalize(fmat(F_VIEW, flat_ray(cs.x, rs.x))); }
    let d = fmat(F_CENTRE, pos);
    let l0 = lens_ray(0u, d);
    let l1 = lens_ray(1u, d);
    var p: array<f32, 13>;
    p[0] = l0.x; p[1] = l0.y; p[2] = l1.x; p[3] = l1.y;
    p[4] = blend_weight_at(d, l0.x, l0.y, l1.x, l1.y);
    p[5] = t[HALF_FOV] - l0.z;
    p[6] = t[HALF_FOV] - l1.z;
    let size = f32(params.size);
    let centre = array<vec3f, 2>(l0, l1);
    for (var l = 0u; l < 2u; l++) {
        if fr[F_ROWS + l] < 2.0 { continue; }
        let f = clamp(centre[l].y / size, 0.0, 1.0);
        let r = lens_ray(l, row_ray(l, f, pos));
        p[2u * l] = r.x;
        p[2u * l + 1u] = r.y;
        p[5u + l] = t[HALF_FOV] - r.z;
    }
    // SeamFlow::shift: 0 at more than the reach angle from the seam circle.
    if fr[F_FLOW] > 0.5 && abs(d.z) <= fr[F_REACH] {
        let g = grid_position(d);
        let f = flow_at();
        let s0 = vec2f(bilinear(true, f, GW, GH, g.y, g.x, true), bilinear(true, f + GW * GH, GW, GH, g.y, g.x, true));
        let s1 = vec2f(bilinear(true, f + 2u * GW * GH, GW, GH, g.y, g.x, true), bilinear(true, f + 3u * GW * GH, GW, GH, g.y, g.x, true));
        p[0] += s0.x; p[1] += s0.y; p[2] += s1.x; p[3] += s1.y;
        p[4] = blend_weight_at(d, l0.x + s0.x, l0.y + s0.y, l1.x + s1.x, l1.y + s1.y);
    }
    var g0 = vec3f(1.0);
    var g1 = vec3f(1.0);
    if fr[F_FUSION] > 0.5 {
        g0 = gains(0u, d);
        g1 = gains(1u, d);
    }
    p[7] = g0.x; p[8] = g0.y; p[9] = g0.z; p[10] = g1.x; p[11] = g1.y; p[12] = g1.z;
    for (var n = 0u; n < WIDE; n++) {
        grid[k * WIDE + n] = p[n];
    }
}

fn changed(k: u32) -> bool {
    for (var n = 7u; n < WIDE; n++) {
        if abs(grid[k * WIDE + n] - 1.0) > GAIN_EPSILON { return true; }
    }
    return false;
}

// The active cells of the colour fusion: one cell.
@compute @workgroup_size(64)
fn make_cells(@builtin(global_invocation_id) id: vec3<u32>) {
    let cells = params.gw - 1u;
    let c = id.x;
    if c >= cells * (params.gh - 1u) { return; }
    let j = c / cells;
    let i = c % cells;
    let gw = params.gw;
    let on = fr[F_FUSION] > 0.5 && (changed(j * gw + i) || changed(j * gw + i + 1u) || changed((j + 1u) * gw + i) || changed((j + 1u) * gw + i + 1u));
    cells_on[c] = select(0u, 1u, on);
}

// The change of the lens positions (u0, v0, u1, v1) from one output pixel to the next, to the right and down. Only
// for a flat view.
var<private> right_step: vec4f;
var<private> down_step: vec4f;

// Sample of a lens plane (layer of the luma or chroma texture) at (u, v), with the filter of the output.
fn sample(chroma: bool, layer: u32, u: f32, v: f32) -> f32 {
    if fr[F_FLAT] < 0.5 { return tap(chroma, layer, u, v); }
    // Chroma has half of the positions and half of the output pixels: the same step.
    var a = right_step.xy;
    var b = down_step.xy;
    if (layer & 1u) == 1u { a = right_step.zw; b = down_step.zw; }
    let detail = max(length(a), length(b));
    if detail > 1.2 {
        // The mean of the area of the pixel.
        let n = u32(clamp(ceil(detail), 2.0, 8.0));
        var sum = 0.0;
        for (var j = 0u; j < n; j++) {
            for (var i = 0u; i < n; i++) {
                let f = (vec2f(f32(i), f32(j)) + 0.5) / f32(n) - 0.5;
                sum += tap(chroma, layer, u + a.x * f.x + b.x * f.y, v + a.y * f.x + b.y * f.y);
            }
        }
        return sum / f32(n * n);
    }
    if chroma { return tap(chroma, layer, u, v); }
    return cubic(layer, u, v);
}

fn cubic_weights(t: f32) -> vec4f {
    return vec4f(
        ((-0.5 * t + 1.0) * t - 0.5) * t,
        (1.5 * t - 2.5) * t * t + 1.0,
        ((-1.5 * t + 2.0) * t + 0.5) * t,
        (0.5 * t - 0.5) * t * t,
    );
}

// Catmull-Rom sample of the luma.
fn cubic(layer: u32, u_in: f32, v_in: f32) -> f32 {
    let last = i32(params.size) - 1;
    let u = clamp(u_in, 0.0, f32(last));
    let v = clamp(v_in, 0.0, f32(last));
    let x = i32(u);
    let y = i32(v);
    let wx = cubic_weights(u - f32(x));
    let wy = cubic_weights(v - f32(y));
    var sum = 0.0;
    for (var j = 0; j < 4; j++) {
        var row = vec4f(0.0);
        for (var i = 0; i < 4; i++) {
            let at = clamp(vec2i(x + i - 1, y + j - 1), vec2i(0), vec2i(last));
            row[i] = textureLoad(luma_tex, at, layer, 0).r;
        }
        sum += dot(row, wx) * wy[j];
    }
    return clamp(sum * 255.0, 0.0, 255.0);
}

// Bilinear sample of a lens plane (layer of the luma or chroma texture) at (u, v). Edges repeat.
// textureGather at the corner of texels (x, y) and (x + 1, y + 1) gives the 4 bytes, as the processor reads them.
fn tap(chroma: bool, layer: u32, u_in: f32, v_in: f32) -> f32 {
    let size = select(params.size, params.size / 2u, chroma);
    let m = f32(size - 1u);
    let u = clamp(u_in, 0.0, m);
    let v = clamp(v_in, 0.0, m);
    let x = u32(u);
    let y = u32(v);
    let fx = u - f32(x);
    let fy = v - f32(y);
    let c = vec2f(f32(x) + 1.0, f32(y) + 1.0) / f32(size);
    var g: vec4f;
    if chroma {
        g = textureGather(0, chroma_tex, edge, c, layer);
    } else {
        g = textureGather(0, luma_tex, edge, c, layer);
    }
    // x: (x, y + 1), y: (x + 1, y + 1), z: (x + 1, y), w: (x, y).
    let q = round(g * 255.0);
    return (q.w * (1.0 - fx) + q.z * fx) * (1.0 - fy) + (q.x * (1.0 - fx) + q.y * fx) * fy;
}

fn blend_weight(valid0: bool, valid1: bool, alpha: f32) -> f32 {
    var w0 = 0.0;
    var w1 = 0.0;
    if valid0 { w0 = alpha; }
    if valid1 { w1 = 1.0 - alpha; }
    if w0 + w1 > 0.0 { return w0 / (w0 + w1); }
    if valid0 { return 1.0; }
    return 0.0;
}

// The 13 values of a grid point: a = (u0, v0, u1, v1), b = (alpha, in0, in1, gain 0 r),
// c = (gain 0 g, gain 0 b, gain 1 r, gain 1 g), d = gain 1 b.
struct W { a: vec4f, b: vec4f, c: vec4f, d: f32 }

// Grid point k: the blend values, and the gains if `gains`.
fn load(k: u32, gains: bool) -> W {
    let o = k * WIDE;
    var w: W;
    w.a = vec4f(grid[o], grid[o + 1u], grid[o + 2u], grid[o + 3u]);
    w.b = vec4f(grid[o + 4u], grid[o + 5u], grid[o + 6u], grid[o + 7u]);
    if gains {
        w.c = vec4f(grid[o + 8u], grid[o + 9u], grid[o + 10u], grid[o + 11u]);
        w.d = grid[o + 12u];
    }
    return w;
}

fn mix_w(p: W, q: W, f: f32) -> W {
    return W(p.a + (q.a - p.a) * f, p.b + (q.b - p.b) * f, p.c + (q.c - p.c) * f, p.d + (q.d - p.d) * f);
}

fn blend(w: W, layer0: u32, layer1: u32, chroma: bool) -> f32 {
    var u0 = w.a.x; var v0 = w.a.y; var u1 = w.a.z; var v1 = w.a.w;
    if chroma {
        u0 = u0 * 0.5; v0 = (v0 - 0.5) * 0.5; u1 = u1 * 0.5; v1 = (v1 - 0.5) * 0.5;
    }
    let weight = blend_weight(w.b.y > 0.0, w.b.z > 0.0, w.b.x);
    if weight >= 1.0 { return sample(chroma, layer0, u0, v0); }
    if weight <= 0.0 { return sample(chroma, layer1, u1, v1); }
    return sample(chroma, layer0, u0, v0) * weight + sample(chroma, layer1, u1, v1) * (1.0 - weight);
}

fn rgb(l: u32, u: f32, v: f32) -> vec3<f32> {
    let y = sample(false, l, u, v);
    let cb = sample(true, l, u * 0.5, (v - 0.5) * 0.5) - 128.0;
    let cr = sample(true, 2u + l, u * 0.5, (v - 0.5) * 0.5) - 128.0;
    return vec3<f32>(y + 1.5748 * cr, y - 0.18732 * cb - 0.46812 * cr, y + 1.8556 * cb);
}

fn colour(c_in: vec3<f32>, gain: vec3<f32>) -> vec3<f32> {
    let c = clamp(c_in, vec3<f32>(0.0), vec3<f32>(255.0));
    return clamp((c + 255.0) * gain - 255.0, vec3<f32>(0.0), vec3<f32>(255.0));
}

fn fused(w: W) -> vec3<f32> {
    let weight = blend_weight(w.b.y > 0.0, w.b.z > 0.0, w.b.x);
    let g0 = vec3<f32>(w.b.w, w.c.x, w.c.y);
    let g1 = vec3<f32>(w.c.z, w.c.w, w.d);
    var c: vec3<f32>;
    if weight >= 1.0 {
        c = colour(rgb(0u, w.a.x, w.a.y), g0);
    } else if weight <= 0.0 {
        c = colour(rgb(1u, w.a.z, w.a.w), g1);
    } else {
        c = colour(rgb(0u, w.a.x, w.a.y), g0) * weight + colour(rgb(1u, w.a.z, w.a.w), g1) * (1.0 - weight);
    }
    let y = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
    return vec3<f32>(y, (c.z - y) / 1.8556 + 128.0, (c.x - y) / 1.5748 + 128.0);
}

fn is_active(x: u32, cy: u32) -> bool {
    let s = params.step;
    let cells = params.gw - 1u;
    let rows = params.gh - 1u;
    let i = min(x / s, cells - 1u);
    let j0 = min((2u * cy) / s, rows - 1u);
    let j1 = min((2u * cy + 1u) / s, rows - 1u);
    return cells_on[j0 * cells + i] != 0u || cells_on[j1 * cells + i] != 0u;
}

fn to_byte(v: f32) -> u32 {
    return u32(clamp(v + 0.5, 0.0, 255.0));
}

// The grid row of luma row y: the index j and the fraction, as grid_line.
fn grid_row(y: f32) -> vec2f {
    let s = f32(params.step);
    let j = min(u32(y / s), params.gh - 2u);
    return vec2f(f32(j), y / s - f32(j));
}

// Grid column i, interpolated along the rows at r = (j, fy).
fn column(r: vec2f, i: u32, gains: bool) -> W {
    let j = u32(r.x);
    return mix_w(load(j * params.gw + i, gains), load((j + 1u) * params.gw + i, gains), r.y);
}

@compute @workgroup_size(64)
fn stitch(@builtin(global_invocation_id) id: vec3<u32>) { block(id.x, id.y); }

// 8 x 2 luma pixels and their 4 chroma pixels (Cb and Cr).
fn block(bx: u32, cy: u32) {
    let x0 = bx * 8u;
    if x0 >= params.width || cy >= params.height / 2u { return; }
    let s = f32(params.step);
    // The rows: luma 2 cy, luma 2 cy + 1, and the chroma row (between them).
    let rows = array<vec2f, 3>(grid_row(f32(2u * cy)), grid_row(f32(2u * cy + 1u)), grid_row(2.0 * f32(cy) + 0.5));
    var left: array<W, 3>;
    var right: array<W, 3>;
    var cell = 0xffffffffu;
    var gains = false;
    var lw = array<u32, 4>(0u, 0u, 0u, 0u);
    var wb = 0u;
    var wr = 0u;
    for (var k = 0u; k < 8u; k++) {
        let x = x0 + k;
        let xf = f32(x);
        let i = min(u32(xf / s), params.gw - 2u);
        let on = is_active(x, cy);
        if i != cell || (on && !gains) {
            cell = i;
            gains = on;
            for (var r = 0u; r < 3u; r++) {
                left[r] = column(rows[r], i, on);
                right[r] = column(rows[r], i + 1u, on);
            }
        }
        let fx = (xf - f32(i) * s) / s;
        let w0 = mix_w(left[0], right[0], fx);
        let w1 = mix_w(left[1], right[1], fx);
        right_step = (right[0].a - left[0].a) / s;
        down_step = w1.a - w0.a;
        var v0: u32;
        var v1: u32;
        if on {
            let c0 = fused(w0);
            let c1 = fused(w1);
            v0 = to_byte(c0.x);
            v1 = to_byte(c1.x);
            if (k & 1u) == 0u {
                wb |= to_byte((c0.y + c1.y) / 2.0) << (4u * k);
                wr |= to_byte((c0.z + c1.z) / 2.0) << (4u * k);
            }
        } else {
            v0 = u32(blend(w0, 0u, 1u, false) + 0.5);
            v1 = u32(blend(w1, 0u, 1u, false) + 0.5);
            if (k & 1u) == 0u {
                let wc = mix_w(left[2], right[2], fx);
                wb |= u32(blend(wc, 0u, 1u, true) + 0.5) << (4u * k);
                wr |= u32(blend(wc, 2u, 3u, true) + 0.5) << (4u * k);
            }
        }
        lw[k / 4u] |= v0 << (8u * (k % 4u));
        lw[2u + k / 4u] |= v1 << (8u * (k % 4u));
    }
    let w = params.width;
    let at0 = (2u * cy * w + x0) / 4u;
    let at1 = ((2u * cy + 1u) * w + x0) / 4u;
    out[at0] = lw[0]; out[at0 + 1u] = lw[1];
    out[at1] = lw[2]; out[at1 + 1u] = lw[3];
    let plane = w * params.height;
    let cw = w / 2u;
    out[(plane + cy * cw + x0 / 2u) / 4u] = wb;
    out[(plane + plane / 4u + cy * cw + x0 / 2u) / 4u] = wr;
}
