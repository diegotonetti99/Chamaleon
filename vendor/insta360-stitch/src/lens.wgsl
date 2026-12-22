// The lens model of photo.wgsl and video.wgsl: the Rust code puts this file in front of each shader. Each shader
// declares the table `t`.

const PI: f32 = 3.14159265358979;
const TAU: f32 = 6.28318530717959;
const GW: u32 = 200u;
const GH: u32 = 100u;
const MASK: u32 = 800u;
// The fields of the head of the table `t` (see `table` in photo_gpu.rs).
const ROT: u32 = 9u;
const CENTRE: u32 = 27u;
const HALF_FOV: u32 = 31u;
const BLEND_SIZE: u32 = 32u;
const RADIUS: u32 = 33u;
const POLY: u32 = 35u;
const POLY_FOV: u32 = 40u;
const MEI: u32 = 48u;
const FLAGS: u32 = 80u;
const HEAD: u32 = 128u;

fn mat(at: u32, v: vec3f) -> vec3f {
    return vec3f(
        t[at] * v.x + t[at + 1u] * v.y + t[at + 2u] * v.z,
        t[at + 3u] * v.x + t[at + 4u] * v.y + t[at + 5u] * v.z,
        t[at + 6u] * v.x + t[at + 7u] * v.y + t[at + 8u] * v.z,
    );
}

// (row, column) of the camera-frame direction d on the 200 x 100 grid (blend::grid_position).
fn grid_position(d: vec3f) -> vec2f {
    let q = vec3f(-d.z, -d.x, d.y);
    let theta = acos(clamp(q.z / length(q), -1.0, 1.0));
    var phi = atan2(q.y, q.x);
    if (phi < 0.0) { phi = phi + TAU; }
    var c = f32(GW) * (1.0 - phi / TAU);
    c = c - floor(c / f32(GW)) * f32(GW);
    return vec2f(theta * f32(GH - 1u) / PI, c);
}

// LensModel::lens_ray: (u, v, phi in degrees) of the output direction `pos` in lens l.
fn lens_ray(l: u32, pos: vec3f) -> vec3f {
    let r = mat(ROT + 9u * l, pos);
    let phi = degrees(atan2(length(r.xy), r.z));
    var o: vec2f;
    if (t[FLAGS] > 0.5) {
        let m = MEI + 16u * l;
        let z = r.z + t[m] * length(r);
        let x = r.x / z;
        let y = r.y / z;
        let r2 = x * x + y * y;
        let k = m + 3u;
        let radial = 1.0 + r2 * (t[k] + r2 * (t[k + 1u] + r2 * (t[k + 2u] + r2 * (t[k + 3u] + r2 * t[k + 4u]))));
        let a = t[k + 5u] + t[k + 7u] * r2;
        let b = t[k + 6u] + t[k + 8u] * r2;
        let xd = x * radial + a * (r2 + 2.0 * x * x) + 2.0 * x * y * b + t[k + 9u] * r2 + t[k + 11u] * r2 * r2;
        let yd = y * radial + b * (r2 + 2.0 * y * y) + 2.0 * x * y * a + t[k + 10u] * r2 + t[k + 12u] * r2 * r2;
        o = vec2f(t[m + 1u] * xd, t[m + 2u] * yd);
    } else {
        let c = POLY;
        let poly = t[c] + phi * (t[c + 1u] + phi * (t[c + 2u] + phi * (t[c + 3u] + phi * t[c + 4u])));
        let rr = poly / t[POLY_FOV] * t[RADIUS + l];
        let theta = atan2(r.y, r.x);
        o = vec2f(rr * cos(theta), rr * sin(theta));
    }
    return vec3f(o.x + t[CENTRE + 2u * l], o.y + t[CENTRE + 2u * l + 1u], phi);
}
