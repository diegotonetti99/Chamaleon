//! The global alignment of the exposures of an HDR bracket, as Insta360 Studio (`globalAlignment`) does before the
//! merge. The camera turns a little between the exposures (by less than approximately 0.1 degree on a tripod). Each
//! exposure gets the rotation that puts it on the reference exposure.
//!
//! The steps:
//!
//! 1. **Track.** On grey copies at a quarter of the size (the darker one histogram-matched to the brighter one), the
//!    DIS flow goes from the reference to the exposure and back. Points with texture and with a forward-backward
//!    error of less than 1 pixel (full size) are kept.
//! 2. **Lift.** The lens model changes the two positions of each point to two directions.
//! 3. **Fit.** One rotation of the camera puts the reference directions on the exposure directions (least squares,
//!    with the points of large error removed).
//! 4. **Remap.** Each pixel of the exposure is sampled at the position of its rotated direction (bilinear). The
//!    positions come from a table at 1/16 of the size.
//!
//! Studio tracks corners with the Lucas-Kanade flow and uses RANSAC. Thus the result is not identical to Studio.

use crate::dis::{dis, Params, Plane};
use crate::hdr::{gray, histogram_match, key, resize_area};
use crate::lens::LensModel;
use crate::math::*;

/// The step (pixels) of the table of sample positions.
const STEP: usize = 16;
/// The step (quarter-size pixels) of the grid of tracked points.
const GRID: usize = 8;
/// The largest angle (degrees) from the lens axis of a tracked point.
const MAX_ANGLE: f64 = 95.0;

/// The directions of the table nodes of one lens: node (i, j) is at the lens-crop position (i * STEP, j * STEP).
struct Rays {
    n: usize,
    rays: Vec<Option<Vec3>>,
}

impl Rays {
    fn new(model: &LensModel, l: usize, size: usize) -> Self {
        let n = size.div_ceil(STEP) + 1;
        let axis = apply(&transpose(&model.lenses[l].rotation), &[0.0, 0.0, 1.0]);
        let mut rays = vec![None; n * n];
        // Each node starts from a solved neighbour. The rows start from the node above, from the centre row out.
        let c = (size / 2 / STEP).min(n - 1);
        let solve = |rays: &mut Vec<Option<Vec3>>, i: usize, j: usize, start: Vec3| {
            let d = model.pixel_ray(l, (i * STEP) as f64, (j * STEP) as f64, &start);
            rays[j * n + i] = d;
            d.unwrap_or(start)
        };
        for j in (c..n).chain((0..c).rev()) {
            let above = match j.cmp(&c) {
                std::cmp::Ordering::Greater => j - 1,
                std::cmp::Ordering::Less => j + 1,
                std::cmp::Ordering::Equal => c,
            };
            let start = rays[above * n + c].unwrap_or(axis);
            let row_start = solve(&mut rays, c, j, start);
            let mut s = row_start;
            for i in c + 1..n {
                s = solve(&mut rays, i, j, s);
            }
            s = row_start;
            for i in (0..c).rev() {
                s = solve(&mut rays, i, j, s);
            }
        }
        Rays { n, rays }
    }

    /// The direction of the node nearest to (u, v).
    fn near(&self, u: f64, v: f64) -> Option<Vec3> {
        let at = |x: f64| ((x / STEP as f64).round().max(0.0) as usize).min(self.n - 1);
        self.rays[at(v) * self.n + at(u)]
    }
}

/// Aligns each of `images` to `reference` (RGB, `w` x `h`, two lens crops of `h` x `h` side by side). An image stays
/// as it is if too few points are tracked. Lens crops smaller than 256 pixels (too small for the flow) are not
/// aligned.
pub(crate) fn align_all(
    reference: &[u8],
    images: &mut [Vec<u8>],
    w: usize,
    h: usize,
    model: &LensModel,
) {
    if h < 256 {
        return;
    }
    let rays = [Rays::new(model, 0, h), Rays::new(model, 1, h)];
    // One exposure after the other: a track at the same time as another needs approximately 190 MB more for a
    // 72 MP photo.
    for image in images {
        if let Some(rotation) = fit(&track(reference, image, w, h, model, &rays)) {
            *image = remap(image, w, h, model, &rays, &rotation);
        }
    }
}

/// Gives the pairs (reference direction, exposure direction) of the tracked points.
fn track(
    reference: &[u8],
    image: &[u8],
    w: usize,
    h: usize,
    model: &LensModel,
    rays: &[Rays; 2],
) -> Vec<(Vec3, Vec3)> {
    let (qw, qh) = (w / 4, h / 4);
    let mut gr = gray(&resize_area(reference, w, h, qw, qh));
    let mut gi = gray(&resize_area(image, w, h, qw, qh));
    if key(image, w, h) < key(reference, w, h) {
        let m = histogram_match(&gi, &gr, qw, qh);
        gi.iter_mut().for_each(|v| *v = m[usize::from(*v)] as u8);
    } else {
        let m = histogram_match(&gr, &gi, qw, qh);
        gr.iter_mut().for_each(|v| *v = m[usize::from(*v)] as u8);
    }
    let (pr, pi) = (
        Plane {
            w: qw,
            h: qh,
            data: gr,
        },
        Plane {
            w: qw,
            h: qh,
            data: gi,
        },
    );
    let p = Params::default();
    let forward = || dis(&p, &pr, &pi, None, None);
    let backward = || dis(&p, &pi, &pr, None, None);
    #[cfg(feature = "parallel")]
    let ((fx, fy), (bx, by)) = rayon::join(forward, backward);
    #[cfg(not(feature = "parallel"))]
    let ((fx, fy), (bx, by)) = (forward(), backward());
    // The texture of a point: the smaller eigenvalue of the structure tensor in a 7 x 7 window.
    let texture = |x: usize, y: usize| {
        let (mut a, mut b, mut c) = (0f64, 0f64, 0f64);
        for yy in y - 3..=y + 3 {
            for xx in x - 3..=x + 3 {
                let gx = f64::from(pr.at(xx + 1, yy)) - f64::from(pr.at(xx - 1, yy));
                let gy = f64::from(pr.at(xx, yy + 1)) - f64::from(pr.at(xx, yy - 1));
                (a, b, c) = (a + gx * gx, b + gx * gy, c + gy * gy);
            }
        }
        (a + c) / 2.0 - ((a - c) * (a - c) / 4.0 + b * b).sqrt()
    };
    let mut points = Vec::new();
    for y in (GRID..qh.saturating_sub(GRID)).step_by(GRID) {
        for x in (GRID..qw.saturating_sub(GRID)).step_by(GRID) {
            let (dx, dy) = (fx.at(x, y), fy.at(x, y));
            let (tx, ty) = (x as f32 + dx, y as f32 + dy);
            if !(tx >= 0.0 && ty >= 0.0 && tx <= (qw - 1) as f32 && ty <= (qh - 1) as f32) {
                continue;
            }
            let (ix, iy) = (tx.round() as usize, ty.round() as usize);
            let fb = (dx + bx.at(ix, iy)).hypot(dy + by.at(ix, iy));
            if fb < 0.25 {
                points.push((x, y, dx, dy, texture(x, y)));
            }
        }
    }
    let best = points.iter().map(|p| p.4).fold(0.0, f64::max);
    let full = |q: f64| (q + 0.5) * 4.0 - 0.5;
    let mut pairs = Vec::new();
    for &(x, y, dx, dy, t) in &points {
        if t < 0.01 * best || t <= 0.0 {
            continue;
        }
        let (u0, v0) = (full(x as f64), full(y as f64));
        let (u1, v1) = (
            full(x as f64 + f64::from(dx)),
            full(y as f64 + f64::from(dy)),
        );
        let l = usize::from(u0 >= h as f64);
        let off = (l * h) as f64;
        if (u1 >= h as f64) != (l == 1) {
            continue;
        }
        let lift = |u: f64, v: f64| {
            let d = model.pixel_ray(l, u - off, v, &rays[l].near(u - off, v)?)?;
            let axis = apply(&transpose(&model.lenses[l].rotation), &[0.0, 0.0, 1.0]);
            (dot(&d, &axis).clamp(-1.0, 1.0).acos().to_degrees() < MAX_ANGLE).then_some(d)
        };
        if let (Some(a), Some(b)) = (lift(u0, v0), lift(u1, v1)) {
            pairs.push((a, b));
        }
    }
    pairs
}

/// The rotation of a rotation vector (Rodrigues).
fn rotation_of(w: &Vec3) -> Mat3 {
    let t = norm(w);
    if t < 1e-15 {
        return IDENTITY;
    }
    let k = [w[0] / t, w[1] / t, w[2] / t];
    let (s, c) = t.sin_cos();
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let kk = [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]];
            let id = if i == j { 1.0 } else { 0.0 };
            id * c + s * kk[i][j] + (1.0 - c) * k[i] * k[j]
        })
    })
}

/// Solves the 3 x 3 system `m x = r` (Cramer).
fn solve3(m: &Mat3, r: &Vec3) -> Option<Vec3> {
    let det = |m: &Mat3| dot(&m[0], &cross(&m[1], &m[2]));
    let d = det(m);
    if d.abs() < 1e-12 {
        return None;
    }
    Some(std::array::from_fn(|k| {
        let mut mk = *m;
        (0..3).for_each(|i| mk[i][k] = r[i]);
        det(&mk) / d
    }))
}

/// The rotation R with b ~ R a for the pairs (a, b): Gauss-Newton steps, each after the removal of the pairs with
/// an error of more than 3 times the median error. `None`: fewer than 20 pairs.
fn fit(pairs: &[(Vec3, Vec3)]) -> Option<Mat3> {
    let mut r = IDENTITY;
    let mut used: Vec<&(Vec3, Vec3)> = pairs.iter().collect();
    for _ in 0..5 {
        if used.len() < 20 {
            return None;
        }
        let (mut m, mut rhs) = ([[0.0; 3]; 3], [0.0; 3]);
        for (a, b) in &used {
            let ra = apply(&r, a);
            let e: Vec3 = std::array::from_fn(|i| b[i] - ra[i]);
            let x = cross(&ra, &e);
            for i in 0..3 {
                rhs[i] += x[i];
                for j in 0..3 {
                    m[i][j] += if i == j { 1.0 } else { 0.0 } - ra[i] * ra[j];
                }
            }
        }
        r = mul(&rotation_of(&solve3(&m, &rhs)?), &r);
        let err = |(a, b): &(Vec3, Vec3)| norm(&std::array::from_fn(|i| b[i] - apply(&r, a)[i]));
        let mut errs: Vec<f64> = pairs.iter().map(err).collect();
        errs.sort_by(f64::total_cmp);
        let limit = 3.0 * errs[errs.len() / 2];
        used = pairs.iter().filter(|p| err(p) <= limit).collect();
    }
    Some(r)
}

/// Samples each pixel of `image` at the position of its direction turned by `rotation` (bilinear, in the same lens).
fn remap(
    image: &[u8],
    w: usize,
    h: usize,
    model: &LensModel,
    rays: &[Rays; 2],
    rotation: &Mat3,
) -> Vec<u8> {
    // The offset (du, dv) of the sample position at each node of each lens; 0 outside the lens.
    let tables: Vec<Vec<(f32, f32)>> = rays
        .iter()
        .enumerate()
        .map(|(l, rays)| {
            let n = rays.n;
            (0..n * n)
                .map(|k| {
                    let Some(d) = rays.rays[k] else {
                        return (0.0, 0.0);
                    };
                    let (u, v) = model.project(l, &apply(rotation, &d));
                    let (du, dv) = (u - ((k % n) * STEP) as f64, v - ((k / n) * STEP) as f64);
                    if du.is_finite() && dv.is_finite() {
                        (du as f32, dv as f32)
                    } else {
                        (0.0, 0.0)
                    }
                })
                .collect()
        })
        .collect();
    let n = rays[0].n;
    let s = 1.0 / STEP as f32;
    let row = |y: usize, out: &mut [u8]| {
        let (gy, fy) = ((y / STEP).min(n - 2), (y % STEP) as f32 * s);
        for (l, table) in tables.iter().enumerate() {
            let off = l * h;
            for x in 0..h {
                let (gx, fx) = ((x / STEP).min(n - 2), (x % STEP) as f32 * s);
                let t = |i: usize, j: usize| table[(gy + j) * n + gx + i];
                let lerp2 = |f: fn(&(f32, f32)) -> f32| {
                    let top = f(&t(0, 0)) * (1.0 - fx) + f(&t(1, 0)) * fx;
                    let bottom = f(&t(0, 1)) * (1.0 - fx) + f(&t(1, 1)) * fx;
                    top * (1.0 - fy) + bottom * fy
                };
                let su = (x as f32 + lerp2(|p| p.0)).clamp(0.0, (h - 1) as f32);
                let sv = (y as f32 + lerp2(|p| p.1)).clamp(0.0, (h - 1) as f32);
                let (x0, y0) = (su as usize, sv as usize);
                let (x1, y1) = ((x0 + 1).min(h - 1), (y0 + 1).min(h - 1));
                let (ax, ay) = (su - x0 as f32, sv - y0 as f32);
                let px =
                    |xx: usize, yy: usize, c: usize| f32::from(image[(yy * w + off + xx) * 3 + c]);
                for c in 0..3 {
                    let top = px(x0, y0, c) * (1.0 - ax) + px(x1, y0, c) * ax;
                    let bottom = px(x0, y1, c) * (1.0 - ax) + px(x1, y1, c) * ax;
                    out[(off + x) * 3 + c] = (top * (1.0 - ay) + bottom * ay).round() as u8;
                }
            }
        }
    };
    let mut out = vec![0u8; image.len()];
    crate::hdr::for_each_row(&mut out, w * 3, row);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lens::Lens;

    #[test]
    fn the_fit_finds_the_rotation_of_the_pairs() {
        let truth = rotation_of(&[0.0004, -0.0011, 0.0007]);
        let mut pairs: Vec<(Vec3, Vec3)> = (0..200)
            .map(|k| {
                let t = k as f64 * 0.37;
                let a = normalize(&[t.sin(), (1.3 * t).cos(), 0.5 + (0.7 * t).sin()]);
                (a, apply(&truth, &a))
            })
            .collect();
        // Outliers: 10 pairs with a large error.
        for p in pairs.iter_mut().take(10) {
            p.1 = normalize(&[p.1[0] + 0.05, p.1[1], p.1[2]]);
        }
        let r = fit(&pairs).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert!((r[i][j] - truth[i][j]).abs() < 1e-9, "{r:?}");
            }
        }
        assert!(fit(&pairs[..10]).is_none());
    }

    /// The lens model of an X5 without v6 calibration: lens 0 looks along +z, lens 1 along -z.
    fn model(size: usize) -> LensModel {
        let c = (size as f64 - 1.0) / 2.0;
        let lens = |rotation| Lens {
            rotation,
            cx: c,
            cy: c,
            radius: size as f64 / 2.0,
            mei: None,
        };
        LensModel {
            lenses: [lens(IDENTITY), lens(axis_rotation('y', 180.0))],
            coefficients: [0.0, 0.03159, -8.415e-5, 2.201e-6, -1.284e-8],
            half_fov: 100.0,
            level: IDENTITY,
            blend: None,
        }
    }

    /// Renders the scene `f` (a grey value for each direction) in the two lenses; 0 outside the lenses.
    fn render(model: &LensModel, size: usize, f: impl Fn(&Vec3) -> f64) -> Vec<u8> {
        let w = 2 * size;
        let mut out = vec![0u8; w * size * 3];
        for l in 0..2 {
            let axis = apply(&transpose(&model.lenses[l].rotation), &[0.0, 0.0, 1.0]);
            for y in 0..size {
                let mut start = axis;
                for x in 0..size {
                    let Some(d) = model.pixel_ray(l, x as f64, y as f64, &start) else {
                        continue;
                    };
                    start = d;
                    if dot(&d, &axis) < 0.0 {
                        continue;
                    }
                    let v = f(&d).round().clamp(0.0, 255.0) as u8;
                    out[(y * w + l * size + x) * 3..][..3].fill(v);
                }
            }
        }
        out
    }

    #[test]
    fn a_turned_darker_exposure_is_turned_back_onto_the_reference() {
        let size = 512;
        let m = model(size);
        let scene = |d: &Vec3| {
            128.0
                + 50.0 * (31.0 * d[0]).sin() * (27.0 * d[1]).cos()
                + 40.0 * (23.0 * d[2] + 7.0 * d[0]).sin()
        };
        let turn = rotation_of(&normalize(&[0.3, -1.0, 0.5]).map(|v| v * 1f64.to_radians()));
        let reference = render(&m, size, scene);
        // The exposure: the scene turned by 1 degree (approximately 3 pixels) and 0.6 times as bright.
        let image = render(&m, size, |d| 0.6 * scene(&apply(&transpose(&turn), d)));
        let darker = render(&m, size, |d| 0.6 * scene(d));
        let mut images = [image.clone()];
        align_all(&reference, &mut images, 2 * size, size, &m);
        let aligned = &images[0];
        let error = |a: &[u8]| {
            let (mut sum, mut n) = (0.0, 0usize);
            for l in 0..2 {
                for y in 0..size {
                    for x in 0..size {
                        let (dx, dy) = (x as f64 - 255.5, y as f64 - 255.5);
                        // Inside approximately 80 degrees of the lens axis.
                        if dx.hypot(dy) < 200.0 {
                            let i = (y * 2 * size + l * size + x) * 3;
                            sum += (f64::from(a[i]) - f64::from(darker[i])).powi(2);
                            n += 1;
                        }
                    }
                }
            }
            (sum / n as f64).sqrt()
        };
        let (before, after) = (error(&image), error(aligned));
        assert!(
            after < 0.15 * before,
            "error {before} before, {after} after"
        );
    }

    /// The HDR merge with a lens model turns the exposures onto the reference before the merge. Its bytes must not
    /// change: a change in the alignment or the merge changes the hash.
    #[test]
    fn the_hdr_merge_with_a_lens_model_does_not_change() {
        let size = 256;
        let m = model(size);
        let scene = |d: &Vec3| {
            128.0
                + 50.0 * (31.0 * d[0]).sin() * (27.0 * d[1]).cos()
                + 40.0 * (23.0 * d[2] + 7.0 * d[0]).sin()
        };
        let turn = rotation_of(&normalize(&[0.3, -1.0, 0.5]).map(|v| v * 1f64.to_radians()));
        let data = [
            render(&m, size, |d| 0.6 * scene(&apply(&transpose(&turn), d))),
            render(&m, size, scene),
            render(&m, size, |d| 1.4 * scene(&apply(&turn, d))),
        ];
        let images: Vec<crate::Image> = data
            .iter()
            .map(|d| crate::Image {
                width: 2 * size,
                height: size,
                channels: 3,
                data: d,
            })
            .collect();
        let fnv = |data: &[u8]| {
            data.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
            })
        };
        let merged = crate::hdr::merge_bracket(&images, Some(&m)).unwrap().data;
        let unaligned = crate::hdr::merge_bracket(&images, None).unwrap().data;
        assert_ne!(merged, unaligned, "the alignment did not change the merge");
        assert_eq!(fnv(&merged), 17829044696261474598);
        // With a lens model, the exposures must have the photo layout (two lens crops side by side).
        let wide = vec![0u8; (2 * size + 8) * size * 3];
        let wide: Vec<crate::Image> = (0..3)
            .map(|_| crate::Image {
                width: 2 * size + 8,
                height: size,
                channels: 3,
                data: &wide,
            })
            .collect();
        assert!(crate::hdr::merge_bracket(&wide, Some(&m)).is_err());
    }
}
