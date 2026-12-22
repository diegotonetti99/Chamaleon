//! The merge of an HDR bracket: the photos of one AEB bracket become one photo, as the "Merged Photo" export of
//! Insta360 Studio. The merge works on the dual-fisheye images, before the stitch.
//!
//! The steps:
//!
//! 1. **Order.** The exposures are sorted by their mean brightness. The reference is the middle exposure.
//! 2. **Consistency.** Each other exposure is compared with the reference after a histogram match. Where the
//!    exposure does not agree with the reference (for example a person moved), the pixels come from the reference,
//!    changed to the brightness of the exposure.
//! 3. **Weights.** On a smaller copy of each exposure, each pixel gets a weight from its brightness (a Gaussian
//!    curve) and its colour saturation.
//! 4. **Blend.** The grey images are blended with the weights in bands of increasing size (box filters of
//!    1, 5, 17, 65, ... pixels), and a local tone map is applied to the result.
//! 5. **Merge.** The weights are scaled so that the mix of the grey images has the brightness of the blend. Then
//!    the full-size exposures are mixed with these weights.
//!
//! Three exposures and four or more exposures use slightly different weights (see [`merge_bracket`]).
//! With a lens model, each other exposure is first turned onto the reference (see `align`), as Studio does
//! before step 2. Not done: brackets of two exposures.

use crate::dis::{linear_columns, linear_coord, linear_row, reflect101};
use crate::error::{invalid, unsupported, Result};
use crate::lens::LensModel;
use crate::stitch::Image;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// The scale and the offset of the merge of the exposures: each value `v` becomes `v / SCALE + OFFSET`.
const SCALE: f32 = 1.2;
const OFFSET: f32 = 42.500015;
/// The width of the Gaussian curve of the weights (8-bit levels).
const SIGMA: f32 = 51.0;
/// The base of the Gaussian curves. Studio uses 2.71828, not the exact e.
#[allow(clippy::approx_constant)]
const E: f32 = 2.71828;

/// A plane of 32-bit floats.
type Plane = crate::dis::Plane<f32>;

/// The result of [`merge_bracket`].
pub struct Merged {
    /// The merged image, the same size and layout as the exposures (RGB).
    pub data: Vec<u8>,
    /// The index (in the argument of [`merge_bracket`]) of the reference exposure.
    pub reference: usize,
}

/// Merges the exposures of one HDR bracket (decoded dual-fisheye RGB images of the same size) into one image.
/// Brackets of 3 exposures and of 4 or more exposures are supported. `lens`: the lens model of the reference
/// exposure, for lens crops of the image height. With it, the other exposures are first turned onto the reference.
pub fn merge_bracket(exposures: &[Image], lens: Option<&LensModel>) -> Result<Merged> {
    let n = exposures.len();
    if n == 2 {
        return unsupported("an HDR bracket of 2 exposures");
    }
    if n < 3 {
        return invalid("an HDR bracket needs at least 3 exposures");
    }
    let (w, h) = (exposures[0].width, exposures[0].height);
    for e in exposures {
        if e.channels != 3 || e.width != w || e.height != h || e.data.len() != w * h * 3 {
            return invalid("the exposures of an HDR bracket must be RGB images of the same size");
        }
    }
    if w < 8 || h < 8 {
        return invalid("the exposures are too small");
    }
    // The alignment turns lens crops of h x h: the columns after 2h would be black.
    if lens.is_some() {
        crate::stitch::check_photo_layout(w, h)?;
    }
    let keys: Vec<f32> = exposures.iter().map(|e| key(e.data, w, h)).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| keys[a].total_cmp(&keys[b]));
    let reference = if n == 3 { 1 } else { n / 2 };
    // The reference is not changed, thus it is not copied. The others are copies in sorted order, without the
    // reference.
    let ref_image = exposures[order[reference]].data;
    let mut others: Vec<Vec<u8>> = order
        .iter()
        .enumerate()
        .filter(|&(p, _)| p != reference)
        .map(|(_, &i)| exposures[i].data.to_vec())
        .collect();
    if let Some(model) = lens {
        crate::align::align_all(ref_image, &mut others, w, h, model);
    }
    let check = |(p, image): (usize, &mut Vec<u8>)| {
        // Studio does not check the second exposure of a bracket of 4 or more (index 1 is before the reference).
        if !(n > 3 && p == 1) {
            consistency(ref_image, image, w, h);
        }
    };
    #[cfg(feature = "parallel")]
    others.par_iter_mut().enumerate().for_each(check);
    #[cfg(not(feature = "parallel"))]
    others.iter_mut().enumerate().for_each(check);
    // The darkest exposure (never the reference) holds the merge.
    let first = others.remove(0);
    let mut rest: Vec<&[u8]> = others.iter().map(Vec::as_slice).collect();
    rest.insert(reference - 1, ref_image);
    let data = fuse(first, &rest, w, h, n > 3);
    Ok(Merged {
        data,
        reference: order[reference],
    })
}

/// The mean of all channels on a grid of approximately 100 x 100 points.
pub(crate) fn key(data: &[u8], w: usize, h: usize) -> f32 {
    let (sy, sx) = ((h / 100).max(1), (w / 100).max(1));
    let (mut sum, mut count) = (0f32, 0u32);
    for y in (0..h).step_by(sy) {
        for x in (0..w).step_by(sx) {
            for c in 0..3 {
                sum += f32::from(data[(y * w + x) * 3 + c]);
                count += 1;
            }
        }
    }
    sum / count as f32
}

/// The grey value of an RGB pixel (the fixed-point BT.601 weights).
pub(crate) fn luma(p: &[u8]) -> u8 {
    ((u32::from(p[0]) * 4899 + u32::from(p[1]) * 9617 + u32::from(p[2]) * 1868 + 8192) >> 14) as u8
}

pub(crate) fn gray(data: &[u8]) -> Vec<u8> {
    data.as_chunks::<3>().0.iter().map(|p| luma(p)).collect()
}

/// Calls `f(y, row)` for each row of `row_len` values of `out`. The rows are independent: with the feature
/// `parallel`, they use all processor cores.
pub(crate) fn for_each_row<T: Send>(
    out: &mut [T],
    row_len: usize,
    f: impl Fn(usize, &mut [T]) + Sync + Send,
) {
    #[cfg(feature = "parallel")]
    out.par_chunks_mut(row_len)
        .enumerate()
        .for_each(|(y, row)| f(y, row));
    #[cfg(not(feature = "parallel"))]
    out.chunks_mut(row_len)
        .enumerate()
        .for_each(|(y, row)| f(y, row));
}

/// Resizes an RGB image to a smaller size, each output pixel the mean of the input area that it covers.
pub(crate) fn resize_area(data: &[u8], w: usize, h: usize, nw: usize, nh: usize) -> Vec<u8> {
    let mut out = vec![0u8; nw * nh * 3];
    if w.is_multiple_of(nw) && h.is_multiple_of(nh) {
        let (fx, fy) = (w / nw, h / nh);
        let scale = 1.0 / (fx * fy) as f32;
        for_each_row(&mut out, nw * 3, |y, row| {
            for x in 0..nw {
                let mut sum = [0u32; 3];
                for yy in y * fy..(y + 1) * fy {
                    for xx in x * fx..(x + 1) * fx {
                        let p = (yy * w + xx) * 3;
                        for c in 0..3 {
                            sum[c] += u32::from(data[p + c]);
                        }
                    }
                }
                for c in 0..3 {
                    row[x * 3 + c] = (sum[c] as f32 * scale).round_ties_even().min(255.0) as u8;
                }
            }
        });
        return out;
    }
    // shortcut: a general scale uses the exact area of each input pixel in f64; OpenCV uses f32 tables, thus a
    // value can differ by 1. Only the photo sizes that do not divide by 4 use this.
    let (sx, sy) = (w as f64 / nw as f64, h as f64 / nh as f64);
    let span = |i: usize, s: f64, n: usize| -> Vec<(usize, f64)> {
        let (a, b) = (i as f64 * s, (i + 1) as f64 * s);
        (a.floor() as usize..(b.ceil() as usize).min(n))
            .map(|j| (j, (b.min(j as f64 + 1.0) - a.max(j as f64)).max(0.0)))
            .filter(|&(_, f)| f > 0.0)
            .collect()
    };
    for_each_row(&mut out, nw * 3, |y, row| {
        let ys = span(y, sy, h);
        for x in 0..nw {
            let xs = span(x, sx, w);
            let mut sum = [0f64; 3];
            for &(yy, fy) in &ys {
                for &(xx, fx) in &xs {
                    let p = (yy * w + xx) * 3;
                    for c in 0..3 {
                        sum[c] += f64::from(data[p + c]) * fx * fy;
                    }
                }
            }
            for c in 0..3 {
                row[x * 3 + c] = (sum[c] / (sx * sy)).round_ties_even().clamp(0.0, 255.0) as u8;
            }
        }
    });
    out
}

/// The mean of the `k` x `k` box around each sample (`k` odd), with the border reflected without the edge sample.
fn box_blur(p: &Plane, k: usize) -> Plane {
    if k <= 1 {
        return p.clone();
    }
    let r = (k / 2) as isize;
    let (w, h) = (p.w, p.h);
    let mut tmp = vec![0f64; w * h];
    for y in 0..h {
        let row = &p.data[y * w..(y + 1) * w];
        let mut sum: f64 = (-r..=r).map(|d| f64::from(row[reflect101(d, w)])).sum();
        for x in 0..w {
            tmp[y * w + x] = sum;
            let xi = x as isize;
            sum +=
                f64::from(row[reflect101(xi + r + 1, w)]) - f64::from(row[reflect101(xi - r, w)]);
        }
    }
    let mut out = Plane::new(w, h);
    let scale = 1.0 / (k * k) as f64;
    let mut sum: Vec<f64> = vec![0.0; w];
    for d in -r..=r {
        let yy = reflect101(d, h);
        for x in 0..w {
            sum[x] += tmp[yy * w + x];
        }
    }
    for y in 0..h {
        for x in 0..w {
            out.data[y * w + x] = (sum[x] * scale) as f32;
        }
        let (add, sub) = (
            reflect101(y as isize + r + 1, h),
            reflect101(y as isize - r, h),
        );
        for x in 0..w {
            sum[x] += tmp[add * w + x] - tmp[sub * w + x];
        }
    }
    out
}

/// The median of the 3 x 3 neighbourhood, with the edge samples repeated at the border.
fn median3(p: &Plane) -> Plane {
    let (w, h) = (p.w, p.h);
    let mut out = Plane::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let mut n = [0f32; 9];
            let mut i = 0;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                    let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                    n[i] = p.data[yy * w + xx];
                    i += 1;
                }
            }
            n.sort_by(f32::total_cmp);
            out.data[y * w + x] = n[4];
        }
    }
    out
}

/// The histogram match from grey image `a` to grey image `b`: for each level of `a`, the level of `b` with the same
/// rank. The images are sampled every `max(h, w) / 800` pixels.
pub(crate) fn histogram_match(a: &[u8], b: &[u8], w: usize, h: usize) -> [i32; 256] {
    let step = (h / 800).max(w / 800).max(1);
    let (mut ha, mut hb) = ([0i64; 256], [0i64; 256]);
    for y in (0..h).step_by(step) {
        for x in (0..w).step_by(step) {
            ha[usize::from(a[y * w + x])] += 1;
            hb[usize::from(b[y * w + x])] += 1;
        }
    }
    for i in 1..256 {
        ha[i] += ha[i - 1];
        hb[i] += hb[i - 1];
    }
    let mut map = [0i32; 256];
    for v in 0..256 {
        if let Some(u) = (0..256).find(|&u| ha[v] <= hb[u]) {
            map[v] = u as i32;
        }
    }
    map
}

/// Replaces the pixels of `image` that do not agree with `reference` by the reference, changed to the brightness of
/// `image`. The decision is made on quarter-size grey images.
fn consistency(reference: &[u8], image: &mut [u8], w: usize, h: usize) {
    let (kr, ki) = (
        (key(reference, w, h) + 0.5) as i32,
        (key(image, w, h) + 0.5) as i32,
    );
    let (qw, qh) = (w / 4, h / 4);
    let gr = gray(&resize_area(reference, w, h, qw, qh));
    let gi = gray(&resize_area(image, w, h, qw, qh));
    let m = histogram_match(&gr, &gi, qw, qh);
    let at = |v: i32| m[v.clamp(0, 255) as usize];
    let band = |v: i32, d: i32, up: bool| -> i32 {
        if up {
            if v + d > 255 {
                255
            } else {
                (at(v + d).max(m[v as usize] + d)).min(255)
            }
        } else if v - d < 0 {
            0
        } else {
            (at(v - d).min(m[v as usize] - d)).max(0)
        }
    };
    let eps = 0.001f32;
    let (t710, t70c) = {
        let t710 = m[245].min(4 * ki);
        (t710, m[239].min((t710 as f64 * 0.9) as i32))
    };
    let mut weight = Plane::new(qw, qh);
    for (i, (&r, &x)) in gr.iter().zip(&gi).enumerate() {
        let (r, x) = (i32::from(r), i32::from(x));
        let (lo10, lo16, hi10, hi16) = (
            band(r, 10, false),
            band(r, 16, false),
            band(r, 10, true),
            band(r, 16, true),
        );
        let mut v = if x >= lo10 {
            if x <= hi10 {
                1.0
            } else if x <= hi16 {
                ((hi16 - x) as f32 + eps) / ((hi16 - hi10) as f32 + eps)
            } else {
                0.0
            }
        } else if x >= lo16 {
            ((x - lo16) as f32 + eps) / ((lo10 - lo16) as f32 + eps)
        } else {
            0.0
        };
        v = v.clamp(0.0, 1.0);
        if ki < kr {
            // A darker exposure keeps its pixels where the reference is bright.
            let ramp = if r > t710 {
                1.0
            } else if r <= t70c {
                0.0
            } else {
                ((m[r as usize] - m[t70c as usize]) as f32 + eps)
                    / ((m[t710 as usize] - m[t70c as usize]) as f32 + eps)
            };
            v += (1.0 - v) * ramp;
        }
        weight.data[i] = v;
    }
    // The full-size weight is sampled one row at a time, the same as `resize_linear` to w x h.
    let weight = median3(&weight);
    let xs = linear_columns(&weight, w);
    for_each_row(image, w * 3, |y, row| {
        let ref_row = &reference[y * w * 3..][..w * 3];
        let mut keep_row = vec![0f32; w];
        let row_coord = linear_coord(y, weight.h as f64 / h as f64, weight.h);
        linear_row(&weight, row_coord, &xs, &mut keep_row);
        for ((px, rp), &keep) in row
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(ref_row.as_chunks::<3>().0)
            .zip(&keep_row)
        {
            let gain = if kr < ki {
                None
            } else {
                let y = i32::from(luma(rp));
                Some((m[y as usize] as f32 + 1.0) / (y as f32 + 1.0))
            };
            for c in 0..3 {
                let rep = match gain {
                    None => m[usize::from(rp[c])] as f32,
                    Some(g) => f32::from(rp[c]) * g,
                };
                px[c] = (rep * (1.0 - keep) + f32::from(px[c]) * keep)
                    .round_ties_even()
                    .clamp(0.0, 255.0) as u8;
            }
        }
    });
}

/// The weight of each pixel of a small RGB image: a Gaussian curve of the mean of the channels plus the spread of
/// the channels.
fn weights(small: &[u8], w: usize, h: usize, mu: f32, sigma: f32) -> Plane {
    let mut lut = [0f32; 256];
    let two_s2 = (sigma + sigma) * sigma;
    for (i, l) in lut.iter_mut().enumerate() {
        let d = i as f32 - mu;
        *l = E.powf(-d * d / two_s2) * 255.0;
    }
    let mut p = Plane::new(w, h);
    for (o, px) in p.data.iter_mut().zip(small.as_chunks::<3>().0) {
        let (a, b, c) = (u32::from(px[0]), u32::from(px[1]), u32::from(px[2]));
        let spread = a.max(b).max(c) - a.min(b).min(c);
        *o = spread as f32 + lut[((a + b + c) / 3) as usize];
    }
    p
}

/// The blend of the grey images with the weights in bands of increasing size.
fn blend(grays: &[Plane], weights: &[Plane]) -> Plane {
    let (w, h) = (grays[0].w, grays[0].h);
    let mut t = Plane::new(w, h);
    let odd = |v: f64| -> usize { ((v as i64) / 2 * 2 + 1) as usize };
    for (g, wt) in grays.iter().zip(weights) {
        let mut level = 0;
        let mut prev: Option<Plane> = None;
        let mut r0;
        loop {
            let r1 = odd(4f64.powi(level + 1));
            r0 = if level == 0 { 1 } else { odd(4f64.powi(level)) };
            if 2 * w.min(h) <= r1 {
                break;
            }
            let p = prev.take().unwrap_or_else(|| box_blur(g, r0));
            let wide = box_blur(g, r1);
            let wb = box_blur(wt, r0);
            for i in 0..t.data.len() {
                t.data[i] += (p.data[i] - wide.data[i]) * wb.data[i];
            }
            prev = Some(wide);
            level += 1;
            if level > 99 {
                break;
            }
        }
        let low = prev.unwrap_or_else(|| box_blur(g, r0));
        let wb = box_blur(wt, r0);
        for i in 0..t.data.len() {
            t.data[i] += low.data[i] * wb.data[i];
        }
    }
    t
}

/// The local tone map of the blend: an edge-preserving base, a compressed detail, a stretch of the extreme base
/// values, a detail boost in the mid tones and a lift of the deep shadows.
fn tone(t: &Plane) -> Plane {
    let (w, h) = (t.w, t.h);
    // The base: a guided filter of t / 255 with itself, radius 21, epsilon 0.01.
    let x = Plane {
        w,
        h,
        data: t
            .data
            .iter()
            .map(|&v| (f64::from(v) * (1.0 / 255.0)) as f32)
            .collect(),
    };
    let xx = Plane {
        w,
        h,
        data: x.data.iter().map(|&v| v * v).collect(),
    };
    let (m, mm) = (box_blur(&x, 43), box_blur(&xx, 43));
    let mut a = Plane::new(w, h);
    let mut b = Plane::new(w, h);
    for i in 0..m.data.len() {
        let var = mm.data[i] - m.data[i] * m.data[i];
        a.data[i] = var / (var + 0.01);
        b.data[i] = m.data[i] - a.data[i] * m.data[i];
    }
    let (ma, mb) = (box_blur(&a, 43), box_blur(&b, 43));
    let mut base: Vec<f32> = (0..m.data.len())
        .map(|i| ((ma.data[i] * x.data[i] + mb.data[i]) as f64 * 255.0) as f32)
        .collect();
    let mut detail: Vec<f32> = t.data.iter().zip(&base).map(|(&v, &b)| v - b).collect();
    for (d, b) in detail.iter_mut().zip(base.iter_mut()) {
        let c = if *d > 15.0 {
            (*d - 15.0) * 0.33 + 15.0
        } else if *d < -15.0 {
            (*d + 15.0) * 0.33 - 15.0
        } else {
            *d
        };
        *b += *d - c;
        *d = c;
    }
    // The range of t, from the values below 0 and above 255 of a sample.
    let step = (t.data.len() / 120000).max(1);
    let mut low: Vec<f32> = t
        .data
        .iter()
        .step_by(step)
        .copied()
        .filter(|&v| v < 0.0)
        .collect();
    let mut high: Vec<f32> = t
        .data
        .iter()
        .step_by(step)
        .copied()
        .filter(|&v| v > 255.0)
        .collect();
    low.sort_by(f32::total_cmp);
    high.sort_by(f32::total_cmp);
    let i_low = (low.len() as f32 * 0.001) as isize;
    // As Insta360 Studio: the index of the high end subtracts 0.1% of the LOW count (read from its code, not a typo).
    let i_high = ((high.len() as f32 - 1.0) - low.len() as f32 * 0.001) as isize;
    let lo = if i_low >= 0 && (i_low as usize) < low.len() {
        low[i_low as usize]
    } else {
        0.0
    };
    let hi = if i_high >= 0 && (i_high as usize) < high.len() {
        high[i_high as usize]
    } else {
        255.0
    };
    let (q2, q3) = (64.0f32, 224.0f32);
    let c1 = q2 / (q2 - lo);
    let d1 = -c1 * lo;
    let c2 = (255.0 - q3) / (hi - q3);
    let d2 = q3 - c2 * q3;
    let fv = -9120.25f32 / (1.0f32 / 1.15).ln();
    let mut boost = [0f32; 256];
    for (i, v) in boost.iter_mut().enumerate() {
        let d = 127.5 - i as f32;
        *v = (1.15 * E.powf(-(d * d) / fv)).max(1.0);
    }
    let shadow = (255.0f32 * 0.1 + 1.0).ln();
    let mut out = Plane::new(w, h);
    for i in 0..base.len() {
        let mut b = base[i];
        if b < q2 {
            b = b * c1 + d1;
        } else if b > q3 {
            b = b * c2 + d2;
        }
        let lift = (b * 0.1 + 1.0).ln() / shadow * 255.0 * 0.3;
        out.data[i] =
            boost[(b as i32).clamp(0, 255) as usize] * detail[i] + if lift > b { lift } else { b };
    }
    out
}

/// The fusion of the sorted exposures (the reference is checked already): `first`, then `rest`. The merge is written
/// into `first`: each pixel reads all the exposures before it is written.
fn fuse(mut first: Vec<u8>, rest: &[&[u8]], w: usize, h: usize, many: bool) -> Vec<u8> {
    let min_width = if many { 1000 } else { 200 };
    let sw = (w / 4).max(min_width).min(w);
    let sh = sw * h / w;
    let small: Vec<Vec<u8>> = std::iter::once(first.as_slice())
        .chain(rest.iter().copied())
        .map(|im| resize_area(im, w, h, sw, sh))
        .collect();
    let grays: Vec<Plane> = small
        .iter()
        .map(|s| Plane {
            w: sw,
            h: sh,
            data: gray(s).into_iter().map(f32::from).collect(),
        })
        .collect();
    let mut wts: Vec<Plane> = if many {
        small
            .iter()
            .map(|s| weights(s, sw, sh, ((255.0 - key(s, sw, sh)) + 127.5) * 0.5, SIGMA))
            .collect()
    } else {
        let params = [(255.0, SIGMA * 0.5), (127.5, SIGMA), (0.0, SIGMA * 0.5)];
        small
            .iter()
            .zip(params)
            .map(|(s, (mu, sg))| box_blur(&weights(s, sw, sh, mu, sg), 3))
            .collect()
    };
    let eps = if many { 1e-6f32 } else { 0.0 };
    for i in 0..sw * sh {
        let mut sum = eps;
        for wt in &wts {
            sum += wt.data[i];
        }
        for wt in &mut wts {
            wt.data[i] /= sum;
        }
    }
    drop(small);
    let t = tone(&blend(&grays, &wts));
    for i in 0..sw * sh {
        let mut den = eps;
        for (g, wt) in grays.iter().zip(&wts) {
            den += (g.data[i] / SCALE + OFFSET) * wt.data[i];
        }
        let k = (t.data[i] / SCALE + OFFSET) / den;
        for wt in &mut wts {
            wt.data[i] *= k;
        }
    }
    let (fy_scale, fx_scale) = (sh as f32 / h as f32, sw as f32 / w as f32);
    for_each_row(&mut first, w * 3, |y, row| {
        let fy = y as f32 * fy_scale;
        let y0 = fy as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = fy - y0 as f32;
        for x in 0..w {
            let fx = x as f32 * fx_scale;
            let x0 = fx as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = fx - x0 as f32;
            let (a, b, c, d) = (
                (1.0 - ty) * (1.0 - tx),
                (1.0 - ty) * tx,
                ty * (1.0 - tx),
                tx * ty,
            );
            let mut acc = [0f32; 3];
            for (k, wt) in wts.iter().enumerate() {
                // The first exposure is the output row: each pixel is read before it is written.
                let px = if k == 0 {
                    &row[x * 3..][..3]
                } else {
                    &rest[k - 1][(y * w + x) * 3..][..3]
                };
                let v = &wt.data;
                let wv = a * v[y0 * sw + x0]
                    + b * v[y0 * sw + x1]
                    + c * v[y1 * sw + x0]
                    + d * v[y1 * sw + x1];
                for (ch, acc) in acc.iter_mut().enumerate() {
                    *acc += (f32::from(px[ch]) / SCALE + OFFSET) * wv;
                }
            }
            for (ch, acc) in acc.iter().enumerate() {
                let v = (acc - OFFSET) * SCALE;
                // Studio rounds the merge of 3 exposures and truncates the merge of more.
                let v = if many { v.trunc() } else { v.round_ties_even() };
                row[x * 3 + ch] = v.clamp(0.0, 255.0) as u8;
            }
        }
    });
    first
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp_image(w: usize, h: usize, gain: f32) -> Vec<u8> {
        (0..w * h)
            .flat_map(|i| {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                let v = ((x / w as f32 * 200.0 + y / h as f32 * 40.0) * gain).min(255.0);
                [v as u8, (v * 0.9) as u8, (v * 0.8) as u8]
            })
            .collect()
    }

    /// A textured ramp with a moved square in exposure `k == 0`, so that the consistency step changes pixels.
    fn bracket_image(w: usize, h: usize, gain: f32, k: usize) -> Vec<u8> {
        (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                let noise = ((x * 7919 + y * 104729) % 31) as f32;
                let mut v =
                    (x as f32 / w as f32 * 180.0 + y as f32 / h as f32 * 40.0 + noise) * gain;
                if k == 0 && (w / 3..w / 2).contains(&x) && (h / 4..h / 2).contains(&y) {
                    v = 250.0 - v * 0.5;
                }
                let v = v.clamp(0.0, 255.0);
                [v as u8, (v * 0.85) as u8, (v * 0.7 + 20.0).min(255.0) as u8]
            })
            .collect()
    }

    /// The FNV-1a hash of the bytes.
    fn fnv(data: &[u8]) -> u64 {
        data.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        })
    }

    #[test]
    fn the_merge_output_does_not_change() {
        let cases: [(usize, usize, &[f32]); 4] = [
            (64, 32, &[0.5, 1.0, 1.6]),
            (70, 38, &[1.4, 0.6, 1.0]),
            (64, 32, &[1.6, 0.25, 0.5, 1.0, 1.2]),
            (66, 34, &[1.0, 1.6, 0.3, 0.6]),
        ];
        let mut got = Vec::new();
        for (w, h, gains) in cases {
            let data: Vec<Vec<u8>> = gains
                .iter()
                .enumerate()
                .map(|(k, &g)| bracket_image(w, h, g, k))
                .collect();
            let images: Vec<Image> = data
                .iter()
                .map(|d| Image {
                    width: w,
                    height: h,
                    channels: 3,
                    data: d,
                })
                .collect();
            got.push(fnv(&merge_bracket(&images, None).unwrap().data));
        }
        assert_eq!(
            got,
            [
                10736965989342557800,
                282555658273473820,
                6330518925173942975,
                4603930459711800099
            ]
        );
    }

    #[test]
    fn the_box_blur_is_the_mean_of_the_box_with_reflected_borders() {
        let p = Plane {
            w: 7,
            h: 5,
            data: (0..35).map(|i| ((i * 37) % 11) as f32).collect(),
        };
        let b = box_blur(&p, 5);
        for y in 0..5 {
            for x in 0..7 {
                let mut s = 0.0;
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        s += p.data
                            [reflect101(y as isize + dy, 5) * 7 + reflect101(x as isize + dx, 7)];
                    }
                }
                assert!((b.data[y * 7 + x] - s / 25.0).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn the_area_resize_by_4_rounds_ties_to_even() {
        // A block of sum 8 * 16 + 8 = 136: the mean is 8.5, which rounds to 8.
        let mut data = vec![8u8; 4 * 4 * 3];
        data[..3].fill(16);
        assert_eq!(resize_area(&data, 4, 4, 1, 1), vec![8, 8, 8]);
    }

    #[test]
    fn the_grey_value_uses_the_bt601_weights() {
        assert_eq!(luma(&[255, 255, 255]), 255);
        assert_eq!(luma(&[255, 0, 0]), 76);
        assert_eq!(luma(&[0, 255, 0]), 150);
        assert_eq!(luma(&[0, 0, 255]), 29);
    }

    #[test]
    fn a_bracket_of_two_exposures_is_not_supported() {
        let a = vec![0u8; 16 * 8 * 3];
        let im = Image {
            width: 16,
            height: 8,
            channels: 3,
            data: &a,
        };
        assert!(matches!(
            merge_bracket(&[im, im], None),
            Err(crate::Error::Unsupported(_))
        ));
    }

    #[test]
    fn the_reference_is_the_middle_exposure_and_the_merge_is_between_the_exposures() {
        let (w, h) = (64, 32);
        for gains in [vec![0.5f32, 1.0, 1.6], vec![1.6, 0.25, 0.5, 1.0, 1.2]] {
            let data: Vec<Vec<u8>> = gains.iter().map(|&g| ramp_image(w, h, g)).collect();
            let images: Vec<Image> = data
                .iter()
                .map(|d| Image {
                    width: w,
                    height: h,
                    channels: 3,
                    data: d,
                })
                .collect();
            let merged = merge_bracket(&images, None).unwrap();
            let mut sorted: Vec<usize> = (0..gains.len()).collect();
            sorted.sort_by(|&a, &b| gains[a].total_cmp(&gains[b]));
            let middle = if gains.len() == 3 { 1 } else { gains.len() / 2 };
            assert_eq!(merged.reference, sorted[middle]);
            let mean = |d: &[u8]| d.iter().map(|&v| f64::from(v)).sum::<f64>() / d.len() as f64;
            let (dark, bright) = (mean(&data[sorted[0]]), mean(&data[*sorted.last().unwrap()]));
            let m = mean(&merged.data);
            assert!(m > dark && m < bright, "{dark} < {m} < {bright}");
        }
    }
}
