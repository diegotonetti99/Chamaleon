//! This module matches the colours of the two lenses at the seam, as Insta360 Studio ("Chromatic Calibration",
//! `FisheyeImageFusion` with the MGP algorithm).
//!
//! The module samples a band of 4 rows around the seam from each lens, on a sphere whose equator is the seam
//! (200 x 100). From the pixels where the two lenses show the same structure (normalized cross-correlation), it
//! finds the usual colour difference. It then solves for a colour correction of each lens from all overlap pixels
//! near that difference (Y, U and V, least squares with a smoothness term, conjugate
//! gradient). The result is a gain map for each lens on a 200 x 100 panorama. The render multiplies each lens
//! colour c (0 to 255) before the seam blend: c' = (c + 255) * gain - 255. Away from the seam, the gain is 1.
//! The panorama has the camera frame: lens 0 at its centre direction, the zenith at the top.

use crate::blend::{camera_from_pano, grid_position, pano_from_camera};
use crate::lens::LensModel;
use crate::math::*;

const W: usize = 200;
const H: usize = 100;
/// The rows of the seam sphere that Insta360 samples: within 2 % of H of the equator.
const BAND: [usize; 4] = [48, 49, 50, 51];
/// Insta360 samples each band at 800 x 16, then reduces it to 200 x 4 (`INTER_AREA`).
const BAND_SAMPLES: (usize, usize) = (800, 16);
/// `ExtendImage(0.03)`: columns added on each side (they repeat the other end of the seam circle).
const EXTEND: usize = 6;
const XW: usize = W + 2 * EXTEND;
/// The rows of the MGP region: rows 40..60 of the seam sphere. Lens 0 has unknowns in rows 40..52, lens 1 in rows
/// 48..60. The overlap is rows 48..52.
const CROP0: usize = 40;
const CROP_ROWS: usize = 20;
const LENS_ROWS: [std::ops::Range<usize>; 2] = [0..12, 8..20];
const OVERLAP: std::ops::Range<usize> = 8..12;
const NCC_MIN: f64 = 0.96;
const SSD_MAX: f64 = 6400.0;
const LAMBDA: f64 = 0.1;
const CG_TOLERANCE: f64 = 1e-4;
/// The columns of the robust range: 6 + (int)(0.125 * H) from each end of the extended row.
const RANGE_COLUMNS: std::ops::Range<usize> = 18..194;

/// The gain map of each lens on the 200 x 100 camera-frame panorama: [r, g, b] for each pixel, row by row.
#[derive(Debug, Clone, PartialEq)]
pub struct FusionMaps {
    pub gain: [Vec<[f32; 3]>; 2],
}

impl FusionMaps {
    /// No colour change.
    pub fn identity() -> Self {
        FusionMaps {
            gain: [vec![[1.0; 3]; W * H], vec![[1.0; 3]; W * H]],
        }
    }

    /// The gains of both lenses for the direction `d` in the camera frame (bilinear).
    pub fn gains_at(&self, d: &Vec3) -> [[f32; 3]; 2] {
        let p = pano_from_camera(d);
        let theta = p[2].clamp(-1.0, 1.0).acos();
        let phi = p[1].atan2(p[0]).rem_euclid(std::f64::consts::TAU);
        let r = (theta * (H - 1) as f64 / std::f64::consts::PI).clamp(0.0, (H - 1) as f64);
        let c = phi * W as f64 / std::f64::consts::TAU;
        let (r0, c0) = (r.floor() as usize, c.floor() as usize);
        let (fr, fc) = ((r - r0 as f64) as f32, (c - c0 as f64) as f32);
        let r1 = (r0 + 1).min(H - 1);
        std::array::from_fn(|l| {
            let at = |r: usize, c: usize| self.gain[l][r * W + c % W];
            std::array::from_fn(|k| {
                let top = at(r0, c0)[k] * (1.0 - fc) + at(r0, c0 + 1)[k] * fc;
                let bottom = at(r1, c0)[k] * (1.0 - fc) + at(r1, c0 + 1)[k] * fc;
                top * (1.0 - fr) + bottom * fr
            })
        })
    }
}

/// The direction of seam-sphere position (row, column) in the panorama frame: the seam sphere turned by Ry(pi/2).
fn seam_direction(row: f64, col: f64) -> Vec3 {
    let (st, ct) = (row * std::f64::consts::PI / H as f64).sin_cos();
    // The columns go in the direction of Insta360 (the left and right sides of the fold are not the same).
    let (sp, cp) = (-col * std::f64::consts::TAU / W as f64).sin_cos();
    let v = [st * cp, st * sp, ct];
    [v[2], v[1], -v[0]]
}

/// What the colour fusion of a video keeps from one frame to the next, as Insta360 Studio: the solution of the frame
/// before (the start of the next solve, which then does 5 to 25 steps) and the threshold of the robust range, which
/// changes slowly (0.98 of the old value and 0.02 of the new value). A new history is the state of the first frame.
#[derive(Debug, Clone, Default)]
pub struct FusionHistory {
    solution: Option<[Vec<f64>; 3]>,
    threshold: Option<f64>,
}

/// The parts of the video colour fusion that come only from the model and the lens size: the lens positions of the
/// band samples and the invalid mask. Make it one time for each video.
#[derive(Debug, Clone)]
pub(crate) struct FusionGeometry {
    /// The positions in the two lenses of band sample (x, y), at index y * 800 + x.
    lens_pos: Vec<[(f64, f64); 2]>,
    invalid: Vec<bool>,
}

impl FusionGeometry {
    /// `size` is the lens image size (pixels). The model must have its level rotation; the module uses the camera
    /// frame.
    pub(crate) fn new(model: &LensModel, size: usize) -> Self {
        let unlevel = transpose(&model.level);
        let (bw, bh) = BAND_SAMPLES;
        let lens_pos = (0..bh)
            .flat_map(|y| (0..bw).map(move |x| (x, y)))
            .map(|(x, y)| {
                let (sx, sy) = video_band_position(x, y);
                let d = seam_direction(BAND[0] as f64 + sy, sx);
                let ray = model.ray(&apply(&unlevel, &camera_from_pano(&d)));
                [(ray.u[0], ray.v[0]), (ray.u[1], ray.v[1])]
            })
            .collect();
        FusionGeometry {
            lens_pos,
            invalid: invalid_mask(model, size),
        }
    }
}

/// Computes the gain maps for one video frame (the photo uses [`photo_fusion_maps`]). `sample(lens, u, v)` gives the
/// colour [r, g, b] (0 to 255) at the lens pixel position (u, v), bilinear. `geometry` comes from the model and the
/// lens size. It starts from `history` and updates it.
pub(crate) fn fusion_maps_after(
    geometry: &FusionGeometry,
    sample: impl Fn(usize, f64, f64) -> [f32; 3],
    history: &mut FusionHistory,
) -> FusionMaps {
    // The band images: 800 x 16 bilinear samples (rounded to 8 bits, aligned corners), then the mean of each 4 x 4
    // block.
    let (bw, bh) = BAND_SAMPLES;
    let mut band = [
        vec![[0u8; 3]; BAND.len() * W],
        vec![[0u8; 3]; BAND.len() * W],
    ];
    let mut sums = [
        vec![[0u32; 3]; BAND.len() * W],
        vec![[0u32; 3]; BAND.len() * W],
    ];
    for y in 0..bh {
        for x in 0..bw {
            let p = geometry.lens_pos[y * bw + x];
            let cell = (y * BAND.len() / bh) * W + x * W / bw;
            for l in 0..2 {
                let c = sample(l, p[l].0, p[l].1);
                for k in 0..3 {
                    sums[l][cell][k] += c[k].round_ties_even().clamp(0.0, 255.0) as u32;
                }
            }
        }
    }
    let block = ((bw / W) * (bh / BAND.len())) as f32;
    for l in 0..2 {
        for (out, sum) in band[l].iter_mut().zip(&sums[l]) {
            *out = std::array::from_fn(|k| (sum[k] as f32 / block).round_ties_even() as u8);
        }
    }
    mgp(&band, &geometry.invalid, history)
}

/// The seam-sphere position (column, band row) of band pixel (x, y) of a video frame: aligned corners, as the photo
/// band (see [`band_image`]). Studio samples the video band through its neural flow. The library samples it without a
/// flow, with and without a seam model.
fn video_band_position(x: usize, y: usize) -> (f64, f64) {
    let (bw, bh) = BAND_SAMPLES;
    (
        x as f64 * (W - 1) as f64 / (bw - 1) as f64,
        y as f64 * (BAND.len() - 1) as f64 / (bh - 1) as f64,
    )
}

/// The invalid mask: a band position outside one of the two lens images.
fn invalid_mask(model: &LensModel, size: usize) -> Vec<bool> {
    let unlevel = transpose(&model.level);
    let inside = |u: f64, v: f64| {
        (0.0..=1.0).contains(&(u / size as f64)) && (0.0..=1.0).contains(&(v / size as f64))
    };
    (0..BAND.len() * W)
        .map(|k| {
            let d = seam_direction(BAND[k / W] as f64, (k % W) as f64);
            let ray = model.ray(&apply(&unlevel, &camera_from_pano(&d)));
            !(inside(ray.u[0], ray.v[0]) && inside(ray.u[1], ray.v[1]))
        })
        .collect()
}

/// The gain maps of a photo, as Studio (`FisheyeImageFusion`): the band images come from the lens maps of the seam
/// flow (`lens`, see [`crate::seamflow::SeamFlow`]: frame position / frame size on the 200 x 100 grid of each lens).
/// `pixel(x, y)` gives the colour [r, g, b] of frame pixel (x, y), with the two lens images side by side.
pub(crate) fn photo_fusion_maps(
    model: &LensModel,
    size: usize,
    lens: &[Vec<[f32; 2]>; 2],
    pixel: impl Fn(usize, usize) -> [u8; 3],
) -> FusionMaps {
    let (fw, fh) = (2 * size, size);
    let mut band = [Vec::new(), Vec::new()];
    for (l, out) in band.iter_mut().enumerate() {
        // The 4 x 200 band map: a remap of the lens map (one column of wrap on each side) at the grid position of
        // each band cell.
        let padded: Vec<[f32; 2]> = (0..crate::blend::H)
            .flat_map(|r| {
                let row = &lens[l][r * crate::blend::W..(r + 1) * crate::blend::W];
                std::iter::once(row[crate::blend::W - 1])
                    .chain(row.iter().copied())
                    .chain(std::iter::once(row[0]))
            })
            .collect();
        let m4: Vec<[f32; 2]> = (0..BAND.len() * W)
            .map(|k| {
                let d = camera_from_pano(&seam_direction(BAND[k / W] as f64, (k % W) as f64));
                let (r, c) = grid_position(&d);
                cv_remap(
                    &padded,
                    crate::blend::W + 2,
                    crate::blend::H,
                    (c + 1.0) as f32,
                    r as f32,
                )
            })
            .collect();
        // The 16 x 800 band image, then the mean of each 4 x 4 block.
        let image = band_image(&m4, &pixel, fw, fh);
        let (bw, bh) = BAND_SAMPLES;
        let block = ((bw / W) * (bh / BAND.len())) as f32;
        *out = (0..BAND.len() * W)
            .map(|k| {
                let (r, c) = (k / W, k % W);
                let mut sum = [0u32; 3];
                for y in 0..bh / BAND.len() {
                    for x in 0..bw / W {
                        let p = image[(r * bh / BAND.len() + y) * bw + c * bw / W + x];
                        for i in 0..3 {
                            sum[i] += u32::from(p[i]);
                        }
                    }
                }
                sum.map(|v| (v as f32 / block).round_ties_even() as u8)
            })
            .collect();
    }
    mgp(
        &band,
        &invalid_mask(model, size),
        &mut FusionHistory::default(),
    )
}

/// OpenCV `remap` (INTER_LINEAR, float map, BORDER_REPLICATE) of a 2-channel float map of `w` x `h` at (x, y): the
/// position is rounded to 1/32 of a cell.
fn cv_remap(m: &[[f32; 2]], w: usize, h: usize, x: f32, y: f32) -> [f32; 2] {
    let (ix, iy) = (
        (x * 32.0).round_ties_even() as i64,
        (y * 32.0).round_ties_even() as i64,
    );
    let (fx, fy) = ((ix & 31) as f32 / 32.0, (iy & 31) as f32 / 32.0);
    let (x0, y0) = (ix >> 5, iy >> 5);
    let at = |x: i64, y: i64| {
        m[y.clamp(0, h as i64 - 1) as usize * w + x.clamp(0, w as i64 - 1) as usize]
    };
    let wt = [
        (1.0 - fy) * (1.0 - fx),
        (1.0 - fy) * fx,
        fy * (1.0 - fx),
        fy * fx,
    ];
    let p = [
        at(x0, y0),
        at(x0 + 1, y0),
        at(x0, y0 + 1),
        at(x0 + 1, y0 + 1),
    ];
    [0, 1].map(|ch| p[0][ch] * wt[0] + p[1][ch] * wt[1] + p[2][ch] * wt[2] + p[3][ch] * wt[3])
}

/// The Studio sample of an 8-bit colour frame (`fw` x `fh`) at frame position (x, y): on each of the two rows,
/// round(p0 (1 - fx)) + round(p1 fx); then round(top (1 - fy)) + round(bottom fy), each sum limited to 255.
fn band_sample(
    pixel: &impl Fn(usize, usize) -> [u8; 3],
    fw: usize,
    fh: usize,
    x: f32,
    y: f32,
) -> [u8; 3] {
    let x = x.min((fw - 1) as f32).max(0.0);
    let y = y.min((fh - 1) as f32).max(0.0);
    let (x0, y0) = (x as usize, y as usize);
    let (x1, y1) = ((x0 + 1).min(fw - 1), (y0 + 1).min(fh - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let mix = |a: [u8; 3], b: [u8; 3], t: f32| {
        std::array::from_fn(|i| {
            let v = (f32::from(a[i]) * (1.0 - t)).round_ties_even()
                + (f32::from(b[i]) * t).round_ties_even();
            v.min(255.0) as u8
        })
    };
    mix(
        mix(pixel(x0, y0), pixel(x1, y0), fx),
        mix(pixel(x0, y1), pixel(x1, y1), fx),
        fy,
    )
}

/// The 16 x 800 band image of the 4 x 200 band map `m4` (frame / frame size), as Studio: aligned corners (band
/// pixel (x, y) is at map position (x 199 / 799, y 3 / 15)). A position that is not above 0 gives black.
fn band_image(
    m4: &[[f32; 2]],
    pixel: &impl Fn(usize, usize) -> [u8; 3],
    fw: usize,
    fh: usize,
) -> Vec<[u8; 3]> {
    let (bw, bh) = BAND_SAMPLES;
    let sx = ((W - 1) as f64 / (bw - 1) as f64) as f32;
    let sy = ((BAND.len() - 1) as f64 / (bh - 1) as f64) as f32;
    (0..bw * bh)
        .map(|k| {
            let n = crate::seamflow::studio_lerp(
                m4,
                W,
                BAND.len(),
                (k % bw) as f32 * sx,
                (k / bw) as f32 * sy,
            );
            if n[0] > 0.0 && n[1] > 0.0 {
                band_sample(pixel, fw, fh, fw as f32 * n[0], fh as f32 * n[1])
            } else {
                [0; 3]
            }
        })
        .collect()
}

/// The MGP colour correction (`ImageFusionMGPCpu::GetRatioMapFast`) of the two band images [r, g, b] (4 x 200,
/// rows 48..52 of the seam sphere), and the panorama gain maps.
fn mgp(band: &[Vec<[u8; 3]>; 2], invalid: &[bool], history: &mut FusionHistory) -> FusionMaps {
    // ExtendPixelValue (rows above and below repeat the band edge rows) and ExtendImage (wrapped columns), then
    // the crop of rows 40..60: crop row r is seam row 40 + r.
    let at = |l: usize, r: usize, x: usize| -> [f64; 3] {
        let row = (CROP0 + r).clamp(BAND[0], BAND[3]) - BAND[0];
        let col = (x + W - EXTEND) % W;
        band[l][row * W + col].map(f64::from)
    };
    let bad = |r: usize, x: usize| invalid[(r - OVERLAP.start) * W + (x + W - EXTEND) % W];

    // The NCC mask on the overlap, interior pixels: 3 x 3 x 3 samples.
    let (oh, mut ncc_pass, mut both_pass) = (
        OVERLAP.len(),
        vec![false; OVERLAP.len() * XW],
        vec![false; OVERLAP.len() * XW],
    );
    for i in 1..oh - 1 {
        for x in 1..XW - 1 {
            let mut a = Vec::with_capacity(27);
            let mut b = Vec::with_capacity(27);
            for di in 0..3 {
                for dx in 0..3 {
                    let r = OVERLAP.start + i + di - 1;
                    a.extend(at(0, r, x + dx - 1));
                    b.extend(at(1, r, x + dx - 1));
                }
            }
            // Insta360 uses the correlation without the mean subtraction (in f32, with 1e-8 in each sum).
            let (mut sab, mut saa, mut sbb, mut ssd) = (0.0f32, 1e-8f32, 1e-8f32, 0.0f32);
            for (&p, &q) in a.iter().zip(&b) {
                let (p, q) = (p as f32, q as f32);
                sab += p * q;
                saa += p * p;
                sbb += q * q;
                ssd += (p - q) * (p - q);
            }
            let (ncc, ssd) = ((sab / (saa * sbb).sqrt()) as f64, ssd as f64);
            ncc_pass[i * XW + x] = ncc > NCC_MIN;
            both_pass[i * XW + x] = ncc > NCC_MIN && ssd / 27.0 < SSD_MAX;
        }
    }
    let (n_ncc, n_both) = (
        ncc_pass.iter().filter(|&&v| v).count(),
        both_pass.iter().filter(|&&v| v).count(),
    );
    let mut mask = if n_ncc == 0 || n_both as f64 / n_ncc as f64 <= 0.5 {
        ncc_pass
    } else {
        both_pass
    };
    for i in 0..oh {
        for x in 0..XW {
            if bad(OVERLAP.start + i, x) {
                mask[i * XW + x] = false;
            }
        }
    }

    // The robust range of L - R per channel.
    let mut diffs: [Vec<f64>; 3] = Default::default();
    for i in 0..oh {
        for x in RANGE_COLUMNS {
            if mask[i * XW + x] {
                let (a, b) = (at(0, OVERLAP.start + i, x), at(1, OVERLAP.start + i, x));
                for k in 0..3 {
                    diffs[k].push(a[k] - b[k]);
                }
            }
        }
    }
    let n = diffs[0].len();
    if n == 0 {
        return FusionMaps::identity();
    }
    let (mut lo, mut hi, mut dmax) = ([0.0; 3], [0.0; 3], 0.0f64);
    for k in 0..3 {
        diffs[k].sort_by(f64::total_cmp);
        let cut = (0.2 * n as f64) as usize;
        let (p20, p80) = (diffs[k][cut], diffs[k][n - 1 - cut]);
        (lo[k], hi[k]) = (p20 - 10.0, p80 + 10.0);
        dmax = dmax.max(p20.abs()).max(p80.abs());
    }
    if lo.iter().sum::<f64>() + hi.iter().sum::<f64>() < 0.0 {
        hi = hi.map(|v| v.max(0.0));
    } else {
        lo = lo.map(|v| v.min(0.0));
    }
    // In a video, the threshold changes slowly from frame to frame (an integer, as in Insta360).
    let t = match history.threshold {
        Some(old) => (old * 0.98 + dmax.clamp(20.0, 100.0) * 0.02).round(),
        None => dmax.clamp(20.0, 100.0),
    };
    history.threshold = Some(t);
    let slope = 4.0 / t;
    let (lo2, hi2) = (lo.map(|v| v - t), hi.map(|v| v + t));
    // Insta360 solves from x = 0 with at most 100 steps when it has no earlier solution (a photo, the first frame
    // of a video). From the solution of the frame before, it does 5 to 25 steps.
    let dmax_int = dmax as i64;
    let cg_iterations = match history.solution {
        None => 100,
        Some(_) if dmax_int <= 20 => 5,
        Some(_) if dmax_int >= 121 => 25,
        Some(_) => ((dmax_int - 20) / 5 + 5) as usize,
    };

    // The unknowns: one for each pixel of each lens in its rows, in row-major order, lens 0 before lens 1.
    let mut id = [
        vec![usize::MAX; CROP_ROWS * XW],
        vec![usize::MAX; CROP_ROWS * XW],
    ];
    let mut count = 0;
    for r in 0..CROP_ROWS {
        for x in 0..XW {
            for l in 0..2 {
                if LENS_ROWS[l].contains(&r) {
                    id[l][r * XW + x] = count;
                    count += 1;
                }
            }
        }
    }
    // The data rows: w x_0 - w x_1 = YUV(1) - YUV(0) for each overlap pixel with m > 0.
    let mut data = Vec::new();
    for i in 0..oh {
        let r = OVERLAP.start + i;
        for x in 0..XW {
            // Insta360 uses the NCC mask only for the robust range: each valid overlap pixel gives a data row.
            if bad(r, x) {
                continue;
            }
            let (a, b) = (at(0, r, x), at(1, r, x));
            let d: [f64; 3] = std::array::from_fn(|k| a[k] - b[k]);
            let m = if (0..3).any(|k| d[k] < lo2[k] || d[k] > hi2[k]) {
                0.0
            } else if (0..3).all(|k| d[k] >= lo[k] && d[k] <= hi[k]) {
                1.0
            } else {
                (0..3)
                    .map(|k| (lo[k] - d[k]).max(d[k] - hi[k]).max(0.0))
                    .fold(0.0, f64::max)
            };
            if m > 0.0 {
                let w = (m - 1.0) * slope + 1.0;
                let (ya, yb) = (yuv(&a), yuv(&b));
                data.push((
                    id[0][r * XW + x],
                    id[1][r * XW + x],
                    w,
                    std::array::from_fn::<f64, 3, _>(|k| yb[k] - ya[k]),
                ));
            }
        }
    }
    // The smoothness rows: lambda (x_p - x_n) for each pixel and its right and lower neighbours of the same lens.
    let mut edges = Vec::new();
    for l in 0..2 {
        for r in LENS_ROWS[l].clone() {
            for x in 0..XW {
                let p = id[l][r * XW + x];
                if x + 1 < XW {
                    edges.push((p, id[l][r * XW + x + 1]));
                }
                if LENS_ROWS[l].contains(&(r + 1)) {
                    edges.push((p, id[l][(r + 1) * XW + x]));
                }
            }
        }
    }
    let mut diagonal = vec![0.0; count];
    for &(p, q, w, _) in &data {
        diagonal[p] += w * w;
        diagonal[q] += w * w;
    }
    for &(p, q) in &edges {
        diagonal[p] += LAMBDA * LAMBDA;
        diagonal[q] += LAMBDA * LAMBDA;
    }
    let apply_normal = |x: &[f64], out: &mut [f64]| {
        out.fill(0.0);
        for &(p, q, w, _) in &data {
            let r = w * (x[p] - x[q]);
            out[p] += w * r;
            out[q] -= w * r;
        }
        for &(p, q) in &edges {
            let r = LAMBDA * LAMBDA * (x[p] - x[q]);
            out[p] += r;
            out[q] -= r;
        }
    };
    let solution: [Vec<f64>; 3] = std::array::from_fn(|k| {
        let mut rhs = vec![0.0; count];
        for &(p, q, w, b) in &data {
            rhs[p] += w * b[k];
            rhs[q] -= w * b[k];
        }
        let start = history.solution.as_ref().map(|s| s[k].as_slice());
        // The system does not fix a common offset of the two lenses: Insta360 removes the mean of the solution.
        let mut x = conjugate_gradient(&apply_normal, &diagonal, &rhs, start, cg_iterations);
        let mean = x.iter().sum::<f64>() / count as f64;
        x.iter_mut().for_each(|v| *v -= mean);
        x
    });
    history.solution = Some(solution.clone());

    // The corrected colours (8 bits) of lens `l` at crop row `r` and extended column `x`. Outside the rows of the
    // lens, the colours do not change.
    let corrected = |l: usize, r: usize, x: usize| -> [f32; 3] {
        let original = at(l, r, x);
        if !LENS_ROWS[l].contains(&r) {
            return original.map(|c| c as f32);
        }
        let [y, u, v] = yuv(&original);
        let j = id[l][r * XW + x];
        let (y, u, v) = (
            y + solution[0][j],
            u + solution[1][j] - 128.0,
            v + solution[2][j] - 128.0,
        );
        // Rounded half to even (OpenCV `saturate_cast`).
        [y + 1.402 * v, y - 0.34414 * u - 0.71414 * v, y + 1.772 * u]
            .map(|c| c.round_ties_even().clamp(0.0, 255.0) as f32)
    };
    // FuseLeftAndRightSide: the 212 extended columns go back to 200. Near each end, the repeated column of the
    // other end is mixed in with a linear weight, and the result is cut to 8 bits.
    let fused = |l: usize, r: usize, c: usize| -> [f32; 3] {
        let own = corrected(l, r, c + EXTEND);
        let (other, f) = if c < EXTEND {
            (
                corrected(l, r, c + W + EXTEND),
                c as f32 / (2 * EXTEND) as f32 + 0.5,
            )
        } else if c >= W - EXTEND {
            let j = c - (W - EXTEND);
            (corrected(l, r, j), 1.0 - j as f32 / (2 * EXTEND) as f32)
        } else {
            return own;
        };
        std::array::from_fn(|k| (other[k] * (1.0 - f) + own[k] * f).trunc())
    };
    // The ratio maps on the seam sphere. Each lens keeps its rows on its side of the middle crop row (lens 0: rows
    // 41..50, lens 1: rows 50..60); on the other side, the map repeats its last row.
    let middle = CROP_ROWS / 2;
    let mut ratio = [vec![[1.0f64; 3]; H * W], vec![[1.0f64; 3]; H * W]];
    for (l, map) in ratio.iter_mut().enumerate() {
        for r in 0..CROP_ROWS {
            let source = match l {
                0 if r == 0 => continue,
                0 => r.min(middle - 1),
                _ => r.max(middle),
            };
            for c in 0..W {
                let (new, original) = (fused(l, source, c), at(l, source, c + EXTEND));
                map[(CROP0 + r) * W + c] = std::array::from_fn(|k| {
                    ((new[k] + 255.0) / (original[k] as f32 + 255.0)) as f64
                });
            }
        }
    }
    // A 3 x 11 box blur on rows 35..55 (lens 0) and 45..65 (lens 1): columns wrap, rows reflect (101).
    let blur_rows = [35..55, 45..65];
    for l in 0..2 {
        let rows = blur_rows[l].clone();
        let source: Vec<[f64; 3]> = ratio[l][rows.start * W..rows.end * W].to_vec();
        let reflect = |i: isize| crate::dis::reflect101(i, rows.len());
        for r in 0..rows.len() {
            for c in 0..W {
                let mut sum = [0.0; 3];
                for dr in -5..=5isize {
                    for dc in -1..=1isize {
                        let s = source[reflect(r as isize + dr) * W
                            + (c as isize + dc).rem_euclid(W as isize) as usize];
                        for k in 0..3 {
                            sum[k] += s[k];
                        }
                    }
                }
                ratio[l][(rows.start + r) * W + c] = sum.map(|v| v / 33.0);
            }
        }
    }
    // InverseRemap to the panorama: each panorama pixel samples the seam sphere (bilinear); outside the rows of a
    // lens (35..55, 45..65), the gain is 1. Insta360 calculates this table in f32: panorama row pr is at the polar
    // angle pr pi / H, and seam-sphere row 0 to H - 1 covers the polar angle 0 to pi.
    let valid_rows = [35.0..=55.0, 45.0..=65.0];
    let (pi, tau) = (std::f32::consts::PI, std::f32::consts::TAU);
    let gain: [Vec<[f32; 3]>; 2] = std::array::from_fn(|l| {
        let mut out = vec![[1.0f32; 3]; W * H];
        for pr in 0..H {
            for pc in 0..W {
                let (st, ct) = (pr as f32 * pi / H as f32).sin_cos();
                let (sp, cp) = (pc as f32 * tau / W as f32).sin_cos();
                let u = [st * cp, st * sp, ct];
                // Ry(-pi/2): back to the seam sphere.
                let v = [-u[2], u[1], u[0]];
                let row = v[2].clamp(-1.0, 1.0).acos() * (H - 1) as f32 / pi;
                if !valid_rows[l].contains(&row) {
                    continue;
                }
                let col =
                    ((-v[1]).atan2(v[0]).rem_euclid(tau) * W as f32 / tau).min((W - 1) as f32);
                let (r0, c0) = (row.floor() as usize, col.floor() as usize);
                let (fr, fc) = ((row - r0 as f32) as f64, (col - c0 as f32) as f64);
                let get = |r: usize, c: usize| ratio[l][r.min(H - 1) * W + c % W];
                let bgr: [f64; 3] = std::array::from_fn(|k| {
                    (get(r0, c0)[k] * (1.0 - fc) + get(r0, c0 + 1)[k] * fc) * (1.0 - fr)
                        + (get(r0 + 1, c0)[k] * (1.0 - fc) + get(r0 + 1, c0 + 1)[k] * fc) * fr
                });
                out[pr * W + pc] = bgr.map(|v| v as f32);
            }
        }
        out
    });
    FusionMaps { gain }
}

/// Full-range BT.601 (JPEG) Y, U, V of an [r, g, b] colour.
fn yuv(c: &[f64; 3]) -> [f64; 3] {
    let [r, g, b] = *c;
    [
        0.299 * r + 0.587 * g + 0.114 * b,
        -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0,
        0.5 * r - 0.418688 * g - 0.081312 * b + 128.0,
    ]
}

/// Eigen's `ConjugateGradient` with a diagonal preconditioner, from `start` (else x = 0): at most `iterations` steps,
/// or until the residual is less than `CG_TOLERANCE` times the right side.
fn conjugate_gradient(
    apply_matrix: &impl Fn(&[f64], &mut [f64]),
    diagonal: &[f64],
    rhs: &[f64],
    start: Option<&[f64]>,
    iterations: usize,
) -> Vec<f64> {
    let n = rhs.len();
    let mut x = match start {
        Some(start) if start.len() == n => start.to_vec(),
        _ => vec![0.0; n],
    };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(p, q)| p * q).sum::<f64>();
    let rhs_norm2 = dot(rhs, rhs);
    if rhs_norm2 == 0.0 {
        return vec![0.0; n];
    }
    let threshold = (CG_TOLERANCE * CG_TOLERANCE * rhs_norm2).max(f64::MIN_POSITIVE);
    let inverse: Vec<f64> = diagonal
        .iter()
        .map(|&d| if d != 0.0 { 1.0 / d } else { 1.0 })
        .collect();
    let mut residual = rhs.to_vec();
    if start.is_some() {
        let mut product = vec![0.0; n];
        apply_matrix(&x, &mut product);
        residual.iter_mut().zip(&product).for_each(|(r, p)| *r -= p);
    }
    if dot(&residual, &residual) < threshold {
        return x;
    }
    let mut p: Vec<f64> = residual.iter().zip(&inverse).map(|(r, i)| r * i).collect();
    let mut abs_new = dot(&residual, &p);
    let mut tmp = vec![0.0; n];
    for _ in 0..iterations {
        apply_matrix(&p, &mut tmp);
        let alpha = abs_new / dot(&p, &tmp);
        for i in 0..n {
            x[i] += alpha * p[i];
            residual[i] -= alpha * tmp[i];
        }
        if dot(&residual, &residual) < threshold {
            break;
        }
        let z: Vec<f64> = residual.iter().zip(&inverse).map(|(r, i)| r * i).collect();
        let abs_old = abs_new;
        abs_new = dot(&residual, &z);
        let beta = abs_new / abs_old;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_video_band_uses_aligned_corners() {
        // Band pixel (x, y) of 800 x 16 is at seam-sphere column x 199 / 799 and band row y 3 / 15, as the photo band.
        // With pixel centres, (400, 8) would be at (100.125, 1.625).
        let (sx, sy) = video_band_position(400, 8);
        assert!(
            (sx - 400.0 * 199.0 / 799.0).abs() < 1e-12 && (sy - 1.6).abs() < 1e-12,
            "({sx}, {sy})"
        );
        assert_eq!(video_band_position(0, 0), (0.0, 0.0));
        assert_eq!(video_band_position(799, 15), (199.0, 3.0));
    }

    #[test]
    fn the_band_map_is_an_opencv_remap_of_the_lens_map() {
        // OpenCV INTER_LINEAR with a float map rounds the position to 1/32 of a cell (values from OpenCV 4.7).
        let m = [
            [0.0, 0.0],
            [10.0, 1.0],
            [30.0, 2.0],
            [100.0, 3.0],
            [150.0, 4.0],
            [400.0, 5.0],
        ];
        for (x, y, want) in [
            (0.51, 0.0, [5.0, 0.5]),
            (1.4, 0.3, [91.07422, 2.34375]),
            (1.99, 0.99, [400.0, 5.0]),
            (2.5, 1.5, [400.0, 5.0]),
            (0.015, 0.0, [0.0, 0.0]),
        ] {
            assert_eq!(cv_remap(&m, 3, 2, x, y), want, "({x}, {y})");
        }
    }

    #[test]
    fn the_band_sampler_rounds_each_product_as_studio() {
        // Each row: round(p0 (1 - fx)) + round(p1 fx) = 6 + 11 and 16 + 22; then round(17 / 2) + round(38 / 2) = 27. A
        // float bilinear sample, or one rounding for each row, gives 28.
        let frame = [13u8, 22, 33, 44];
        let pixel = |x: usize, y: usize| [frame[y * 2 + x]; 3];
        assert_eq!(band_sample(&pixel, 2, 2, 0.5, 0.5), [27; 3]);
        // The last row and column clamp.
        assert_eq!(band_sample(&pixel, 2, 2, 1.0, 1.0), [44; 3]);
    }

    #[test]
    fn the_band_image_reaches_the_last_map_cell_and_skips_positions_outside() {
        // A 4 x 200 map that points to frame pixel (1, 0), except the last cell (pixel (0, 1)) and the first cell
        // (x = 0: no sample). A position must be above 0, thus y is 1e-6 and not 0.
        let (fw, fh) = (2usize, 2usize);
        let frame = [[10u8, 20, 30], [40, 50, 60], [70, 80, 90], [100, 110, 120]];
        let pixel = |x: usize, y: usize| frame[y * fw + x];
        let mut m4 = vec![[0.5f32, 1e-6]; BAND.len() * W];
        m4[BAND.len() * W - 1] = [0.0 + 1e-6, 0.5];
        m4[0] = [0.0, 0.0];
        let band = band_image(&m4, &pixel, fw, fh);
        let (bw, bh) = BAND_SAMPLES;
        assert_eq!(band[bh * bw - 1], frame[2]);
        assert_eq!(band[0], [0, 0, 0]);
        assert_eq!(band[bw / 2], frame[1]);
        // Aligned corners: band pixel 400 is at map position 400 x 199 / 799 = 99.6, between frame columns 99 (0)
        // and 100 (255). With pixel centres (400 / 4 = 100) it would be at column 100.
        let edge = |x: usize, _: usize| if x >= 100 { [255u8; 3] } else { [0; 3] };
        let m4: Vec<[f32; 2]> = (0..BAND.len() * W)
            .map(|k| [(k % W) as f32 / 200.0, 1e-6])
            .collect();
        let v = band_image(&m4, &edge, 200, 2)[400][0];
        assert!(0 < v && v < 255, "{v}");
    }

    /// A textured band: the same scene in both lenses, lens 1 with a colour change.
    fn bands(change: impl Fn([u8; 3]) -> [u8; 3]) -> [Vec<[u8; 3]>; 2] {
        let scene: Vec<[u8; 3]> = (0..BAND.len() * W)
            .map(|i| {
                let (r, c) = (i / W, i % W);
                let v = 100.0
                    + 60.0 * ((c as f64 * 0.7).sin() + (r as f64 * 1.3 + c as f64 * 0.2).cos());
                [v as u8, (v * 0.8) as u8, (v * 0.6) as u8]
            })
            .collect();
        let other = scene.iter().map(|&p| change(p)).collect();
        [scene, other]
    }

    #[test]
    fn the_same_colours_need_no_correction() {
        let maps = mgp(
            &bands(|p| p),
            &vec![false; BAND.len() * W],
            &mut FusionHistory::default(),
        );
        for gain in &maps.gain {
            assert!(gain.iter().flatten().all(|g| (g - 1.0).abs() < 1e-6));
        }
    }

    #[test]
    fn a_darker_lens_gets_lighter_and_the_other_darker_at_the_seam() {
        let maps = mgp(
            &bands(|p| p.map(|v| v.saturating_sub(12))),
            &vec![false; BAND.len() * W],
            &mut FusionHistory::default(),
        );
        // At the seam (panorama column 50 is on the seam at the equator row 49 of lens 0 / 1).
        let seam = |l: usize| maps.gain[l][49 * W + 50];
        assert!(seam(0).iter().all(|&g| g < 1.0), "{:?}", seam(0));
        assert!(seam(1).iter().all(|&g| g > 1.0), "{:?}", seam(1));
        // Far from the seam, no change.
        assert_eq!(maps.gain[0][49 * W], [1.0; 3]);
    }

    #[test]
    fn a_flat_seam_with_an_offset_gets_an_equal_correction_on_each_lens() {
        // No texture: the correlation with the mean subtraction is 0 here, Insta360's correlation is 1.
        let flat = |v: u8| vec![[v, v, v]; BAND.len() * W];
        let maps = mgp(
            &[flat(60), flat(48)],
            &vec![false; BAND.len() * W],
            &mut FusionHistory::default(),
        );
        // The change of the level at the seam: c' - c = (c + 255) (gain - 1).
        let seam = |l: usize, c: f64| (c + 255.0) * (maps.gain[l][49 * W + 50][1] as f64 - 1.0);
        let (d0, d1) = (seam(0, 60.0), seam(1, 48.0));
        assert!(d0 < -2.0 && d1 > 2.0, "{d0} {d1}");
        // The mean of the solution is removed: the two lenses move by approximately the same amount.
        assert!((d0 + d1).abs() < 0.2 * d1, "{d0} {d1}");
    }

    #[test]
    fn a_lens_keeps_its_correction_up_to_the_end_of_its_seam_rows() {
        let flat = |v: u8| vec![[v, v, v]; BAND.len() * W];
        let maps = mgp(
            &[flat(60), flat(48)],
            &vec![false; BAND.len() * W],
            &mut FusionHistory::default(),
        );
        // Lens 0 has rows 41..50 of the seam sphere, and it repeats row 49 down to row 59. Thus at row 54 (near the
        // end of the 3 x 11 blur), its correction is still nearly the correction at row 45.
        let gain =
            |row: f64| maps.gains_at(&camera_from_pano(&seam_direction(row, 100.0)))[0][1] - 1.0;
        let (g45, g54) = (gain(45.0), gain(54.0));
        assert!(g45 < -0.01 && g54 < 0.9 * g45, "{g45} {g54}");
    }

    #[test]
    fn invalid_band_positions_give_no_correction() {
        let maps = mgp(
            &bands(|p| p.map(|v| v.saturating_sub(12))),
            &vec![true; BAND.len() * W],
            &mut FusionHistory::default(),
        );
        assert_eq!(maps, FusionMaps::identity());
    }

    #[test]
    fn a_video_frame_starts_from_the_solution_of_the_frame_before() {
        let band = bands(|p| p.map(|v| v.saturating_sub(12)));
        let invalid = vec![false; BAND.len() * W];
        let mut history = FusionHistory::default();
        let first = mgp(&band, &invalid, &mut history);
        assert!(history.solution.is_some() && history.threshold.is_some());
        // With the solution as the start, the few steps of the next frame keep it.
        let second = mgp(&band, &invalid, &mut history);
        let at = |m: &FusionMaps| m.gain[0][49 * W + 50][1];
        assert!(
            (at(&first) - at(&second)).abs() < 1e-3,
            "{} {}",
            at(&first),
            at(&second)
        );
        // A start that is the solution of the system is not changed.
        let m = |x: &[f64], out: &mut [f64]| {
            out[0] = 4.0 * x[0] + x[1];
            out[1] = x[0] + 3.0 * x[1];
        };
        let x = conjugate_gradient(
            &m,
            &[4.0, 3.0],
            &[1.0, 2.0],
            Some(&[1.0 / 11.0, 7.0 / 11.0]),
            1,
        );
        assert!(
            (x[0] - 1.0 / 11.0).abs() < 1e-12 && (x[1] - 7.0 / 11.0).abs() < 1e-12,
            "{x:?}"
        );
    }

    #[test]
    fn the_conjugate_gradient_solves_a_small_system() {
        // [[4, 1], [1, 3]] x = [1, 2] -> x = [1/11, 7/11].
        let m = |x: &[f64], out: &mut [f64]| {
            out[0] = 4.0 * x[0] + x[1];
            out[1] = x[0] + 3.0 * x[1];
        };
        let x = conjugate_gradient(&m, &[4.0, 3.0], &[1.0, 2.0], None, 10);
        assert!(
            (x[0] - 1.0 / 11.0).abs() < 1e-9 && (x[1] - 7.0 / 11.0).abs() < 1e-9,
            "{x:?}"
        );
    }
}
