//! This module makes the seam flow of the Insta360 Studio photo export (`SeamlessBlender`, DIS mode 5). Studio finds
//! the parallax between the two lenses at the seam with an optical flow. Then it moves the sample positions of each
//! lens in the band of 82 to 98 degrees from the axis of lens 0, so that the two images agree at the seam.
//!
//! - Two grey strips of 60 x 1080 pixels (one for each lens) show the same directions along the seam circle. The
//!   rows go from -200 to +200 degrees on the circle (0 is the zenith, +-180 is the nadir). The columns go across the
//!   seam, and column 0 is on the lens 0 side.
//! - A mask gives the strip pixels that both lenses see (`calcLineImageMask`).
//! - The DIS flow with the FDS changes (see `dis`) goes from lens 0 to lens 1 (L2R) and from lens 1 to lens 0 (R2L),
//!   three runs each.
//! - Near the nadir, the flow of a row and the flow of its duplicate row (360 degrees away) are cross-faded
//!   (`blendFlow`).
//! - On the 200 x 100 map of each lens, a map pixel in the band moves by (1 - a) of the flow, with `a` the flow weight
//!   of that lens. Thus, the two lenses meet at the centre of the band. Studio renders from the 200 x 100 maps. Here,
//!   the change of each map pixel is interpolated and added to the exact position of each output pixel.

use crate::blend::{
    bilinear, camera_from_pano, grid_direction, grid_position, pano_from_camera, H as GRID_H,
    W as GRID_W,
};
use crate::dis::{dis, reflect101 as reflect, Fds, Params, Plane};
use crate::lens::LensModel;
use crate::math::*;
use std::f64::consts::TAU;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

const COLS: usize = 60;
const ROWS: usize = 1080;
/// The angle of one strip row (degrees). The strip has 400 degrees on 1080 rows.
const DELTA_DEG: f64 = 400.0 / 1079.0;
/// The geometry of the map update (`updateMap`). The strips, the masks and the flows have `COLS` columns in each
/// geometry. The belt of the map update has `extra` more columns on each side, with the same angle for each column.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Geometry {
    extra: usize,
    /// The flow weight of lens 0 is 1 to `band.0` degrees from the axis of lens 0 and 0 from `band.1` degrees.
    band: (f64, f64),
    /// A belt column outside these flow columns takes the flow of the nearest of them (`extendFlow`).
    flow_cols: (f64, f64),
    /// The seam flow is 0 at more than this angle (degrees) from the seam circle: the band edge plus one map cell
    /// (less than 3 degrees), rounded up.
    reach: f64,
}

impl Geometry {
    /// The geometry of a photo, and of a video with the DIS flow.
    pub(crate) const DIS: Geometry = Geometry {
        extra: 0,
        band: (82.0, 98.0),
        flow_cols: (0.0, (COLS - 1) as f64),
        reach: 12.0,
    };
    /// The geometry of a Studio video with the neural flow ("expand flow work region"): a belt of 120 columns and
    /// a band of 32 degrees.
    #[cfg(feature = "seam-model")]
    pub(crate) const EXPANDED: Geometry = Geometry {
        extra: 30,
        band: (74.0, 106.0),
        flow_cols: (18.0, 41.0),
        reach: 20.0,
    };

    /// The columns of the belt.
    fn cols(&self) -> usize {
        COLS + 2 * self.extra
    }
}
/// The flow limits (x, y) in strip pixels: L2R and R2L (`FDSFlow` limits of camera type 0x16).
const L2R_LIMITS: [(f32, f32); 2] = [(-60.0, 4.0), (-2.0, 2.0)];
const R2L_LIMITS: [(f32, f32); 2] = [(-4.0, 60.0), (-2.0, 2.0)];
/// The seam mix (`Flows::mix`): the DIS u (strip pixels) where the share of the DIS flow starts to increase from 0,
/// and where it is 1. With the lens guard of the X5, an object at approximately 1.2 m moves 3 strip pixels, and an
/// object at approximately 0.75 m moves 5 strip pixels.
#[cfg(feature = "seam-model")]
const MIX_FROM: f32 = 3.0;
#[cfg(feature = "seam-model")]
const MIX_TO: f32 = 5.0;
/// `erodeBeltMasksUsingFovTable`: the usable field of view (degrees from the lens axis) as a function of the angle
/// from straight down in the lens image (degrees), for each lens of the X5.
const BELT: [&[(f64, f64)]; 2] = [
    &[(0.0, 92.5), (11.0, 92.5), (47.0, 100.0)],
    &[
        (0.0, 92.5),
        (10.0, 92.5),
        (18.0, 94.5),
        (24.0, 96.0),
        (28.0, 97.5),
        (42.0, 100.0),
    ],
];
/// The strip rows that the belt tables erode: the parts near the nadir (fractions of the rows).
const BELT_ROWS: [(f64, f64); 2] = [(0.0, 0.2), (0.8, 1.0)];
/// With the lens guard, Studio keeps the columns of 13 degrees across the seam in the mask of lens 0.
const GUARD_KEEP_DEG: f64 = 13.0;
/// With the lens guard and the neural flow, it keeps the columns of 10 degrees.
#[cfg(feature = "seam-model")]
const MODEL_GUARD_KEEP_DEG: f32 = 10.0;

/// The DIS parameters of the Studio `FDSFlow` (read from the flow object of a photo export).
fn dis_params() -> Params {
    Params {
        finest_scale: 1,
        max_coarsest_scale: 2,
        patch_size: 8,
        patch_stride: 3,
        grad_descent_iter: 12,
        variational_refinement_iter: 5,
        stripes: 8,
        ..Params::default()
    }
}

/// Studio runs FDSFlow 3 times on a pair of strips, each run from the flow of the run before. The first run starts
/// from a zero flow.
fn fds_runs(p: &Params, i0: &Plane<u8>, i1: &Plane<u8>, fds: &Fds) -> (Plane<f32>, Plane<f32>) {
    let mut f = (Plane::new(i0.w, i0.h), Plane::new(i0.w, i0.h));
    for _ in 0..3 {
        f = dis(p, i0, i1, Some(&f), Some(fds));
    }
    f
}

/// The strip pixels per radian across the seam (the same scale as along the seam).
fn radius_px() -> f64 {
    360.0 / DELTA_DEG / TAU
}

/// The camera-frame direction of strip position (u, r).
fn strip_direction(u: f64, r: f64) -> Vec3 {
    let theta = (-200.0 + r * DELTA_DEG).to_radians();
    let t = ((COLS - 1) as f64 / 2.0 - u) / radius_px();
    camera_from_pano(&normalize(&[t, -theta.sin(), theta.cos()]))
}

/// The strip position (u, r) of a camera-frame direction (`sph2strip`). The angle on the circle is in -180..180
/// degrees.
fn strip_position(d: &Vec3) -> (f64, f64) {
    let p = pano_from_camera(d);
    let n = p[1].hypot(p[2]);
    let mut theta = (-p[1]).atan2(p[2]).to_degrees();
    if theta >= 180.0 {
        theta -= 360.0;
    }
    (
        (COLS - 1) as f64 / 2.0 - radius_px() * p[0] / n,
        (theta + 200.0) / DELTA_DEG,
    )
}

/// The flow weight of lens 0 for a camera-frame direction.
fn flow_weight0(d: &Vec3, band: (f64, f64)) -> f64 {
    let phi0 = (-d[2] / norm(d)).clamp(-1.0, 1.0).acos().to_degrees();
    (1.0 - (phi0 - band.0) / (band.1 - band.0)).clamp(0.0, 1.0)
}

/// Bilinear sample of a strip plane at (u, r), clamped to the strip.
fn strip_bilinear(f: &Plane<f32>, u: f64, r: f64) -> f64 {
    f64::from(bilinear(&f.data, COLS, ROWS, u, r, false))
}

/// The lens position of each belt pixel for one lens, if the lens sees it, and if the lens map of Studio has a
/// position for it.
struct StripMap {
    pos: Vec<(f64, f64)>,
    visible: Vec<bool>,
    mapped: Vec<bool>,
}

/// The strip maps of the two lenses, for a belt with `extra` more columns on each side of the strip.
fn strip_maps(model: &LensModel, extra: usize) -> [StripMap; 2] {
    let unlevel = transpose(&model.level);
    let cols = COLS + 2 * extra;
    let samples: Vec<_> = (0..cols * ROWS)
        .map(|k| {
            let d = strip_direction((k % cols) as f64 - extra as f64, (k / cols) as f64);
            model.ray(&apply(&unlevel, &d))
        })
        .collect();
    std::array::from_fn(|l| StripMap {
        pos: samples.iter().map(|s| (s.u[l], s.v[l])).collect(),
        visible: samples.iter().map(|s| s.phi[l] <= model.half_fov).collect(),
        mapped: samples.iter().map(|s| s.phi[l] <= TABLE_MAX_PHI).collect(),
    })
}

/// Studio renders each strip at 3 times the strip size (180 x 3240), then reduces it with INTER_AREA.
const RENDER_COLS: usize = 3 * COLS;
const RENDER_ROWS: usize = 3 * ROWS;
/// The grid table of Studio has no position (-1) for a node more than this angle (degrees) from the lens axis
/// (measured on an X5 export).
const TABLE_MAX_PHI: f64 = 114.63;

/// The seam strips of one lens model: the strip maps, the frame position of each render pixel and
/// the mask. They do not change from frame to frame, thus a video makes them one time.
pub(crate) struct Strips {
    maps: [StripMap; 2],
    /// The grid table and the strip map of each lens (frame / frame size), see `grid_table` and `strip_map`.
    table: [Vec<[f32; 2]>; 2],
    strip_map: [Vec<[f32; 2]>; 2],
    /// For each lens, the frame position (pixels) of each render pixel.
    render: [Vec<(f32, f32)>; 2],
    mask: Plane<u8>,
    size: f64,
    geometry: Geometry,
    /// The masks of the neural flow, made at the first flow of a seam model.
    #[cfg(feature = "seam-model")]
    model_masks: std::sync::OnceLock<ModelMasks>,
}

/// The mask of each lens for the neural flow at the size of the network input, and the flow limit of each row of
/// the network flow (see `seam_model::max_flow`).
#[cfg(feature = "seam-model")]
struct ModelMasks {
    masks: [Vec<u8>; 2],
    max: Vec<f32>,
}

/// Studio (`calcLineImage`): for each lens, the frame position of each node of the 200 x 100 grid, normalized to
/// the frame (x / width, y / height), or -1 more than `TABLE_MAX_PHI` from the lens axis. Its lens positions are ours
/// times size / (size - 1).
pub(crate) fn grid_table(model: &LensModel, size: f64) -> [Vec<[f32; 2]>; 2] {
    let unlevel = transpose(&model.level);
    let k = size / (size - 1.0);
    let mut table: [Vec<[f32; 2]>; 2] = std::array::from_fn(|_| vec![[-1.0; 2]; GRID_W * GRID_H]);
    for node in 0..GRID_W * GRID_H {
        let d = camera_from_pano(&grid_direction(node / GRID_W, node % GRID_W));
        let s = model.ray(&apply(&unlevel, &d));
        for (l, t) in table.iter_mut().enumerate() {
            if s.phi[l] <= TABLE_MAX_PHI {
                t[node] = [
                    ((s.u[l] * k + l as f64 * size) / (2.0 * size)) as f32,
                    (s.v[l] * k / size) as f32,
                ];
            }
        }
    }
    table
}

/// The strip map of each lens: the grid table at the grid position of each strip pixel.
fn strip_map(table: &[Vec<[f32; 2]>; 2]) -> [Vec<[f32; 2]>; 2] {
    std::array::from_fn(|l| {
        let planes: [Vec<f32>; 2] =
            std::array::from_fn(|ch| table[l].iter().map(|t| t[ch]).collect());
        (0..COLS * ROWS)
            .map(|k| {
                let (r, c) = grid_position(&strip_direction((k % COLS) as f64, (k / COLS) as f64));
                planes
                    .each_ref()
                    .map(|p| bilinear(p, GRID_W, GRID_H, c, r, true))
            })
            .collect()
    })
}

/// The clamped position, the cell and the four weights of a Studio bilinear sample (float, as Studio calculates
/// them): (x0, y0, x1, y1, [w00, w10, w01, w11]).
pub(crate) fn studio_cell(
    x: f32,
    y: f32,
    w: usize,
    h: usize,
) -> (usize, usize, usize, usize, [f32; 4]) {
    let x = x.min((w - 1) as f32).max(0.0);
    let y = y.min((h - 1) as f32).max(0.0);
    let (x0, y0) = (x as usize, y as usize);
    let ax = (1.0 - x) + x0 as f32;
    let ay = (1.0 - y) + y0 as f32;
    let w00 = ay * ax;
    (
        x0,
        y0,
        (x0 + 1).min(w - 1),
        (y0 + 1).min(h - 1),
        [w00, ay - w00, ax - w00, ((1.0 - ax) - ay) + w00],
    )
}

/// The Studio bilinear sample (`studio_cell`) of a 2-channel float map of `w` x `h` at (x, y).
pub(crate) fn studio_lerp(m: &[[f32; 2]], w: usize, h: usize, x: f32, y: f32) -> [f32; 2] {
    let (x0, y0, x1, y1, wt) = studio_cell(x, y, w, h);
    let at = |x: usize, y: usize, ch: usize| m[y * w + x][ch];
    [0, 1].map(|ch| {
        at(x1, y0, ch) * wt[1]
            + at(x0, y0, ch) * wt[0]
            + at(x0, y1, ch) * wt[2]
            + at(x1, y1, ch) * wt[3]
    })
}

/// The Studio sample of the grey frame (`fw` x `fh` pixels) at frame position (x, y): bilinear, truncated to 8 bits.
/// A position left of or above the frame gives 0.
fn render_sample(pixel: &impl Fn(usize, usize) -> u8, fw: usize, fh: usize, x: f32, y: f32) -> u8 {
    if x < 0.0 || y < 0.0 {
        return 0;
    }
    let (x0, y0, x1, y1, w) = studio_cell(x, y, fw, fh);
    let p = |x, y| f32::from(pixel(x, y));
    (p(x1, y0) * w[1] + p(x0, y0) * w[0] + p(x0, y1) * w[2] + p(x1, y1) * w[3]) as u8
}

/// OpenCV INTER_AREA from the render to the strip: the rounded mean of each 3 x 3 block.
fn reduce_area(render: &[u8]) -> Plane<u8> {
    let data = (0..COLS * ROWS)
        .map(|k| {
            let (c, r) = (k % COLS, k / COLS);
            let sum: u32 = (0..9)
                .map(|n| u32::from(render[(3 * r + n / 3) * RENDER_COLS + 3 * c + n % 3]))
                .sum();
            ((sum + 4) / 9) as u8
        })
        .collect();
    Plane {
        w: COLS,
        h: ROWS,
        data,
    }
}

/// OpenCV `GaussianBlur` (5 x 5, sigma 0.8) of an 8-bit plane, bit exact: the fixed-point kernel on the rows (8
/// fraction bits), then on the columns (16 fraction bits), with BORDER_REFLECT_101.
fn blur_u8(p: &Plane<u8>) -> Plane<u8> {
    const K: [u32; 5] = [6, 58, 128, 58, 6];
    let rows: Vec<u32> = (0..p.w * p.h)
        .map(|k| {
            let (x, y) = ((k % p.w) as isize, k / p.w);
            (0..5)
                .map(|i| K[i] * u32::from(p.data[y * p.w + reflect(x + i as isize - 2, p.w)]))
                .sum()
        })
        .collect();
    let data = (0..p.w * p.h)
        .map(|k| {
            let (x, y) = (k % p.w, (k / p.w) as isize);
            let v: u32 = (0..5)
                .map(|i| K[i] * rows[reflect(y + i as isize - 2, p.h) * p.w + x])
                .sum();
            ((v + (1 << 15)) >> 16).min(255) as u8
        })
        .collect();
    Plane {
        w: p.w,
        h: p.h,
        data,
    }
}

/// The two flows of one photo or video frame: L2R (lens 0 to lens 1) and R2L, in strip pixels (x, y).
#[derive(Debug, Clone)]
pub(crate) struct Flows {
    l2r: (Plane<f32>, Plane<f32>),
    r2l: (Plane<f32>, Plane<f32>),
}

impl Strips {
    /// The strips of a model with lens images of `size` pixels, for a map update with `geometry`. `None` for a
    /// model without the Studio blend.
    pub(crate) fn new(model: &LensModel, size: f64, geometry: Geometry) -> Option<Self> {
        let guard = model.blend.as_ref()?.guard;
        let maps = strip_maps(model, geometry.extra);
        let table = grid_table(model, size);
        let strip_map = strip_map(&table);
        // Render pixel (i, j) is at strip position (i / 3, j / 3) in the strip map.
        let (fw, fh) = ((2.0 * size) as f32, size as f32);
        let render = strip_map.each_ref().map(|m| {
            (0..RENDER_COLS * RENDER_ROWS)
                .map(|k| {
                    let third = COLS as f32 / RENDER_COLS as f32;
                    let (x, y) = (
                        (k % RENDER_COLS) as f32 * third,
                        (k / RENDER_COLS) as f32 * third,
                    );
                    let pos = studio_lerp(m, COLS, ROWS, x, y);
                    (fw * pos[0], fh * pos[1])
                })
                .collect()
        });
        let mask = line_mask(
            model,
            &maps,
            geometry.extra,
            &strip_map,
            &table,
            size,
            guard,
        );
        Some(Strips {
            maps,
            table,
            strip_map,
            render,
            mask,
            size,
            geometry,
            #[cfg(feature = "seam-model")]
            model_masks: std::sync::OnceLock::new(),
        })
    }

    #[cfg(all(test, feature = "seam-model"))]
    pub(crate) fn geometry(&self) -> Geometry {
        self.geometry
    }

    /// The strips of the two lenses of one image at 3 times the strip size (`RENDER_COLS` x `RENDER_ROWS`), the
    /// input of [`Strips::flows`] and `Strips::model_flows`. `grey(x, y)` gives the grey value of frame pixel
    /// (x, y): the frame is the two lens images side by side (2 size x size pixels).
    pub(crate) fn render(&self, grey: impl Fn(usize, usize) -> u8 + Sync) -> [Vec<u8>; 2] {
        let (fw, fh) = (2 * self.size as usize, self.size as usize);
        let pixel = |&(x, y): &(f32, f32)| render_sample(&grey, fw, fh, x, y);
        #[cfg(feature = "parallel")]
        return [0, 1].map(|l| self.render[l].par_iter().map(pixel).collect());
        #[cfg(not(feature = "parallel"))]
        return [0, 1].map(|l| self.render[l].iter().map(pixel).collect());
    }

    /// The DIS flows of one image from its strips ([`Strips::render`]).
    pub(crate) fn flows(&self, render: &[Vec<u8>; 2]) -> Flows {
        let strips = [0, 1].map(|l| blur_u8(&reduce_area(&render[l])));
        let params = dis_params();
        let run = |i0: &Plane<u8>, i1: &Plane<u8>, limits| {
            let fds = Fds {
                mask0: self.mask.clone(),
                mask1: self.mask.clone(),
                limits,
            };
            fds_runs(&params, i0, i1, &fds)
        };
        let l2r = || run(&strips[0], &strips[1], L2R_LIMITS);
        let r2l = || run(&strips[1], &strips[0], R2L_LIMITS);
        #[cfg(feature = "parallel")]
        let (l2r, r2l) = rayon::join(l2r, r2l);
        #[cfg(not(feature = "parallel"))]
        let (l2r, r2l) = (l2r(), r2l());
        Flows { l2r, r2l }
    }

    /// The masks of the neural flow at the strip size (see `model_masks`). `model` is the lens model of these strips.
    #[cfg(feature = "seam-model")]
    fn belt_masks(&self, model: &LensModel) -> [Vec<u8>; 2] {
        model_masks(
            model,
            &self.maps,
            self.geometry.extra,
            &self.strip_map,
            &self.table,
            self.size,
        )
    }

    /// The masks of the neural flow at the size of the network input, and the flow limits.
    #[cfg(feature = "seam-model")]
    fn ai(&self, model: &LensModel) -> &ModelMasks {
        use crate::seam_model::*;
        self.model_masks.get_or_init(|| {
            let masks = self
                .belt_masks(model)
                .map(|m| resize_linear_u8(&m, COLS, ROWS, AI_W, AI_H));
            let max = max_flow([&masks[0], &masks[1]]);
            ModelMasks { masks, max }
        })
    }

    /// The strip of one lens at the size of the network input, from its render.
    /// Studio reduces the render directly to this size, without a blur.
    #[cfg(feature = "seam-model")]
    fn ai_strip(render: &[u8]) -> Vec<u8> {
        use crate::seam_model::*;
        resize_area(render, RENDER_COLS, RENDER_ROWS, AI_W, AI_H)
    }

    /// The flows of one video frame from the network `net` and the strips of the frame ([`Strips::render`]), with
    /// the steps of Studio around it (see `seam_model`). `model` is the lens model of these strips. An error if the
    /// network fails.
    #[cfg(feature = "seam-model")]
    pub(crate) fn model_flows(
        &self,
        net: &crate::seam_model::SeamModel,
        model: &LensModel,
        render: &[Vec<u8>; 2],
    ) -> crate::error::Result<Flows> {
        use crate::seam_model::*;
        let ai = self.ai(model);
        let masks = [&ai.masks[0][..], &ai.masks[1][..]];
        let strips = [0, 1].map(|l| Self::ai_strip(&render[l]));
        let [mut a, mut b] = net.run([&strips[0], &strips[1]], masks)?;
        process(&mut a, &mut b, masks, &ai.max);
        let plane = |raw: &[f32]| Plane {
            w: COLS,
            h: ROWS,
            data: resize_linear(raw, RAW_W, RAW_H, COLS, ROWS),
        };
        Ok(Flows {
            l2r: (plane(&a.0), plane(&a.1)),
            r2l: (plane(&b.0), plane(&b.1)),
        })
    }

    /// For the training of a seam model: the render of each lens (`RENDER_COLS` x `RENDER_ROWS`) and the strip
    /// that a network gets from it. They do not depend on the geometry of the strips.
    #[cfg(feature = "seam-dump")]
    pub(crate) fn dump(&self, grey: impl Fn(usize, usize) -> u8 + Sync) -> [(Vec<u8>, Vec<u8>); 2] {
        self.render(grey).map(|render| {
            let strip = Self::ai_strip(&render);
            (render, strip)
        })
    }

    /// For the training of a seam model: the masks that a network gets, and their source at the strip size. They
    /// do not depend on the geometry of the strips.
    #[cfg(feature = "seam-dump")]
    pub(crate) fn dump_masks(&self, model: &LensModel) -> ([Vec<u8>; 2], [Vec<u8>; 2]) {
        (self.ai(model).masks.clone(), self.belt_masks(model))
    }
}

impl Flows {
    /// The planes in the order L2R x, L2R y, R2L x, R2L y, each `COLS` x `ROWS`.
    #[cfg(feature = "seam-dump")]
    pub(crate) fn planes(&self) -> [&[f32]; 4] {
        [&self.l2r.0, &self.l2r.1, &self.r2l.0, &self.r2l.1].map(|p| &p.data[..])
    }

    /// The mean of the flows of several frames (Insta360 uses the frames t - 2 to t + 2 for frame t).
    pub(crate) fn mean(all: &[&Flows]) -> Flows {
        let mean = |pick: fn(&Flows) -> &Plane<f32>| Plane {
            w: COLS,
            h: ROWS,
            data: (0..COLS * ROWS)
                .map(|k| all.iter().map(|f| pick(f).data[k]).sum::<f32>() / all.len() as f32)
                .collect(),
        };
        Flows {
            l2r: (mean(|f| &f.l2r.0), mean(|f| &f.l2r.1)),
            r2l: (mean(|f| &f.r2l.0), mean(|f| &f.r2l.1)),
        }
    }

    /// The seam mix: the DIS flow `dis` where it moves far across the seam (a near object), the network flow `net`
    /// where it does not. For each strip pixel and direction, the share of DIS goes from 0 at `MIX_FROM` to 1 at
    /// `MIX_TO` pixels of DIS u.
    #[cfg(feature = "seam-model")]
    pub(crate) fn mix(dis: &Flows, net: &Flows) -> Flows {
        let direction = |d: &(Plane<f32>, Plane<f32>), n: &(Plane<f32>, Plane<f32>)| {
            let share: Vec<f32> =
                d.0.data
                    .iter()
                    .map(|u| ((u.abs() - MIX_FROM) / (MIX_TO - MIX_FROM)).clamp(0.0, 1.0))
                    .collect();
            let blend = |dp: &Plane<f32>, np: &Plane<f32>| Plane {
                w: dp.w,
                h: dp.h,
                data: (dp.data.iter().zip(&np.data).zip(&share))
                    .map(|((a, b), w)| w * a + (1.0 - w) * b)
                    .collect(),
            };
            (blend(&d.0, &n.0), blend(&d.1, &n.1))
        };
        Flows {
            l2r: direction(&dis.l2r, &net.l2r),
            r2l: direction(&dis.r2l, &net.r2l),
        }
    }
}

/// The change of the sample position in each lens, on the 200 x 100 map of the camera-frame panorama.
#[derive(Debug, Clone)]
pub struct SeamFlow {
    du: [Vec<f32>; 2],
    dv: [Vec<f32>; 2],
    /// Studio's lens maps (`updateMap`): the grid table, with the strip map at the flowed position for a map pixel
    /// in the band (frame / frame size). The colour fusion samples its band images with them.
    lens: [Vec<[f32; 2]>; 2],
    /// The sine of the angle from the seam circle where the flow stops (`Geometry::reach`).
    reach: f64,
}

impl SeamFlow {
    /// Makes the seam flow of a photo with lens images of `size` pixels. `grey(x, y)` gives the grey value of frame
    /// pixel (x, y), with the two lens images side by side. `None` for a model without the Studio blend.
    pub fn new(
        model: &LensModel,
        size: f64,
        grey: impl Fn(usize, usize) -> u8 + Sync,
    ) -> Option<Self> {
        let strips = Strips::new(model, size, Geometry::DIS)?;
        Some(Self::from_flows(
            model,
            &strips,
            &strips.flows(&strips.render(grey)),
        ))
    }

    /// The seam flow of `flows` (of one frame, or a mean of frames).
    pub(crate) fn from_flows(model: &LensModel, strips: &Strips, flows: &Flows) -> Self {
        let (mut l2r, mut r2l) = (flows.l2r.clone(), flows.r2l.clone());
        for f in [&mut l2r, &mut r2l] {
            nadir_fade(&mut f.0);
            nadir_fade(&mut f.1);
        }
        Self::update(model, strips, [&r2l, &l2r])
    }

    /// `updateMap`: the change of the position of each map pixel in the band. Lens 0 uses R2L, lens 1 uses L2R.
    fn update(model: &LensModel, strips: &Strips, flows: [&(Plane<f32>, Plane<f32>); 2]) -> Self {
        let (maps, size, g) = (&strips.maps, strips.size, strips.geometry);
        let cols = g.cols();
        let unlevel = transpose(&model.level);
        let mut du: [Vec<f32>; 2] = std::array::from_fn(|_| vec![0.0; GRID_W * GRID_H]);
        let mut dv = du.clone();
        let mut lens = strips.table.clone();
        let (umax, rmax) = ((cols - 1) as f64, (ROWS - 1) as f64);
        for k in 0..GRID_W * GRID_H {
            let d = camera_from_pano(&grid_direction(k / GRID_W, k % GRID_W));
            let a0 = flow_weight0(&d, g.band);
            if !(0.0 < a0 && a0 < 1.0) {
                continue;
            }
            let exact = model.ray(&apply(&unlevel, &d));
            // (u, r) is the position in the belt. The flow of a belt column is the flow of the nearest flow column.
            let (u, r) = strip_position(&d);
            let (u, r) = ((u + g.extra as f64).clamp(0.0, umax), r.clamp(0.0, rmax));
            let flow_u = (u - g.extra as f64).clamp(g.flow_cols.0, g.flow_cols.1);
            for l in 0..2 {
                let a = if l == 0 { a0 } else { 1.0 - a0 };
                let (fx, fy) = flows[l];
                let q = (
                    (u + (1.0 - a) * strip_bilinear(fx, flow_u, r)).clamp(0.0, umax),
                    (r + (1.0 - a) * strip_bilinear(fy, flow_u, r)).clamp(0.0, rmax),
                );
                // Studio keeps the map pixel if a belt neighbour of q, or the new position, is not valid. Its line map
                // has no angle limit of its own: a neighbour is valid up to the limit of the lens map.
                let (u0, r0) = (q.0.floor() as usize, q.1.floor() as usize);
                let (u1, r1) = ((u0 + 1).min(cols - 1), (r0 + 1).min(ROWS - 1));
                let map = &maps[l];
                if [(u0, r0), (u1, r0), (u0, r1), (u1, r1)]
                    .iter()
                    .any(|&(x, y)| !map.mapped[y * cols + x])
                {
                    continue;
                }
                let (fu, fr) = (q.0 - u0 as f64, q.1 - r0 as f64);
                let at = |x: usize, y: usize| map.pos[y * cols + x];
                let lerp = |a: (f64, f64), b: (f64, f64), t: f64| {
                    (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
                };
                let m = lerp(
                    lerp(at(u0, r0), at(u1, r0), fu),
                    lerp(at(u0, r1), at(u1, r1), fu),
                    fr,
                );
                if (m.0 + l as f64 * size) / (2.0 * size) <= 1e-8 || m.1 / size <= 1e-8 {
                    continue;
                }
                du[l][k] = (m.0 - exact.u[l]) as f32;
                dv[l][k] = (m.1 - exact.v[l]) as f32;
                // Only the colour fusion of a photo reads the lens maps, and a photo has no wider belt.
                if g.extra == 0 {
                    lens[l][k] =
                        studio_lerp(&strips.strip_map[l], COLS, ROWS, q.0 as f32, q.1 as f32);
                }
            }
        }
        SeamFlow {
            du,
            dv,
            lens,
            reach: g.reach.to_radians().sin(),
        }
    }

    /// The sine of the angle from the seam circle where the flow stops.
    #[cfg(feature = "gpu")]
    pub(crate) fn reach(&self) -> f32 {
        self.reach as f32
    }

    /// The change of the sample position (pixels) of each lens on the grid: u, then v.
    #[cfg(feature = "gpu")]
    pub(crate) fn planes(&self) -> (&[Vec<f32>; 2], &[Vec<f32>; 2]) {
        (&self.du, &self.dv)
    }

    /// Studio's lens maps of the two lenses on the 200 x 100 grid (frame / frame size, -1 for no position).
    pub(crate) fn lens_maps(&self) -> &[Vec<[f32; 2]>; 2] {
        &self.lens
    }

    /// The change of the sample position (pixels) in each lens for a camera-frame unit direction `d`. It is 0 far
    /// from the band.
    pub fn shift(&self, d: &Vec3) -> Option<[(f32, f32); 2]> {
        if d[2].abs() > self.reach {
            return None;
        }
        let (r, c) = grid_position(d);
        Some(std::array::from_fn(|l| {
            (
                bilinear(&self.du[l], GRID_W, GRID_H, c, r, true),
                bilinear(&self.dv[l], GRID_W, GRID_H, c, r, true),
            )
        }))
    }
}

/// `blendFlow(2.0)`: for the rows at -181 to -179 degrees, the row and its duplicate (360 degrees away) both get
/// (1 - w) of the duplicate plus w of the row, with w = |theta + 181| / 2. [inf] The duplicate is the nearest row.
fn nadir_fade(f: &mut Plane<f32>) {
    let period = 360.0 / DELTA_DEG;
    for r in 0..ROWS {
        let theta = -200.0 + r as f64 * DELTA_DEG;
        if !(-181.0..=-179.0).contains(&theta) {
            continue;
        }
        let dup = (r as f64 + period).round() as usize;
        if dup >= ROWS {
            continue;
        }
        let w = ((theta + 181.0).abs() / 2.0) as f32;
        for u in 0..COLS {
            let (a, b) = (f.data[r * COLS + u], f.data[dup * COLS + u]);
            let v = (1.0 - w) * b + w * a;
            f.data[r * COLS + u] = v;
            f.data[dup * COLS + u] = v;
        }
    }
}

/// `calcLineImageMask`: the strip pixels (255) that both lenses can use.
fn line_mask(
    model: &LensModel,
    maps: &[StripMap; 2],
    extra: usize,
    strip_map: &[Vec<[f32; 2]>; 2],
    table: &[Vec<[f32; 2]>; 2],
    size: f64,
    guard: bool,
) -> Plane<u8> {
    let masks: [Vec<u8>; 2] = std::array::from_fn(|l| {
        let mut m = lens_mask(&maps[l], extra, l, size);
        // Studio erodes the mask (9 x 9) for lens type 113, but not for the lens-guard design (115).
        if !guard {
            m = erode(&m, 4);
        }
        m
    });
    let [mut m0, mut m1] = masks;
    let margin = if guard {
        let keep = (GUARD_KEEP_DEG / 400.0 * ROWS as f64) as usize;
        COLS.saturating_sub(keep) >> 1
    } else {
        0
    };
    for r in 0..ROWS {
        for u in (0..margin).chain(COLS - margin..COLS) {
            m0[r * COLS + u] = 0;
        }
    }
    for (l, m) in [(0, &mut m0), (1, &mut m1)] {
        erode_belt(model, &strip_map[l], &table[l], l, size, guard, margin, m);
    }
    Plane {
        w: COLS,
        h: ROWS,
        data: m0.iter().zip(&m1).map(|(a, b)| a & b).collect(),
    }
}

/// `calcLineImageMask` for the neural flow of a video: for each lens, the strip pixels (255) that it can use.
/// Other than the mask of the DIS flow, they are two masks (no AND of the two lenses) and there is no erosion.
/// With the lens guard, each lens loses its 16 columns on the side of the other lens. Without it, there is no
/// such margin.
#[cfg(feature = "seam-model")]
fn model_masks(
    model: &LensModel,
    maps: &[StripMap; 2],
    extra: usize,
    strip_map: &[Vec<[f32; 2]>; 2],
    table: &[Vec<[f32; 2]>; 2],
    size: f64,
) -> [Vec<u8>; 2] {
    let guard = model.blend.as_ref().is_some_and(|b| b.guard);
    let margin = if guard {
        let keep = (MODEL_GUARD_KEEP_DEG / 400.0 * ROWS as f32) as usize;
        COLS.saturating_sub(keep) >> 1
    } else {
        0
    };
    std::array::from_fn(|l| {
        let mut m = lens_mask(&maps[l], extra, l, size);
        let columns = if l == 0 {
            COLS - margin..COLS
        } else {
            0..margin
        };
        for row in m.as_chunks_mut::<COLS>().0 {
            row[columns.clone()].fill(0);
        }
        erode_belt(
            model,
            &strip_map[l],
            &table[l],
            l,
            size,
            guard,
            margin,
            &mut m,
        );
        m
    })
}

/// The strip pixels (255) of lens `l` with a position in the image: (0, 1] of the double-lens width and of the
/// height. `map` is of a belt with `extra` more columns on each side of the strip.
fn lens_mask(map: &StripMap, extra: usize, l: usize, size: f64) -> Vec<u8> {
    (0..COLS * ROWS)
        .map(|k| {
            let n = k / COLS * (COLS + 2 * extra) + extra + k % COLS;
            let (u, v) = map.pos[n];
            let (un, vn) = ((u + l as f64 * size) / (2.0 * size), v / size);
            let inside = un > 0.0 && un <= 1.0 && vn > 0.0 && vn <= 1.0;
            if inside && map.visible[n] {
                255
            } else {
                0
            }
        })
        .collect()
}

/// OpenCV `erode` with a square of 2 `r` + 1 pixels; the border does not erode.
fn erode(m: &[u8], r: usize) -> Vec<u8> {
    let mut out = vec![0u8; m.len()];
    for y in 0..ROWS {
        for x in 0..COLS {
            let (y0, y1) = (y.saturating_sub(r), (y + r).min(ROWS - 1));
            let (x0, x1) = (x.saturating_sub(r), (x + r).min(COLS - 1));
            out[y * COLS + x] = (y0..=y1)
                .flat_map(|yy| (x0..=x1).map(move |xx| (xx, yy)))
                .map(|(xx, yy)| m[yy * COLS + xx])
                .min()
                .unwrap_or(0);
        }
    }
    out
}

/// Studio's lens centre for the belt: calibration pixels / calibration lens width. Our lens centre is scaled by
/// (size - 1) / (calibration size - 1).
fn belt_centre(lens: &crate::lens::Lens, size: f64) -> (f32, f32) {
    let calib = lens.mei.map_or(size, |m| m.calibration_size);
    let to_calib = (calib - 1.0) / ((size - 1.0) * calib);
    ((lens.cx * to_calib) as f32, (lens.cy * to_calib) as f32)
}

/// `erodeBeltMasksUsingFovTable`: in the rows near the nadir, a pixel outside the usable field of view of the belt
/// table becomes 0. The scan of a row goes from the other lens's side to the lens's own side: lens 0 from column
/// 59 - margin down, lens 1 from column `margin` up. A pixel inside the field of view stops the scan if it is
/// valid; if not, it becomes valid. A pixel outside the image does not change. As Studio, it uses the strip map,
/// the grid table and float: the positions are in calibration lens widths from the calibration centre.
#[allow(clippy::too_many_arguments)]
fn erode_belt(
    model: &LensModel,
    strip_map: &[[f32; 2]],
    table: &[[f32; 2]],
    l: usize,
    size: f64,
    guard: bool,
    margin: usize,
    m: &mut [u8],
) {
    let lens = &model.lenses[l];
    let (cx, cy) = belt_centre(lens, size);
    // A strip-map or table position (frame / frame size) in lens widths: lens 1 starts at half the frame.
    let lens_pos = |p: [f32; 2]| {
        let x = if l == 1 {
            (f64::from(p[0]) - 0.5) as f32
        } else {
            p[0]
        };
        (x * 2.0, p[1])
    };
    let planes: [Vec<f32>; 2] = std::array::from_fn(|ch| table.iter().map(|t| t[ch]).collect());
    // The radius at `fov` degrees from the axis, `a` degrees from straight down: the grid table at that direction.
    let radius = |fov: f32, a: f32| {
        let (sf, cf) = f64::from(fov).to_radians().sin_cos();
        let (sa, ca) = f64::from(a).to_radians().sin_cos();
        let pos = apply(&transpose(&lens.rotation), &[sf * sa, sf * ca, cf]);
        let (r, c) = grid_position(&apply(&model.level, &pos));
        let (x, y) = lens_pos(
            planes
                .each_ref()
                .map(|p| bilinear(p, GRID_W, GRID_H, c, r, true)),
        );
        let (dx, dy) = (x - cx, y - cy);
        (dx * dx + dy * dy).sqrt()
    };
    // Studio stops the table where it crosses half the lens field of view.
    let half_fov: f32 = if guard { 195.0 / 2.0 } else { 200.0 / 2.0 };
    let mut points: Vec<(f32, f32)> = Vec::new();
    for (k, &(a, f)) in BELT[l].iter().enumerate() {
        let (a, f) = (a as f32, f as f32);
        if f > half_fov {
            if let Some(&(pa, pf)) = BELT[l].get(k.wrapping_sub(1)) {
                let (pa, pf) = (pa as f32, pf as f32);
                let cross = (half_fov - pf) * ((a - pa) / (f - pf)) + pa;
                points.push((cross, radius(half_fov, cross)));
            }
            break;
        }
        points.push((a, radius(f, a)));
        if f == half_fov {
            break;
        }
    }
    let slopes: Vec<f32> = points
        .windows(2)
        .map(|w| (w[1].1 - w[0].1) / (w[1].0 - w[0].0))
        .collect();
    let limit2 = |angle: f32| {
        for (w, s) in points.windows(2).zip(&slopes) {
            if w[0].0 <= angle && angle < w[1].0 {
                let r = (angle - w[0].0) * s + w[0].1;
                return r * r;
            }
        }
        1.0
    };
    let columns: Vec<usize> = if l == 0 {
        (0..COLS - margin).rev().collect()
    } else {
        (margin..COLS).collect()
    };
    for &(f0, f1) in &BELT_ROWS {
        for r in (f0 * ROWS as f64) as usize..(f1 * ROWS as f64) as usize {
            for &u in &columns {
                let k = r * COLS + u;
                let p = strip_map[k];
                if !(p[0] > 0.0 && p[1] <= 1.0 && p[1] > 0.0 && p[0] <= 1.0) {
                    continue;
                }
                let (x, y) = lens_pos(p);
                let (du, dv) = (x - cx, y - cy);
                let angle =
                    (f64::from((du / dv).abs().atan() * 180.0) / std::f64::consts::PI) as f32;
                if du * du + dv * dv <= limit2(angle) {
                    if m[k] != 0 {
                        break;
                    }
                    m[k] = 255;
                } else {
                    m[k] = 0;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_strip_map_interpolates_the_grid_table_of_the_model_times_size_over_size_minus_1() {
        let size = 3000.0;
        let model = x5_like(size).with_blend(size, false);
        let strips = Strips::new(&model, size, Geometry::DIS).unwrap();
        let unlevel = transpose(&model.level);
        let k = size / (size - 1.0);
        let table = grid_table(&model, size);
        let mut invalid = 0;
        for node in 0..GRID_W * GRID_H {
            let d = camera_from_pano(&grid_direction(node / GRID_W, node % GRID_W));
            let s = model.ray(&apply(&unlevel, &d));
            for (l, lens_table) in table.iter().enumerate() {
                let t = lens_table[node];
                if s.phi[l] > TABLE_MAX_PHI {
                    assert_eq!(t, [-1.0, -1.0]);
                    invalid += 1;
                } else {
                    let want = [
                        (s.u[l] * k + l as f64 * size) / (2.0 * size),
                        s.v[l] * k / size,
                    ];
                    assert_eq!(t, want.map(|v| v as f32), "node {node} lens {l}");
                }
            }
        }
        assert!(invalid > 0);
        // A render pixel at a whole strip pixel samples the strip map there: the table at the grid position.
        let (c, r) = (30usize, 500usize);
        let (gr, gc) = grid_position(&strip_direction(c as f64, r as f64));
        for l in 0..2 {
            let at = |ch: usize| {
                let plane: Vec<f32> = table[l].iter().map(|t| t[ch]).collect();
                f64::from(bilinear(&plane, GRID_W, GRID_H, gc, gr, true))
            };
            let (x, y) = strips.render[l][3 * r * RENDER_COLS + 3 * c];
            assert!((f64::from(x) - at(0) * 2.0 * size).abs() < 1e-2, "lens {l}");
            assert!((f64::from(y) - at(1) * size).abs() < 1e-2, "lens {l}");
        }
    }

    #[test]
    fn the_belt_centre_is_the_calibration_centre_in_calibration_lens_widths() {
        // Studio measures the belt in calibration pixels / calibration lens width (5376 for the X5). Our lens centre
        // is scaled by (size - 1) / (5376 - 1).
        let (size, calib, cx, cy) = (5952.0, 5376.0, 2702.45, 2676.74);
        let s = (size - 1.0) / (calib - 1.0);
        let mut lens = x5_like(size).lenses[0];
        (lens.cx, lens.cy) = (cx * s, cy * s);
        lens.mei = Some(crate::lens::Mei {
            xi: 2.0,
            fx: 1.0,
            fy: 1.0,
            distortion: [0.0; 13],
            calibration_size: calib,
        });
        let (bx, by) = belt_centre(&lens, size);
        assert!((f64::from(bx) - cx / calib).abs() < 1e-7, "{bx}");
        assert!((f64::from(by) - cy / calib).abs() < 1e-7, "{by}");
    }

    #[test]
    fn the_render_sampler_truncates_and_gives_zero_left_of_or_above_the_frame() {
        let frame = [10u8, 21, 30, 40, 50, 60, 70, 80];
        let pixel = |x: usize, y: usize| frame[y * 4 + x];
        // Between 10 and 21: 15.5 is truncated.
        assert_eq!(render_sample(&pixel, 4, 2, 0.5, 0.0), 15);
        assert_eq!(render_sample(&pixel, 4, 2, -0.25, 0.5), 0);
        assert_eq!(render_sample(&pixel, 4, 2, 1.0, -0.01), 0);
        // Right of and below the frame: the last pixel.
        assert_eq!(render_sample(&pixel, 4, 2, 3.7, 1.9), 80);
    }

    #[test]
    fn the_strip_reduction_and_blur_are_the_opencv_ones() {
        // INTER_AREA of 3 x 3 render pixels: (sum + 4) / 9.
        let mut render = vec![0u8; RENDER_COLS * RENDER_ROWS];
        for (block, sum) in [(0usize, 36u32), (1, 40), (2, 41)] {
            render[3 * block] = sum as u8;
        }
        let strip = reduce_area(&render);
        assert_eq!(&strip.data[..3], &[4, 4, 5]);
        // GaussianBlur 5 x 5, sigma 0.8, 8 bits: the kernel [6, 58, 128, 58, 6] / 256 on the rows, then on the
        // columns, and BORDER_REFLECT_101.
        let mut p = Plane::<u8>::new(COLS, ROWS);
        p.data[540 * COLS + 30] = 255;
        p.data[200 * COLS + 1] = 255;
        let b = blur_u8(&p);
        assert_eq!(b.data[540 * COLS + 30], 64);
        assert_eq!(b.data[540 * COLS + 31], 29);
        assert_eq!(b.data[542 * COLS + 32], 0);
        // Column -1 is column 1 (reflect 101): the pixel at column 1 counts two times for column 0.
        assert_eq!(b.data[200 * COLS], 58);
    }

    #[test]
    fn the_seam_flow_uses_the_studio_fdsflow_parameters() {
        // The Studio flow object of a photo export: scales 1 to 2, patch 8, stride 3, 12 descent iterations,
        // 5 refinement iterations and 8 stripes of spatial propagation.
        let p = dis_params();
        assert_eq!(
            (
                p.finest_scale,
                p.max_coarsest_scale,
                p.patch_size,
                p.patch_stride
            ),
            (1, 2, 8, 3)
        );
        assert_eq!(
            (
                p.grad_descent_iter,
                p.variational_refinement_iter,
                p.stripes
            ),
            (12, 5, 8)
        );
    }

    #[test]
    fn the_first_of_the_three_fds_runs_starts_from_a_zero_flow() {
        // Studio gives the first FDSFlow run an initial flow of zeros, not no initial flow. With masked pixels,
        // the two starts give different flows.
        let (w, h) = (COLS, 200);
        let tex = |dx: f32| Plane {
            w,
            h,
            data: (0..w * h)
                .map(|k| {
                    let (x, y) = ((k % w) as f32 + dx, (k / w) as f32);
                    (128.0 + 50.0 * (x * 0.3 + y * 0.05).sin() + 40.0 * (y * 0.21 - x * 0.13).cos())
                        as u8
                })
                .collect(),
        };
        let mask = Plane {
            w,
            h,
            data: (0..w * h)
                .map(|k| {
                    if k % w < 12 || (k / w) % 50 < 6 {
                        0
                    } else {
                        255
                    }
                })
                .collect(),
        };
        let fds = Fds {
            mask0: mask.clone(),
            mask1: mask,
            limits: R2L_LIMITS,
        };
        let (p, i0, i1) = (dis_params(), tex(0.0), tex(6.5));
        let mut want = (Plane::new(w, h), Plane::new(w, h));
        for _ in 0..3 {
            want = dis(&p, &i0, &i1, Some(&want), Some(&fds));
        }
        let got = fds_runs(&p, &i0, &i1, &fds);
        assert_eq!((got.0.data, got.1.data), (want.0.data, want.1.data));
    }

    #[test]
    fn the_dis_geometry_is_the_strip_with_a_band_of_16_degrees_and_the_reach_of_the_shader() {
        let g = Geometry::DIS;
        assert_eq!((g.extra, g.cols()), (0, COLS));
        assert_eq!(g.band, (82.0, 98.0));
        assert_eq!(g.flow_cols, (0.0, 59.0));
        // video.wgsl had this constant before the reach was a frame value.
        assert_eq!(g.reach.to_radians().sin(), 0.20791169081775934);
    }

    #[test]
    fn strip_position_inverts_strip_direction() {
        for &(u, r) in &[(0.0, 60.0), (29.5, 540.0), (59.0, 1000.0), (12.3, 300.7)] {
            let (pu, pr) = strip_position(&strip_direction(u, r));
            assert!(
                (pu - u).abs() < 1e-9 && (pr - r).abs() < 1e-9,
                "{u} {r} -> {pu} {pr}"
            );
        }
        // Column 0 is on the lens 0 side: nearer to the axis of lens 0 (camera -z) than column 59.
        assert!(
            flow_weight0(&strip_direction(0.0, 540.0), Geometry::DIS.band)
                > flow_weight0(&strip_direction(59.0, 540.0), Geometry::DIS.band)
        );
    }

    #[test]
    fn the_mean_of_flows_is_the_mean_of_each_value() {
        let flows = |v: f32| {
            let plane = || Plane {
                w: COLS,
                h: ROWS,
                data: vec![v; COLS * ROWS],
            };
            Flows {
                l2r: (plane(), plane()),
                r2l: (plane(), plane()),
            }
        };
        let (a, b) = (flows(1.0), flows(4.0));
        let m = Flows::mean(&[&a, &b, &b]);
        for plane in [&m.l2r.0, &m.l2r.1, &m.r2l.0, &m.r2l.1] {
            assert!(plane.data.iter().all(|&v| v == 3.0));
        }
    }

    #[cfg(feature = "seam-model")]
    #[test]
    fn the_mix_takes_dis_above_5_pixels_and_the_network_below_3_pixels() {
        let plane = |data: [f32; 6]| Plane {
            w: 6,
            h: 1,
            data: data.to_vec(),
        };
        let dis = Flows {
            l2r: (plane([0.0, -3.0, -4.0, -5.0, -8.0, 4.0]), plane([1.0; 6])),
            r2l: (plane([5.0, 0.0, 0.0, 0.0, 0.0, 0.0]), plane([2.0; 6])),
        };
        let net = Flows {
            l2r: (plane([10.0; 6]), plane([-1.0; 6])),
            r2l: (plane([0.0; 6]), plane([0.0; 6])),
        };
        let mixed = Flows::mix(&dis, &net);
        let check = |got: &Plane<f32>, want: [f32; 6]| {
            assert_eq!((got.w, got.h), (6, 1));
            for (g, w) in got.data.iter().zip(want) {
                assert!((g - w).abs() < 1e-6, "{:?} is not {want:?}", got.data);
            }
        };
        check(&mixed.l2r.0, [10.0, 10.0, 3.0, -5.0, -8.0, 7.0]);
        check(&mixed.l2r.1, [-1.0, -1.0, 0.0, 1.0, 1.0, 0.0]);
        // Each direction has its own DIS share.
        check(&mixed.r2l.0, [5.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        check(&mixed.r2l.1, [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[cfg(feature = "seam-model")]
    #[test]
    fn the_dis_flow_has_the_same_strip_mask_in_the_two_geometries() {
        for guard in [true, false] {
            let model = x5_like(1000.0).with_blend(1000.0, guard);
            let mask = |g| Strips::new(&model, 1000.0, g).unwrap().mask.data;
            assert!(
                mask(Geometry::DIS) == mask(Geometry::EXPANDED),
                "guard {guard}"
            );
        }
    }

    #[test]
    fn the_nadir_fade_makes_the_row_and_its_duplicate_equal() {
        let mut f = Plane::new(COLS, ROWS);
        for (k, v) in f.data.iter_mut().enumerate() {
            *v = (k / COLS) as f32;
        }
        nadir_fade(&mut f);
        let period = 360.0 / DELTA_DEG;
        let rows: Vec<usize> = (0..ROWS)
            .filter(|&r| (-181.0..=-179.0).contains(&(-200.0 + r as f64 * DELTA_DEG)))
            .collect();
        assert!(!rows.is_empty());
        for r in rows {
            let dup = (r as f64 + period).round() as usize;
            let w = ((-200.0 + r as f64 * DELTA_DEG + 181.0).abs() / 2.0) as f32;
            let want = (1.0 - w) * dup as f32 + w * r as f32;
            assert!((f.data[r * COLS] - want).abs() < 1e-3, "row {r}");
            assert_eq!(f.data[r * COLS], f.data[dup * COLS]);
        }
    }

    /// A model like the X5 without a lens guard: lens 0 looks along camera -z, lens 1 along +z.
    fn x5_like(size: f64) -> LensModel {
        let lens = crate::lens::Lens {
            rotation: axis_rotation('y', 180.0),
            cx: size / 2.0,
            cy: size / 2.0,
            radius: size * 0.492,
            mei: None,
        };
        LensModel {
            lenses: [
                lens,
                crate::lens::Lens {
                    rotation: IDENTITY,
                    ..lens
                },
            ],
            coefficients: [0.0, 0.03159, -8.415e-5, 2.201e-6, -1.284e-8],
            half_fov: 100.0,
            level: IDENTITY,
            blend: None,
        }
    }

    #[test]
    fn each_lens_moves_by_its_flow_toward_the_other_lens() {
        // Constant flows (strip pixels): lens 0 uses R2L, lens 1 uses L2R, each times (1 - its flow weight).
        let size = 1000.0;
        let model = x5_like(size).with_blend(size, false);
        let strips = Strips::new(&model, size, Geometry::DIS).unwrap();
        let constant = |v: f32| Plane {
            w: COLS,
            h: ROWS,
            data: vec![v; COLS * ROWS],
        };
        let (l2r, r2l) = ((-3.0f32, 0.5f32), (2.0f32, -0.25f32));
        let flows = Flows {
            l2r: (constant(l2r.0), constant(l2r.1)),
            r2l: (constant(r2l.0), constant(r2l.1)),
        };
        let seam = SeamFlow::from_flows(&model, &strips, &flows);
        let mut checked = 0;
        for k in 0..GRID_W * GRID_H {
            let d = camera_from_pano(&grid_direction(k / GRID_W, k % GRID_W));
            let a0 = flow_weight0(&d, Geometry::DIS.band);
            let (u, r) = strip_position(&d);
            if !(0.2..0.8).contains(&a0) || !(100.0..980.0).contains(&r) {
                continue;
            }
            let exact = model.ray(&d);
            let shift = seam.shift(&normalize(&d)).unwrap();
            for (l, a, f) in [(0, a0, r2l), (1, 1.0 - a0, l2r)] {
                let q = (
                    u + (1.0 - a) * f64::from(f.0),
                    r + (1.0 - a) * f64::from(f.1),
                );
                let want = model.ray(&strip_direction(q.0, q.1));
                let got = (
                    exact.u[l] + f64::from(shift[l].0),
                    exact.v[l] + f64::from(shift[l].1),
                );
                assert!(
                    (got.0 - want.u[l]).abs() < 0.05 && (got.1 - want.v[l]).abs() < 0.05,
                    "lens {l} at {k}: {got:?} vs ({}, {})",
                    want.u[l],
                    want.v[l]
                );
            }
            checked += 1;
        }
        assert!(checked > 100, "{checked} map pixels");
    }

    /// The seam flow of flows that are `value(column)` in u and 0 in v, and the map pixels (direction, lens on
    /// that side of the seam) in the rows away from the nadir at 13.5 to 14.5 degrees from the seam circle.
    #[cfg(feature = "seam-model")]
    fn seam_at_14_degrees(
        geometry: Geometry,
        value: fn(usize) -> f32,
    ) -> (SeamFlow, Vec<(Vec3, usize)>) {
        let size = 1000.0;
        let model = x5_like(size).with_blend(size, false);
        let strips = Strips::new(&model, size, geometry).unwrap();
        let plane = |f: &dyn Fn(usize) -> f32| Plane {
            w: COLS,
            h: ROWS,
            data: (0..COLS * ROWS).map(|k| f(k % COLS)).collect(),
        };
        let flow = || (plane(&value), plane(&|_| 0.0));
        let flows = Flows {
            l2r: flow(),
            r2l: flow(),
        };
        let seam = SeamFlow::from_flows(&model, &strips, &flows);
        let pixels: Vec<(Vec3, usize)> = (0..GRID_W * GRID_H)
            .map(|k| normalize(&camera_from_pano(&grid_direction(k / GRID_W, k % GRID_W))))
            .filter(|d| (13.5..14.5).contains(&d[2].abs().asin().to_degrees()))
            .filter(|d| (100.0..980.0).contains(&strip_position(d).1))
            // Lens 0 looks along -z.
            .map(|d| (d, usize::from(d[2] > 0.0)))
            .collect();
        assert!(pixels.len() > 100, "{} map pixels", pixels.len());
        (seam, pixels)
    }

    #[cfg(feature = "seam-model")]
    #[test]
    fn a_map_pixel_at_14_degrees_from_the_seam_moves_only_with_the_expanded_geometry() {
        // The band of the expanded geometry is 32 degrees: it has a flow weight at 14 degrees from the seam. The
        // band of the DIS geometry stops at 8 degrees.
        let (seam, pixels) = seam_at_14_degrees(Geometry::EXPANDED, |_| 8.0);
        let model = x5_like(1000.0);
        for (d, l) in &pixels {
            // The lens on this side of the seam moves by the flow times (1 - its flow weight), from the position
            // in the belt: that position is outside the strip.
            let a0 = flow_weight0(d, (74.0, 106.0));
            let a = if *l == 0 { a0 } else { 1.0 - a0 };
            assert!((0.04..0.1).contains(&(1.0 - a)), "{a}");
            let (u, r) = strip_position(d);
            assert!(!(0.0..=59.0).contains(&u), "{u}");
            let want = model.ray(&strip_direction(u + (1.0 - a) * 8.0, r));
            let (exact, shift) = (model.ray(d), seam.shift(d).expect("in the reach")[*l]);
            let got = (
                exact.u[*l] + f64::from(shift.0),
                exact.v[*l] + f64::from(shift.1),
            );
            assert!(shift.0.hypot(shift.1) > 0.5, "{d:?}: {shift:?}");
            assert!(
                (got.0 - want.u[*l]).abs() < 0.05 && (got.1 - want.v[*l]).abs() < 0.05,
                "lens {l} at {d:?}: {got:?} and not ({}, {})",
                want.u[*l],
                want.v[*l]
            );
        }
        let (seam, pixels) = seam_at_14_degrees(Geometry::DIS, |_| 8.0);
        for (d, _) in &pixels {
            assert_eq!(seam.shift(d), None);
        }
        assert!(seam.du.iter().flatten().any(|&v| v != 0.0));
    }

    #[cfg(feature = "seam-model")]
    #[test]
    fn with_the_expanded_geometry_the_lens_on_the_other_side_of_the_seam_also_moves_beyond_its_field_of_view(
    ) {
        // At 14 degrees from the seam, the lens on the other side is 104 degrees from its axis: more than its
        // field of view (100 degrees), but in its lens map. Studio moves it by the flow times (1 - its flow weight)
        // if the new position is in the lens image.
        let (seam, pixels) = seam_at_14_degrees(Geometry::EXPANDED, |_| 8.0);
        let model = x5_like(1000.0);
        let mut checked = 0;
        for (d, side) in &pixels {
            let l = 1 - side;
            let exact = model.ray(d);
            assert!(exact.phi[l] > model.half_fov, "{}", exact.phi[l]);
            let a0 = flow_weight0(d, (74.0, 106.0));
            let a = if l == 0 { a0 } else { 1.0 - a0 };
            let (u, r) = strip_position(d);
            let want = model.ray(&strip_direction(u + (1.0 - a) * 8.0, r));
            if want.u[l] <= 0.0 || want.v[l] <= 0.0 {
                continue;
            }
            checked += 1;
            let shift = seam.shift(d).expect("in the reach")[l];
            let got = (
                exact.u[l] + f64::from(shift.0),
                exact.v[l] + f64::from(shift.1),
            );
            assert!(shift.0.hypot(shift.1) > 0.5, "{d:?}: {shift:?}");
            assert!(
                (got.0 - want.u[l]).abs() < 0.05 && (got.1 - want.v[l]).abs() < 0.05,
                "lens {l} at {d:?}: {got:?} and not ({}, {})",
                want.u[l],
                want.v[l]
            );
        }
        assert!(checked > 100, "{checked} map pixels");
    }

    #[cfg(feature = "seam-model")]
    #[test]
    fn a_belt_column_outside_the_flow_columns_18_to_41_takes_the_flow_of_the_nearest_of_them() {
        // A flow in the columns 0 to 17 and 42 to 59 only: no belt column uses it.
        let (seam, _) = seam_at_14_degrees(Geometry::EXPANDED, |c| {
            if (18..=41).contains(&c) {
                0.0
            } else {
                8.0
            }
        });
        // Without a flow, a map pixel has only the small error of the interpolation in the belt map.
        let largest = |seam: &SeamFlow| {
            let all = seam.du.iter().chain(&seam.dv).flatten();
            all.fold(0f32, |m, v| m.max(v.abs()))
        };
        assert!(largest(&seam) < 0.05, "{}", largest(&seam));
        // A flow in the columns 18 and 41 only: the map pixels at 14 degrees are outside the strip, and they move.
        let (seam, pixels) = seam_at_14_degrees(Geometry::EXPANDED, |c| {
            if c == 18 || c == 41 {
                8.0
            } else {
                0.0
            }
        });
        for (d, lens) in &pixels {
            let shift = seam.shift(d).unwrap()[*lens];
            assert!(shift.0.hypot(shift.1) > 0.1, "{d:?}: {shift:?}");
        }
    }

    /// The masks of the neural flow for the `x5_like` model, with or without the lens guard.
    #[cfg(feature = "seam-model")]
    fn masks_of_the_model(guard: bool) -> [Vec<u8>; 2] {
        let size = 3000.0;
        let model = x5_like(size).with_blend(size, guard);
        let strips = Strips::new(&model, size, Geometry::EXPANDED).unwrap();
        model_masks(
            &model,
            &strips.maps,
            strips.geometry.extra,
            &strips.strip_map,
            &strips.table,
            size,
        )
    }

    #[cfg(feature = "seam-model")]
    #[test]
    fn with_the_lens_guard_each_model_mask_loses_16_columns_on_the_side_of_the_other_lens() {
        let [m0, m1] = masks_of_the_model(true);
        // Row 540 is at the horizon, row 200 is near the nadir (the belt tables). There, a scan from the wrong
        // column makes margin pixels valid again.
        for r in [200, 540] {
            let row = |m: &[u8]| m[r * COLS..(r + 1) * COLS].to_vec();
            assert!(row(&m0)[44..].iter().all(|&v| v == 0), "lens 0, row {r}");
            assert!(row(&m1)[..16].iter().all(|&v| v == 0), "lens 1, row {r}");
        }
        // Each lens keeps its own side, also the columns that the DIS mask removes from lens 0.
        assert!(m0[540 * COLS..][..44].iter().all(|&v| v == 255));
        assert!(m1[540 * COLS..][16..COLS].iter().all(|&v| v == 255));
        // The two masks are not one mask of the two lenses.
        assert_ne!(m0, m1);
    }

    #[cfg(feature = "seam-model")]
    #[test]
    fn the_flows_of_a_seam_model_are_flow_f_for_l2r_and_flow_b_for_r2l() {
        // The network of the test: flow_f = (0.01 x strip 0, 0.5 x mask 1), flow_b = (-0.02 x strip 1, 0.25 x
        // mask 0). Lens 0 is 40 and lens 1 is 200. In u, the larger flow wins: 0.02 x 200 = 4 cells = 15 pixels.
        let size = 1000;
        let model = x5_like(size as f64).with_blend(size as f64, true);
        let strips = Strips::new(&model, size as f64, Geometry::EXPANDED).unwrap();
        let net = crate::seam_model::tests::fixture_model();
        let flows = strips
            .model_flows(
                &net,
                &model,
                &strips.render(|x, _| if x < size { 40 } else { 200 }),
            )
            .unwrap();
        let at = |p: &Plane<f32>, column: usize| p.data[540 * COLS + column];
        let v_scale = ROWS as f32 / 136.0;
        let near = |got: f32, want: f32| (got - want).abs() < 1e-3;
        // The centre of the strip: the two lenses see it.
        assert!(near(at(&flows.l2r.0, 30), 15.0), "{}", at(&flows.l2r.0, 30));
        assert!(near(at(&flows.r2l.0, 30), -15.0));
        assert!(near(at(&flows.l2r.1, 30), 0.5 * v_scale));
        assert!(near(at(&flows.r2l.1, 30), 0.25 * v_scale));
        // Column 52 is in the margin of lens 0, column 8 in the margin of lens 1: the network gets a mask of 0
        // there, and the flow of the lens that does not see it is the opposite of the other flow.
        assert!(near(at(&flows.r2l.1, 52), 0.0) && near(at(&flows.l2r.1, 52), 0.0));
        assert!(near(at(&flows.l2r.1, 8), 0.0) && near(at(&flows.r2l.1, 8), 0.0));
        assert!(near(at(&flows.l2r.0, 8), 15.0) && near(at(&flows.r2l.0, 8), -15.0));
    }

    #[cfg(feature = "seam-model")]
    #[test]
    fn the_flow_of_a_seam_model_has_the_nadir_limit_of_its_masks() {
        // flow_f = -0.05 x strip 0 = -10 cells for lens 0 at 200. flow_b = -0.02 x 40 = -0.8: the symmetry rule
        // makes it 10. Near the nadir, the limit is 0.25 x 0.45 x (the width that the two masks share).
        let size = 1000;
        let model = x5_like(size as f64).with_blend(size as f64, true);
        let strips = Strips::new(&model, size as f64, Geometry::EXPANDED).unwrap();
        let net = crate::seam_model::SeamModel::from_bytes(include_bytes!(
            "../../../tests/fixtures/seam-model/negative-flow.onnx"
        ))
        .unwrap();
        let flows = strips
            .model_flows(
                &net,
                &model,
                &strips.render(|x, _| if x < size { 200 } else { 40 }),
            )
            .unwrap();
        let ai = strips.model_masks.get().unwrap();
        // Raw row 10 (strip rows 79 to 87): the two lenses see cell (10, 8) of strip column 30, and it has a limit.
        let k = 4 * 10 * crate::seam_model::AI_W + 4 * 8;
        assert!(ai.masks[0][k] > 192 && ai.masks[1][k] > 192);
        assert_eq!(
            ai.max,
            crate::seam_model::max_flow([&ai.masks[0], &ai.masks[1]])
        );
        // With the guard, the two masks share less than 30 % of the width of the network input.
        assert!(ai.max[10] < 0.25 * 0.45 * 0.3 * 64.0, "{}", ai.max[10]);
        let at = |row: usize| flows.l2r.0.data[row * COLS + 30];
        assert!((at(540) + 37.5).abs() < 1e-3, "{}", at(540));
        // Strip row 83 is almost all raw row 10: the flow is the limit of that row, in pixels.
        let limit = ai.max[10] * COLS as f32 / crate::seam_model::RAW_W as f32;
        assert!(
            (at(83) + limit).abs() < 0.05,
            "{} and not {}",
            at(83),
            -limit
        );
    }

    #[cfg(feature = "seam-model")]
    #[test]
    fn without_the_lens_guard_the_model_masks_have_no_margin() {
        let [m0, m1] = masks_of_the_model(false);
        // The lens sees 100 degrees: 10 degrees past the seam, that is 27 columns from the centre of the strip.
        assert!(m0[540 * COLS..][..56].iter().all(|&v| v == 255));
        assert!(m1[540 * COLS..][4..COLS].iter().all(|&v| v == 255));
        assert_ne!(m0, m1);
    }

    #[test]
    fn the_lens_maps_are_the_grid_table_with_the_strip_map_at_the_flowed_band_pixels() {
        let size = 1000.0;
        let model = x5_like(size).with_blend(size, false);
        let strips = Strips::new(&model, size, Geometry::DIS).unwrap();
        let constant = |v: f32| Plane {
            w: COLS,
            h: ROWS,
            data: vec![v; COLS * ROWS],
        };
        let (l2r, r2l) = ((-3.0f32, 0.5f32), (2.0f32, -0.25f32));
        let flows = Flows {
            l2r: (constant(l2r.0), constant(l2r.1)),
            r2l: (constant(r2l.0), constant(r2l.1)),
        };
        let seam = SeamFlow::from_flows(&model, &strips, &flows);
        let (mut moved, mut kept) = (0, 0);
        for k in 0..GRID_W * GRID_H {
            let d = camera_from_pano(&grid_direction(k / GRID_W, k % GRID_W));
            let a0 = flow_weight0(&d, Geometry::DIS.band);
            for (l, a, f) in [(0, a0, r2l), (1, 1.0 - a0, l2r)] {
                let got = seam.lens[l][k];
                if !(0.0 < a0 && a0 < 1.0) {
                    assert_eq!(got, strips.table[l][k]);
                    kept += 1;
                    continue;
                }
                let (u, r) = strip_position(&d);
                if !(100.0..980.0).contains(&r) || !(5.0..55.0).contains(&u) {
                    continue;
                }
                let q = (
                    u + (1.0 - a) * f64::from(f.0),
                    r + (1.0 - a) * f64::from(f.1),
                );
                let (x0, y0, x1, y1, w) = studio_cell(q.0 as f32, q.1 as f32, COLS, ROWS);
                let at = |x: usize, y: usize, ch: usize| strips.strip_map[l][y * COLS + x][ch];
                let want = [0, 1].map(|ch| {
                    at(x1, y0, ch) * w[1]
                        + at(x0, y0, ch) * w[0]
                        + at(x0, y1, ch) * w[2]
                        + at(x1, y1, ch) * w[3]
                });
                assert!(
                    (got[0] - want[0]).abs() < 1e-6 && (got[1] - want[1]).abs() < 1e-6,
                    "lens {l} at {k}: {got:?} {want:?}"
                );
                moved += 1;
            }
        }
        assert!(moved > 100 && kept > 1000, "{moved} moved, {kept} kept");
    }

    #[test]
    fn the_belt_tables_erode_the_far_side_of_each_lens_near_the_nadir() {
        let size = 1000.0;
        let model = x5_like(size);
        let table = grid_table(&model, size);
        let strip_map = strip_map(&table);
        for l in 0..2 {
            let mut m = vec![255u8; COLS * ROWS];
            erode_belt(&model, &strip_map[l], &table[l], l, size, false, 0, &mut m);
            // Row 0 is 20 degrees past the nadir. The far side of lens 0 is column 59, of lens 1 column 0.
            let (own, far) = if l == 0 { (0, COLS - 1) } else { (COLS - 1, 0) };
            assert_eq!((m[own], m[far]), (255, 0), "lens {l}");
            // Rows far from the nadir do not change.
            assert!(m[540 * COLS..541 * COLS].iter().all(|&v| v == 255));
        }
    }
}
