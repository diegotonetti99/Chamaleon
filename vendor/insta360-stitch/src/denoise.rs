//! A temporal block denoise for stitched video frames (planar YUV 4:2:0, 8 bit).
//!
//! The filter averages each frame with the frames before and after it ([`RADIUS`] on each side). It is a motion
//! compensated average with weights that depend on how similar the pixels are, as the block denoise of
//! Insta360 Studio (see the issue "Block denoise" of this project). The steps for one frame:
//!
//! 1. **Block flow.** For each block of 16 x 16 pixels and each other frame of the window, a search finds the
//!    shift and the sum of absolute differences (SAD) of the best match. As in Studio, the search goes down a
//!    pyramid of sizes from the smallest to the half size, starts each block from predicted shifts, and moves a
//!    hexagon pattern. It is our own code, not a copy of an existing one. The shifts are even, because the search
//!    stops at the half size. Then each block takes the median shift of the 3 x 3 blocks around it: in a flat area,
//!    the search finds shifts that only match the noise, and these are random from block to block.
//! 2. **Stack.** Each pixel is a weighted mean of the frame itself and of the shifted pixels of the other frames.
//!    The weight of a pixel `v` for a pixel `c` is the smaller of two numbers: a table value that is 256 for
//!    `|v - c| < t`, falls to 0 at `3t`, and a limit of the block. The limit is `256 (C^2 - S^2) / (C^2 + S^2)` for a
//!    block SAD `S` below the cap `C`, and 0 above. The cap is the SAD that a block has when its mean absolute
//!    difference is `t`, and it is a little higher for the nearest frames.
//! 3. **Limit.** The result stays within `limit` levels of the original pixel.
//!
//! The chroma planes use the same shifts and limits with blocks of 8 x 8 pixels.
//!
//! With the feature `gpu`, [`Denoiser::with_settings`] does all steps on the GPU when there is one (see
//! [`Denoiser::gpu`]). The result is the same to the byte. Without a GPU, or when the environment variable
//! `INSTA360_STITCH_NO_GPU` is set, the processor does it.
//!
//! The Studio filter takes `t`, `limit` and the number of frames from a setting for the recording mode, the frame
//! size and the ISO. [`DenoiseSettings::studio`] gives the same values. [`Denoiser::new`] uses one fixed setting
//! ([`KNEE`] and [`LIMIT`]), which is near the Studio setting of a normal 8K video at a low ISO.

use std::collections::VecDeque;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::{invalid, Result};
use crate::metadata::SubMediaType;
use crate::GpuMode;

#[cfg(feature = "gpu")]
mod gpu;

/// The number of frames on each side of a frame in its average.
pub const RADIUS: usize = 3;

/// The settings of the denoise.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DenoiseSettings {
    /// The knee `t` of the weight table (levels).
    pub knee: f32,
    /// The limit of the change of a pixel (levels).
    pub limit: i32,
}

impl Default for DenoiseSettings {
    fn default() -> Self {
        DenoiseSettings {
            knee: KNEE,
            limit: LIMIT,
        }
    }
}

/// The ISO values of the Studio settings, and at each ISO the knee of the strongest setting (in 1/64 levels) and
/// the limit (levels). Between two ISO values, each number changes linearly; outside, the nearest values apply.
const STUDIO_ISO: [(u32, i32, i32); 7] = [
    (100, 600, 4),
    (200, 800, 8),
    (400, 900, 10),
    (800, 1000, 12),
    (1600, 1200, 15),
    (2200, 1400, 15),
    (5000, 1800, 20),
];

impl DenoiseSettings {
    /// The setting of Insta360 Studio for a video of the X5.
    ///
    /// - `sub_media_type`: the recording mode (ExtraMetadata field 26); `None` is a normal video.
    /// - `long_side`: the long side of the stitched frame of the recording (two times the lens size).
    /// - `hdr_off`: the HDR mode (field 97) is [`crate::HdrMode::Off`].
    /// - `fps`: the frame rate of the recording.
    /// - `iso`: the ISO of the clip; `None` (automatic exposure) gives the values of the lowest ISO.
    ///
    /// The knee is 1/64 of a value that is smaller by 0, 100 or 200 for the three groups of recordings below. A
    /// `PUREVIDEO` recording (the camera already filters it in time) uses the smallest knee. Studio averages
    /// [`RADIUS`] frames on each side for all recordings (its export log shows this also for `PUREVIDEO`).
    pub fn studio(
        sub_media_type: Option<SubMediaType>,
        long_side: usize,
        hdr_off: bool,
        fps: f64,
        iso: Option<u32>,
    ) -> DenoiseSettings {
        let m = long_side;
        let full = m == 7680 || (m == 5760 && hdr_off);
        let mid = matches!(m, 5760 | 4000 | 3840);
        use SubMediaType::*;
        let less = match sub_media_type.unwrap_or(VideoNormal) {
            VideoPure => 200,
            VideoNormal | VideoHdr if full => 0,
            VideoNormal | VideoHdr if mid => 100,
            VideoLoopRecording | VideoDashCam if full => 0,
            VideoLoopRecording | VideoDashCam if mid && fps > 30.0 => 100,
            VideoVirPtz if full => 0,
            VideoTimelapse | VideoStaticTimelapse if m == 7680 || m == 11264 => 0,
            // Studio also tests the numbers 1003 and 1006, which its descriptor does not name.
            VideoSuperNormal | Unknown(1003)
                if matches!(m, 4000 | 3840) || (m == 2720 && fps <= 30.0) =>
            {
                0
            }
            VideoSelfie | Unknown(1006) if matches!(m, 4000 | 3840) => 0,
            _ => 200,
        };
        let iso = iso.unwrap_or(0);
        let at = |pick: fn(&(u32, i32, i32)) -> i32| -> i32 {
            let last = STUDIO_ISO.len() - 1;
            match STUDIO_ISO.iter().position(|r| r.0 >= iso) {
                Some(0) => pick(&STUDIO_ISO[0]),
                None => pick(&STUDIO_ISO[last]),
                Some(i) => {
                    let (a, b) = (&STUDIO_ISO[i - 1], &STUDIO_ISO[i]);
                    let f = f64::from(iso - a.0) / f64::from(b.0 - a.0);
                    (f64::from(pick(a)) + f * f64::from(pick(b) - pick(a))).round() as i32
                }
            }
        };
        DenoiseSettings {
            knee: (at(|r| r.1) - less) as f32 / 64.0,
            limit: at(|r| r.2),
        }
    }

    /// The setting with the knee and the limit multiplied by `strength`.
    pub fn scaled(self, strength: f32) -> DenoiseSettings {
        DenoiseSettings {
            knee: self.knee * strength,
            limit: ((self.limit as f32 * strength).round() as i32).max(1),
        }
    }
}
/// The size of a block of the luma plane.
const BLOCK: usize = 16;
/// The weight of the frame itself, and the weight of a pixel that is equal to it.
const FULL: i32 = 256;
/// The cap of the nearest frames is this factor higher than the cap of the farthest frame.
const NEAR_CAP: f64 = 1.25;
/// The cap of a chroma block is this factor higher than the cap of the luma block.
const CHROMA_CAP: f64 = 2.0;
/// The chroma limit is this factor of the luma limit.
const CHROMA_LIMIT: f32 = 0.5;
/// The knee `t` of the weight table (levels): a pixel of another frame that differs less has the full weight.
pub const KNEE: f32 = 9.0;
/// The limit of the change of a pixel (levels).
pub const LIMIT: i32 = 4;
/// The block size of the search levels (the half size and smaller). A block of the half size is a block of the full
/// frame.
const SEARCH_BLOCK: usize = 8;
/// The zero shift and each new shift of the search cost their SAD plus this many 256ths of it. Thus a new shift must
/// be clearly better than a predicted one.
const PENALTY: u32 = 50;

/// A plane of 8 bit samples.
#[derive(Clone, Copy)]
struct Plane<'a> {
    data: &'a [u8],
    width: usize,
    height: usize,
}

impl Plane<'_> {
    /// The sample at (x, y). A position outside the plane gives the nearest sample.
    fn at(&self, x: i32, y: i32) -> u8 {
        let x = x.clamp(0, self.width as i32 - 1) as usize;
        let y = y.clamp(0, self.height as i32 - 1) as usize;
        self.data[y * self.width + x]
    }
}

/// The SAD of two rows of `N` samples. The fixed length lets the compiler use vector instructions.
#[inline(always)]
fn row_sad<const N: usize>(a: &[u8], b: &[u8]) -> u32 {
    let (a, b): (&[u8; N], &[u8; N]) = (a.try_into().unwrap(), b.try_into().unwrap());
    let mut sum = 0u16;
    for i in 0..N {
        sum += u16::from(a[i].abs_diff(b[i]));
    }
    u32::from(sum)
}

/// The SAD of the `size` x `size` block of `a` at (x0, y0) and the block of `b` that is moved by (dx, dy).
/// A block at the edge of `a` has fewer pixels.
///
/// The search needs the exact SAD only when it is less than `bound`. The sum stops after a row when it has reached
/// `bound`; then the result is a value from `bound` up to the SAD.
fn sad(a: Plane, b: Plane, block: (usize, usize, usize), (dx, dy): (i32, i32), bound: u32) -> u32 {
    let (x0, y0, size) = block;
    let (x1, y1) = ((x0 + size).min(a.width), (y0 + size).min(a.height));
    let inside = x0 as i32 + dx >= 0
        && y0 as i32 + dy >= 0
        && x1 as i32 + dx <= b.width as i32
        && y1 as i32 + dy <= b.height as i32;
    let mut sum = 0u32;
    for y in y0..y1 {
        if inside {
            let bx = (x0 as i32 + dx) as usize;
            let row_a = &a.data[y * a.width + x0..y * a.width + x1];
            let by = (y as i32 + dy) as usize;
            let row_b = &b.data[by * b.width + bx..by * b.width + bx + (x1 - x0)];
            sum += match row_a.len() {
                16 => row_sad::<16>(row_a, row_b),
                8 => row_sad::<8>(row_a, row_b),
                4 => row_sad::<4>(row_a, row_b),
                _ => row_a
                    .iter()
                    .zip(row_b)
                    .map(|(p, q)| u32::from(p.abs_diff(*q)))
                    .sum::<u32>(),
            };
        } else {
            for x in x0..x1 {
                sum +=
                    u32::from(a.data[y * a.width + x].abs_diff(b.at(x as i32 + dx, y as i32 + dy)));
            }
        }
        if sum >= bound {
            break;
        }
    }
    sum
}

/// The plane at half the size (the mean of 2 x 2 samples). The size is rounded down.
fn halve(src: Plane) -> (Vec<u8>, usize, usize) {
    let (w, h) = ((src.width / 2).max(1), (src.height / 2).max(1));
    let mut out = vec![0u8; w * h];
    let line = |(y, line): (usize, &mut [u8])| {
        // The nearest sample for a position outside the plane (for a plane that has one sample).
        let rows = [
            &src.data[(2 * y).min(src.height - 1) * src.width..][..src.width],
            &src.data[(2 * y + 1).min(src.height - 1) * src.width..][..src.width],
        ];
        for (x, value) in line.iter_mut().enumerate() {
            let (x0, x1) = ((2 * x).min(src.width - 1), (2 * x + 1).min(src.width - 1));
            let sum = u32::from(rows[0][x0])
                + u32::from(rows[0][x1])
                + u32::from(rows[1][x0])
                + u32::from(rows[1][x1]);
            *value = ((sum + 2) / 4) as u8;
        }
    };
    #[cfg(feature = "parallel")]
    out.par_chunks_mut(w).enumerate().for_each(line);
    #[cfg(not(feature = "parallel"))]
    out.chunks_mut(w).enumerate().for_each(line);
    (out, w, h)
}

/// One frame with the planes that the filter needs.
struct Frame {
    size: (usize, usize),
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    half: Vec<u8>,
    half_size: (usize, usize),
    quarter: Vec<u8>,
    quarter_size: (usize, usize),
}

impl Frame {
    fn new(bytes: &[u8], width: usize, height: usize) -> Frame {
        let luma = width * height;
        let chroma = luma / 4;
        let y = bytes[..luma].to_vec();
        let plane = Plane {
            data: &y,
            width,
            height,
        };
        let (half, hw, hh) = halve(plane);
        let (quarter, qw, qh) = halve(Plane {
            data: &half,
            width: hw,
            height: hh,
        });
        Frame {
            size: (width, height),
            u: bytes[luma..luma + chroma].to_vec(),
            v: bytes[luma + chroma..luma + 2 * chroma].to_vec(),
            half,
            half_size: (hw, hh),
            quarter,
            quarter_size: (qw, qh),
            y,
        }
    }
}

impl Frame {
    fn full(&self) -> Plane<'_> {
        Plane {
            data: &self.y,
            width: self.size.0,
            height: self.size.1,
        }
    }

    fn half(&self) -> Plane<'_> {
        Plane {
            data: &self.half,
            width: self.half_size.0,
            height: self.half_size.1,
        }
    }

    fn quarter(&self) -> Plane<'_> {
        Plane {
            data: &self.quarter,
            width: self.quarter_size.0,
            height: self.quarter_size.1,
        }
    }
}

/// The shift of one block (pixels of the full frame) and its SAD (levels of the 16 x 16 block).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Motion {
    dx: i32,
    dy: i32,
    sad: u32,
}

/// The shifts of all blocks of `other` against `centre`.
///
/// The search goes from the smallest level of a pyramid (each level half the size of the level before) to the half
/// size. At each level, a block starts from the best of its predictors: no shift, the median shift of the level before,
/// the shift of the same block and of its 4 neighbours at the level before, and the shift of the block to its left.
/// From there, a hexagon of 6 shifts at a distance of 2 moves until its centre is the best, and then the 8 nearest
/// shifts are tried. This is the method of Studio (a hexagon search over a pyramid with predictors). It is our own
/// code. As in Studio, the shifts at the full size are thus even. Last, a median of the 3 x 3 blocks.
fn flow(centre: &Frame, other: &Frame) -> Vec<Motion> {
    let (cols, rows) = (centre.size.0.div_ceil(BLOCK), centre.size.1.div_ceil(BLOCK));
    let mut small: Vec<(Vec<u8>, Vec<u8>, usize, usize)> = Vec::new();
    loop {
        let (a, b) = match small.last() {
            Some((a, b, w, h)) => (plane(a, *w, *h), plane(b, *w, *h)),
            None => (centre.quarter(), other.quarter()),
        };
        if a.width / SEARCH_BLOCK < 4 || a.height / SEARCH_BLOCK < 4 {
            break;
        }
        let ((a, w, h), (b, _, _)) = (halve(a), halve(b));
        small.push((a, b, w, h));
    }
    let mut levels = vec![
        (centre.half(), other.half()),
        (centre.quarter(), other.quarter()),
    ];
    levels.extend(
        small
            .iter()
            .map(|(a, b, w, h)| (plane(a, *w, *h), plane(b, *w, *h))),
    );
    let mut coarser: Option<Shifts> = None;
    for (index, &(a, b)) in levels.iter().enumerate().rev() {
        let grid = if index == 0 {
            (cols, rows)
        } else {
            (
                a.width.div_ceil(SEARCH_BLOCK),
                a.height.div_ceil(SEARCH_BLOCK),
            )
        };
        let shifts = search_level(a, b, grid, coarser.as_ref());
        coarser = Some((shifts, grid.0, grid.1));
    }
    let half = coarser.map(|(v, _, _)| v).unwrap_or_default();
    let full = |i: usize| {
        let block = ((i % cols) * BLOCK, (i / cols) * BLOCK, BLOCK);
        let (dx, dy) = (2 * half[i].0, 2 * half[i].1);
        Motion {
            dx,
            dy,
            sad: sad(centre.full(), other.full(), block, (dx, dy), u32::MAX),
        }
    };
    #[cfg(feature = "parallel")]
    let found: Vec<Motion> = (0..rows * cols).into_par_iter().map(full).collect();
    #[cfg(not(feature = "parallel"))]
    let found: Vec<Motion> = (0..rows * cols).map(full).collect();
    median3(centre, other, &found, cols, rows)
}

/// The shifts of one level of the search, with the columns and rows of its grid of blocks.
type Shifts = (Vec<(i32, i32)>, usize, usize);

/// The 8 nearest shifts.
const NEIGHBOURS: [(i32, i32); 8] = [
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
];

fn plane(data: &[u8], width: usize, height: usize) -> Plane<'_> {
    Plane {
        data,
        width,
        height,
    }
}

/// The SAD of a shift plus the [`PENALTY`].
fn with_penalty(value: u32) -> u32 {
    value + ((value * PENALTY) >> 8)
}

/// The shifts of the grid of `cols` x `rows` blocks of one level (see [`flow`]). `coarser` holds the shifts of the
/// level before and its grid.
fn search_level(
    a: Plane,
    b: Plane,
    (cols, rows): (usize, usize),
    coarser: Option<&Shifts>,
) -> Vec<(i32, i32)> {
    let range = (a.width.max(a.height) / 4) as i32;
    let limit = |(x, y): (i32, i32)| (x.clamp(-range, range), y.clamp(-range, range));
    let global = coarser.map_or((0, 0), |(v, _, _)| {
        let (mut xs, mut ys): (Vec<i32>, Vec<i32>) = v.iter().copied().unzip();
        xs.sort_unstable();
        ys.sort_unstable();
        (2 * xs[xs.len() / 2], 2 * ys[ys.len() / 2])
    });
    let row = |by: usize| -> Vec<(i32, i32)> {
        let mut out: Vec<(i32, i32)> = Vec::with_capacity(cols);
        for bx in 0..cols {
            let block = (bx * SEARCH_BLOCK, by * SEARCH_BLOCK, SEARCH_BLOCK);
            let mut best = (with_penalty(sad(a, b, block, (0, 0), u32::MAX)), (0, 0));
            let mut predictors = vec![global];
            if let Some((v, ccols, crows)) = coarser {
                let (cx, cy) = ((bx / 2) as i32, (by / 2) as i32);
                for (nx, ny) in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)] {
                    let (x, y) = (cx + nx, cy + ny);
                    if x >= 0 && y >= 0 {
                        let p =
                            v[(y as usize).min(crows - 1) * ccols + (x as usize).min(ccols - 1)];
                        predictors.push((2 * p.0, 2 * p.1));
                    }
                }
            }
            predictors.extend(out.last());
            for shift in predictors.into_iter().map(limit) {
                let value = sad(a, b, block, shift, best.0);
                if value < best.0 {
                    best = (value, shift);
                }
            }
            // The predicted shift has no penalty, thus a new shift is never the same shift.
            let start = best.1;
            let try_new = |shift: (i32, i32), best: &mut (u32, (i32, i32))| {
                let shift = limit(shift);
                if shift != start {
                    let value = with_penalty(sad(a, b, block, shift, best.0));
                    if value < best.0 {
                        *best = (value, shift);
                    }
                }
            };
            for _ in 0..8 {
                let (x, y) = best.1;
                for (hx, hy) in [(-2, 0), (-1, -2), (1, -2), (2, 0), (1, 2), (-1, 2)] {
                    try_new((x + hx, y + hy), &mut best);
                }
                if best.1 == (x, y) {
                    break;
                }
            }
            let (x, y) = best.1;
            for (sx, sy) in NEIGHBOURS {
                try_new((x + sx, y + sy), &mut best);
            }
            out.push(best.1);
        }
        out
    };
    #[cfg(feature = "parallel")]
    return (0..rows).into_par_iter().flat_map(row).collect();
    #[cfg(not(feature = "parallel"))]
    (0..rows).flat_map(row).collect()
}

/// Each block of `found` with the median shift of the 3 x 3 blocks around it, and the SAD at that shift.
fn median3(
    centre: &Frame,
    other: &Frame,
    found: &[Motion],
    cols: usize,
    rows: usize,
) -> Vec<Motion> {
    // In a flat area, the search finds the shift whose noise is most similar to the centre, and the average of such
    // blocks keeps the noise. Those shifts are random from block to block, and a real motion is not: thus each block
    // takes the median shift of the 3 x 3 blocks around it, and the SAD at that shift.
    let smooth = |i: usize| {
        let (bx, by) = (i % cols, i / cols);
        let (mut xs, mut ys) = (Vec::with_capacity(9), Vec::with_capacity(9));
        for ny in by.saturating_sub(1)..(by + 2).min(rows) {
            for nx in bx.saturating_sub(1)..(bx + 2).min(cols) {
                let m = found[ny * cols + nx];
                xs.push(m.dx);
                ys.push(m.dy);
            }
        }
        xs.sort_unstable();
        ys.sort_unstable();
        let (dx, dy) = (xs[xs.len() / 2], ys[ys.len() / 2]);
        if (dx, dy) == (found[i].dx, found[i].dy) {
            return found[i];
        }
        let block = (bx * BLOCK, by * BLOCK, BLOCK);
        let sad = sad(centre.full(), other.full(), block, (dx, dy), u32::MAX);
        Motion { dx, dy, sad }
    };
    #[cfg(feature = "parallel")]
    return (0..rows * cols).into_par_iter().map(smooth).collect();
    #[cfg(not(feature = "parallel"))]
    (0..rows * cols).map(smooth).collect()
}

/// The weight table for the knee `t` (levels): index `difference + 255`.
fn weight_table(t: f32) -> [i32; 511] {
    let mut table = [0i32; 511];
    for (index, slot) in table.iter_mut().enumerate() {
        let a = (index as i32 - 255).unsigned_abs() as f32;
        *slot = if a < t {
            FULL
        } else if a < 3.0 * t {
            ((3.0 * t - a) * FULL as f32 / (2.0 * a)) as i32
        } else {
            0
        };
    }
    table
}

/// The limit of a block for its SAD `sad` and the cap `cap`.
fn block_limit(sad: u32, cap: f64) -> i32 {
    let (s, c) = (f64::from(sad), cap);
    if s < c {
        (f64::from(FULL) * (c * c - s * s) / (c * c + s * s)) as i32
    } else {
        0
    }
}

/// The cap of a frame at `distance` from the centre of a window with `reach` as its largest distance, for the knee `t`.
fn frame_cap(t: f32, distance: usize, reach: usize) -> f64 {
    let x = if distance < 2 || reach < 2 {
        0.0
    } else {
        let d = distance.min(reach);
        (1.0 - (((d - 1) as f64) * std::f64::consts::PI / ((reach - 1) as f64)).cos()) / 2.0
    };
    // The SAD of a block of 16 x 16 pixels with a mean absolute difference of t is 256 t.
    f64::from(t) * (BLOCK * BLOCK) as f64 * (NEAR_CAP * (1.0 - x) + x)
}

/// What the stack needs of one other frame.
struct Neighbour<'a> {
    frame: &'a Frame,
    motion: Vec<Motion>,
    cap: f64,
}

/// What the stack uses of one other frame for one block: its plane, the shift of the block, whether the shifted
/// block is inside the plane, and the limit of the weights.
#[derive(Clone, Copy)]
struct Entry<'a> {
    plane: &'a [u8],
    dx: i32,
    dy: i32,
    inside: bool,
    limit: i32,
}

impl Entry<'_> {
    const EMPTY: Entry<'static> = Entry {
        plane: &[],
        dx: 0,
        dy: 0,
        inside: true,
        limit: 0,
    };
}

/// The weighted mean of the pixels of one plane.
struct Stack<'a> {
    width: usize,
    height: usize,
    /// The size of the block in this plane, and the shift divisor (1 for luma, 2 for chroma).
    block: usize,
    divisor: i32,
    cols: usize,
    neighbours: &'a [Neighbour<'a>],
    plane_of: fn(&Frame) -> &[u8],
    table: &'a [i32; 511],
    cap_factor: f64,
    limit: i32,
}

impl Stack<'_> {
    /// Fills the rows `by * block ..` of `out` for one row of blocks.
    fn row(&self, by: usize, centre: &[u8], out: &mut [u8]) {
        let (w, h, bs) = (self.width, self.height, self.block);
        let y0 = by * bs;
        let y1 = (y0 + bs).min(h);
        for bx in 0..self.cols {
            let x0 = bx * bs;
            let x1 = (x0 + bs).min(w);
            // For this block: the planes, the shifts and the limit of each other frame.
            let mut blocks = [Entry::EMPTY; 2 * RADIUS];
            let mut used = 0;
            for n in self.neighbours {
                let m = n.motion[by * self.cols + bx];
                let limit = block_limit(m.sad, n.cap * self.cap_factor);
                if limit > 0 {
                    let (dx, dy) = (m.dx / self.divisor, m.dy / self.divisor);
                    let inside = x0 as i32 + dx >= 0
                        && y0 as i32 + dy >= 0
                        && x1 as i32 + dx <= w as i32
                        && y1 as i32 + dy <= h as i32;
                    blocks[used] = Entry {
                        plane: (self.plane_of)(n.frame),
                        dx,
                        dy,
                        inside,
                        limit,
                    };
                    used += 1;
                }
            }
            for y in y0..y1 {
                for x in x0..x1 {
                    let c = i32::from(centre[y * w + x]);
                    let (mut sum_w, mut sum_v) = (FULL, FULL * c);
                    for e in &blocks[..used] {
                        let (nx, ny) = if e.inside {
                            ((x as i32 + e.dx) as usize, (y as i32 + e.dy) as usize)
                        } else {
                            (
                                (x as i32 + e.dx).clamp(0, w as i32 - 1) as usize,
                                (y as i32 + e.dy).clamp(0, h as i32 - 1) as usize,
                            )
                        };
                        let v = i32::from(e.plane[ny * w + nx]);
                        let weight = self.table[(v - c + 255) as usize].min(e.limit);
                        sum_w += weight;
                        sum_v += weight * v;
                    }
                    let mean = (sum_v + sum_w / 2) / sum_w;
                    out[(y - y0) * w + x] = mean.clamp(c - self.limit, c + self.limit) as u8;
                }
            }
        }
    }
}

/// The denoise of a video: push the frames in order, and take the filtered frames in the same order.
///
/// The filtered frame n is ready when the frame n + [`RADIUS`] has been pushed, and the last frames are ready after
/// [`Denoiser::finish`]. The frames are planar YUV 4:2:0 (`width x height` of Y, then U, then V).
pub struct Denoiser {
    width: usize,
    height: usize,
    settings: DenoiseSettings,
    frames: VecDeque<Frame>,
    /// The index of `frames[0]`, and of the next frame to give.
    first: usize,
    next: usize,
    pushed: usize,
    ended: bool,
    #[cfg(feature = "gpu")]
    gpu: Option<gpu::Gpu>,
    /// Why the processor filters the frames, when there is no GPU.
    gpu_reason: Option<String>,
}

impl Denoiser {
    /// A denoise for frames of `width` x `height` pixels. `strength` multiplies the knee and the limit; 1 is the
    /// setting of the library.
    pub fn new(width: usize, height: usize, strength: f32) -> Result<Denoiser> {
        Denoiser::with_strength(width, height, strength, None)
    }

    /// A denoise for frames of `width` x `height` pixels with `settings` (default: the setting of the library) and
    /// the knee and the limit multiplied by `strength`.
    pub fn with_strength(
        width: usize,
        height: usize,
        strength: f32,
        settings: Option<DenoiseSettings>,
    ) -> Result<Denoiser> {
        Denoiser::with_gpu(width, height, strength, settings, GpuMode::Auto)
    }

    /// As [`Denoiser::with_strength`], with the use of the GPU (see [`GpuMode`]).
    pub fn with_gpu(
        width: usize,
        height: usize,
        strength: f32,
        settings: Option<DenoiseSettings>,
        gpu: GpuMode,
    ) -> Result<Denoiser> {
        if !(strength > 0.0 && strength <= 16.0) {
            return invalid("the strength of the denoise must be more than 0 and at most 16");
        }
        Denoiser::build(
            width,
            height,
            settings.unwrap_or_default().scaled(strength),
            gpu,
        )
    }

    /// A denoise for frames of `width` x `height` pixels with `settings`. With the feature `gpu`, it runs on the GPU
    /// when there is one and the environment variable `INSTA360_STITCH_NO_GPU` is not set (see [`Denoiser::gpu`]).
    /// The result is the same to the byte.
    pub fn with_settings(
        width: usize,
        height: usize,
        settings: DenoiseSettings,
    ) -> Result<Denoiser> {
        Denoiser::build(width, height, settings, GpuMode::Auto)
    }

    fn build(
        width: usize,
        height: usize,
        settings: DenoiseSettings,
        mode: GpuMode,
    ) -> Result<Denoiser> {
        if width < 4 * BLOCK
            || height < 4 * BLOCK
            || !width.is_multiple_of(2)
            || !height.is_multiple_of(2)
        {
            return invalid(format!("the denoise needs an even frame size of at least {} pixels, not {width} x {height}", 4 * BLOCK));
        }
        if !(settings.knee > 0.0 && settings.knee.is_finite() && settings.limit >= 1) {
            return invalid(format!("the denoise settings are not valid: {settings:?}"));
        }
        #[cfg(feature = "gpu")]
        let (gpu, gpu_reason) = if mode == GpuMode::Off {
            (None, Some(crate::GPU_OFF.to_string()))
        } else if std::env::var_os("INSTA360_STITCH_NO_GPU").is_some() {
            (None, Some("INSTA360_STITCH_NO_GPU is set".to_string()))
        } else {
            match gpu::Gpu::new(
                width,
                height,
                &weight_table(settings.knee),
                limits(settings),
                false,
            ) {
                Ok(gpu) => (Some(gpu), None),
                Err(fail) => (None, Some(fail.to_string())),
            }
        };
        #[cfg(not(feature = "gpu"))]
        let gpu_reason = Some(match mode {
            GpuMode::Off => crate::GPU_OFF.to_string(),
            GpuMode::Auto => "the library is built without the feature gpu".to_string(),
        });
        Ok(Denoiser {
            width,
            height,
            settings,
            frames: VecDeque::new(),
            first: 0,
            next: 0,
            pushed: 0,
            ended: false,
            #[cfg(feature = "gpu")]
            gpu,
            gpu_reason,
        })
    }

    /// Why the processor filters the frames (see [`Denoiser::gpu`]), or `None` when a GPU filters them.
    pub fn gpu_reason(&self) -> Option<&str> {
        self.gpu_reason.as_deref()
    }

    /// The name of the GPU that filters the frames, or `None` when the processor filters them.
    pub fn gpu(&self) -> Option<&str> {
        #[cfg(feature = "gpu")]
        return self.gpu.as_ref().map(|gpu| gpu.name());
        #[cfg(not(feature = "gpu"))]
        None
    }

    /// The number of bytes of a frame.
    pub fn frame_bytes(&self) -> usize {
        self.width * self.height * 3 / 2
    }

    /// Adds the next frame. If a filtered frame is ready, it replaces the content of `out` and the result is `true`.
    pub fn push(&mut self, frame: &[u8], out: &mut Vec<u8>) -> Result<bool> {
        if self.ended {
            return invalid("the denoise has finished, or it stopped after a GPU error");
        }
        if frame.len() != self.frame_bytes() {
            return invalid(format!(
                "the frame has {} bytes, not {}",
                frame.len(),
                self.frame_bytes()
            ));
        }
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &mut self.gpu {
            if let Err(e) = gpu.push(self.pushed, frame) {
                // The GPU has a part of the frames: the processor cannot go on in their place.
                self.ended = true;
                return Err(e);
            }
        }
        if self.gpu().is_none() {
            self.frames
                .push_back(Frame::new(frame, self.width, self.height));
        }
        self.pushed += 1;
        if self.next + RADIUS < self.pushed {
            self.filter(out)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Gives the next filtered frame after the last frame has been pushed. The result is `false` when there is none.
    pub fn finish(&mut self, out: &mut Vec<u8>) -> Result<bool> {
        self.ended = true;
        if self.next < self.pushed {
            self.filter(out)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Pushes `frame`, or finishes for `None`, and gives the filtered frame when one is ready. This is the step of
    /// the bindings, which give each frame as a new buffer.
    pub fn step(&mut self, frame: Option<&[u8]>) -> Result<Option<Vec<u8>>> {
        let mut out = Vec::new();
        let ready = match frame {
            Some(frame) => self.push(frame, &mut out)?,
            None => self.finish(&mut out)?,
        };
        Ok(ready.then_some(out))
    }

    fn filter(&mut self, out: &mut Vec<u8>) -> Result<()> {
        let c = self.next;
        let (start, end) = (c.saturating_sub(RADIUS), (c + RADIUS + 1).min(self.pushed));
        let reach = (c - start).max(end - c - 1);
        let window: Vec<usize> = (start..end).collect();
        let (t, (limit, chroma_limit)) = (self.settings.knee, limits(self.settings));
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &mut self.gpu {
            let neighbours: Vec<(usize, f64, f64)> = window
                .iter()
                .filter(|&&i| i != c)
                .map(|&i| {
                    let cap = frame_cap(t, i.abs_diff(c), reach);
                    (i, cap, cap * CHROMA_CAP)
                })
                .collect();
            if let Err(e) = gpu.filter(c, &neighbours, out) {
                // The next push would write over a frame of this window (the ring has no spare slot): stop.
                self.ended = true;
                return Err(e);
            }
            self.next += 1;
            return Ok(());
        }
        let table = weight_table(t);
        let centre = &self.frames[c - self.first];
        let (w, h) = (self.width, self.height);
        let neighbours: Vec<Neighbour> = window
            .iter()
            .filter(|&&i| i != c)
            .map(|&i| {
                let frame = &self.frames[i - self.first];
                Neighbour {
                    frame,
                    motion: flow(centre, frame),
                    cap: frame_cap(t, i.abs_diff(c), reach),
                }
            })
            .collect();
        out.clear();
        out.resize(self.frame_bytes(), 0);
        let (luma, chroma) = out.split_at_mut(w * h);
        let (cols, rows) = (w.div_ceil(BLOCK), h.div_ceil(BLOCK));
        let stack = |size: usize,
                     divisor: i32,
                     plane_of: fn(&Frame) -> &[u8],
                     cap_factor: f64,
                     limit: i32,
                     width: usize,
                     height: usize| Stack {
            width,
            height,
            block: size,
            divisor,
            cols,
            neighbours: &neighbours,
            plane_of,
            table: &table,
            cap_factor,
            limit,
        };
        let luma_stack = stack(BLOCK, 1, y_of, 1.0, limit, w, h);
        let u_stack = stack(BLOCK / 2, 2, u_of, CHROMA_CAP, chroma_limit, w / 2, h / 2);
        let v_stack = stack(BLOCK / 2, 2, v_of, CHROMA_CAP, chroma_limit, w / 2, h / 2);
        let (u_out, v_out) = chroma.split_at_mut(w * h / 4);
        run_rows(&luma_stack, &centre.y, luma, rows);
        run_rows(&u_stack, &centre.u, u_out, rows);
        run_rows(&v_stack, &centre.v, v_out, rows);
        self.next += 1;
        while self.first + RADIUS < self.next {
            self.frames.pop_front();
            self.first += 1;
        }
        Ok(())
    }
}

/// The limits of the change of a luma and of a chroma pixel.
fn limits(settings: DenoiseSettings) -> (i32, i32) {
    let limit = settings.limit;
    let chroma = ((limit as f32 * CHROMA_LIMIT).round() as i32).max(1);
    // A pixel cannot change by more than 255, so a larger limit gives the same result (and no overflow).
    (limit.min(255), chroma.min(255))
}

fn y_of(frame: &Frame) -> &[u8] {
    &frame.y
}

fn u_of(frame: &Frame) -> &[u8] {
    &frame.u
}

fn v_of(frame: &Frame) -> &[u8] {
    &frame.v
}

/// Runs the stack for all rows of blocks. A row of blocks writes `block` rows of the plane.
fn run_rows(stack: &Stack, centre: &[u8], out: &mut [u8], rows: usize) {
    let band = stack.block * stack.width;
    // A row of blocks writes only its own rows, also the shorter last chunk.
    let task = |(by, chunk): (usize, &mut [u8])| stack.row(by, centre, chunk);
    #[cfg(feature = "parallel")]
    out.par_chunks_mut(band)
        .enumerate()
        .take(rows)
        .for_each(task);
    #[cfg(not(feature = "parallel"))]
    out.chunks_mut(band).enumerate().take(rows).for_each(task);
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 128;
    const H: usize = 96;

    /// A small generator of noise and a smooth test image with texture.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f32) / (1u64 << 31) as f32
        }
        /// About normal with standard deviation 1 (sum of 12 uniform numbers).
        fn normal(&mut self) -> f32 {
            (0..12).map(|_| self.next()).sum::<f32>() - 6.0
        }
    }

    fn scene(shift: i32) -> Vec<f32> {
        (0..W * H)
            .map(|i| {
                let (x, y) = ((i % W) as i32 - shift, (i / W) as i32);
                100.0
                    + 40.0 * ((x as f32) * 0.21).sin() * ((y as f32) * 0.17).cos()
                    + 0.4 * x as f32
            })
            .collect()
    }

    fn frame_of(luma: &[f32], noise: f32, rng: &mut Rng) -> Vec<u8> {
        let mut bytes: Vec<u8> = luma
            .iter()
            .map(|v| (v + noise * rng.normal()).round().clamp(0.0, 255.0) as u8)
            .collect();
        bytes.extend(std::iter::repeat_n(128u8, W * H / 2));
        bytes
    }

    fn run(frames: &[Vec<u8>], strength: f32) -> Vec<Vec<u8>> {
        run_with(Denoiser::new(W, H, strength).unwrap(), frames)
    }

    fn run_with(mut denoiser: Denoiser, frames: &[Vec<u8>]) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        let mut result = Vec::new();
        for frame in frames {
            if denoiser.push(frame, &mut out).unwrap() {
                result.push(out.clone());
            }
        }
        while denoiser.finish(&mut out).unwrap() {
            result.push(out.clone());
        }
        result
    }

    fn rms(a: &[u8], b: &[f32]) -> f32 {
        (a.iter()
            .zip(b)
            .map(|(x, y)| (f32::from(*x) - y).powi(2))
            .sum::<f32>()
            / a.len() as f32)
            .sqrt()
    }

    #[test]
    fn the_weight_table_is_full_below_the_knee_and_zero_from_three_times_the_knee() {
        let table = weight_table(10.0);
        assert_eq!(table[255], FULL);
        assert_eq!(table[255 + 9], FULL);
        assert_eq!(table[255 + 10], FULL);
        assert!(table[255 + 20] > 0 && table[255 + 20] < FULL);
        assert_eq!(table[255 + 30], 0);
        assert_eq!(table[255 - 40], 0);
        assert!(table.windows(2).take(255).all(|p| p[0] <= p[1]));
    }

    #[test]
    fn the_limit_of_a_block_falls_from_256_to_0_at_the_cap() {
        assert_eq!(block_limit(0, 1000.0), 256);
        assert_eq!(block_limit(1000, 1000.0), 0);
        assert_eq!(block_limit(5000, 1000.0), 0);
        assert!(block_limit(500, 1000.0) > 100 && block_limit(500, 1000.0) < 256);
    }

    #[test]
    fn the_nearest_frames_get_a_higher_cap_than_the_farthest() {
        let near = frame_cap(8.0, 1, 3);
        let far = frame_cap(8.0, 3, 3);
        assert!((near / far - NEAR_CAP).abs() < 1e-9);
        assert_eq!(frame_cap(8.0, 2, 3), frame_cap(8.0, 2, 3));
        assert!(near > frame_cap(8.0, 2, 3) && frame_cap(8.0, 2, 3) > far);
    }

    #[test]
    fn every_frame_comes_out_once_in_order() {
        let mut rng = Rng(1);
        let clean = scene(0);
        for count in [1usize, 2, 4, 9] {
            let frames: Vec<Vec<u8>> = (0..count)
                .map(|_| frame_of(&clean, 2.0, &mut rng))
                .collect();
            assert_eq!(run(&frames, 1.0).len(), count);
        }
    }

    #[test]
    fn a_static_noisy_scene_gets_less_noise_and_the_same_brightness() {
        let mut rng = Rng(7);
        let clean = scene(0);
        let frames: Vec<Vec<u8>> = (0..9).map(|_| frame_of(&clean, 4.0, &mut rng)).collect();
        let result = run(&frames, 1.0);
        let before = rms(&frames[4][..W * H], &clean);
        let after = rms(&result[4][..W * H], &clean);
        assert!(after < 0.75 * before, "noise {before} -> {after}");
        let mean =
            |a: &[u8]| a[..W * H].iter().map(|v| f32::from(*v)).sum::<f32>() / (W * H) as f32;
        assert!((mean(&result[4]) - mean(&frames[4])).abs() < 0.5);
    }

    #[test]
    fn a_still_noisy_scene_gets_nearly_the_noise_of_the_mean_of_7_frames() {
        // The search must not choose shifts that only match the noise: the average of such blocks keeps the noise.
        // As in a stitched frame, the noise is correlated over a few pixels: the mean of 3 x 3 pixels of white noise.
        let mut rng = Rng(23);
        let clean = scene(0);
        let frames: Vec<Vec<u8>> = (0..9)
            .map(|_| {
                let white: Vec<f32> = (0..W * H).map(|_| rng.normal()).collect();
                let mut bytes: Vec<u8> = (0..W * H)
                    .map(|i| {
                        let (x, y) = ((i % W) as i32, (i / W) as i32);
                        let mut sum = 0.0;
                        for (dx, dy) in (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (dx, dy))) {
                            let (nx, ny) = (
                                (x + dx).clamp(0, W as i32 - 1),
                                (y + dy).clamp(0, H as i32 - 1),
                            );
                            sum += white[ny as usize * W + nx as usize];
                        }
                        // The mean of 9 values has a standard deviation of 1/3: this gives 4 levels.
                        (clean[i] + 4.0 * sum / 3.0).round().clamp(0.0, 255.0) as u8
                    })
                    .collect();
                bytes.extend(std::iter::repeat_n(128u8, W * H / 2));
                bytes
            })
            .collect();
        let result = run(&frames, 3.0);
        let mean: Vec<u8> = (0..W * H)
            .map(|i| ((1..8).map(|k| f32::from(frames[k][i])).sum::<f32>() / 7.0).round() as u8)
            .collect();
        let (after, ideal) = (rms(&result[4][..W * H], &clean), rms(&mean, &clean));
        assert!(
            after < 1.1 * ideal,
            "noise {after}, mean of 7 frames {ideal}"
        );
    }

    #[test]
    fn a_moving_scene_is_averaged_along_the_motion() {
        let mut rng = Rng(11);
        let frames: Vec<Vec<u8>> = (0..9)
            .map(|i| frame_of(&scene(3 * i), 4.0, &mut rng))
            .collect();
        let result = run(&frames, 1.0);
        let clean = scene(12);
        let (before, after) = (
            rms(&frames[4][..W * H], &clean),
            rms(&result[4][..W * H], &clean),
        );
        assert!(after < 0.85 * before, "noise {before} -> {after}");
    }

    #[test]
    fn a_frame_that_does_not_match_gets_no_weight() {
        let mut rng = Rng(13);
        let clean = scene(0);
        let other: Vec<f32> = clean.iter().map(|v| 255.0 - v).collect();
        let mut frames: Vec<Vec<u8>> = (0..7).map(|_| frame_of(&clean, 3.0, &mut rng)).collect();
        frames[5] = frame_of(&other, 3.0, &mut rng);
        let result = run(&frames, 1.0);
        // The frame 5 is from another scene. The result of frame 3 must not carry it.
        assert!(rms(&result[3][..W * H], &clean) < rms(&frames[3][..W * H], &clean));
    }

    #[test]
    fn the_result_stays_within_the_limit_of_the_original() {
        let mut rng = Rng(17);
        let clean = scene(0);
        let frames: Vec<Vec<u8>> = (0..7).map(|_| frame_of(&clean, 6.0, &mut rng)).collect();
        let result = run(&frames, 1.0);
        let limit = LIMIT;
        let worst = result[3][..W * H]
            .iter()
            .zip(&frames[3][..W * H])
            .map(|(a, b)| (i32::from(*a) - i32::from(*b)).abs())
            .max()
            .unwrap();
        assert!(worst <= limit, "worst change {worst}, limit {limit}");
    }

    #[test]
    fn the_flow_finds_a_shift_of_a_block() {
        let mut rng = Rng(19);
        let a = Frame::new(&frame_of(&scene(0), 0.0, &mut rng), W, H);
        let b = Frame::new(&frame_of(&scene(6), 0.0, &mut rng), W, H);
        let motion = flow(&a, &b);
        // The scene moves 6 pixels to the right, thus the pixel x of the first frame is at x + 6 in the other frame.
        let inner = &motion[W / BLOCK + 2];
        assert_eq!((inner.dx, inner.dy), (6, 0), "{inner:?}");
        assert!(inner.sad < 300);
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn the_gpu_gives_the_bytes_of_the_processor() {
        // An odd number of blocks and of level pixels on each side, a size of the frame that is not a multiple of 4
        // bytes, motion in x and y, texture in all planes, and a frame of another scene (limit 0).
        const WIDTH: usize = 362;
        const HEIGHT: usize = 202;
        const SIDE: usize = 1024;
        let mut rng = Rng(5);
        let raw: Vec<f32> = (0..SIDE * SIDE).map(|_| rng.normal()).collect();
        let texture = |x: i32, y: i32| -> f32 {
            let mut sum = 0.0;
            for d in 0..9 {
                let sx = (x + d % 3).rem_euclid(SIDE as i32) as usize;
                let sy = (y + d / 3).rem_euclid(SIDE as i32) as usize;
                sum += raw[sy * SIDE + sx];
            }
            sum / 9.0
        };
        // 16 frames: the GPU writes slots 0 and 1 three times and the other slots two times.
        let frames: Vec<Vec<u8>> = (0..16)
            .map(|i| {
                let (sx, sy) = (3 * i, 2 * i - 7 + if i == 6 { 400 } else { 0 });
                let mut bytes = Vec::with_capacity(WIDTH * HEIGHT * 3 / 2);
                for y in 0..HEIGHT as i32 {
                    for x in 0..WIDTH as i32 {
                        let v = 128.0 + 100.0 * texture(x - sx, y - sy) + 3.0 * rng.normal();
                        bytes.push(v.round().clamp(0.0, 255.0) as u8);
                    }
                }
                for offset in [500, 700] {
                    for y in 0..HEIGHT as i32 / 2 {
                        for x in 0..WIDTH as i32 / 2 {
                            let v = 128.0
                                + 40.0 * texture(2 * x - sx + offset, 2 * y - sy)
                                + 2.0 * rng.normal();
                            bytes.push(v.round().clamp(0.0, 255.0) as u8);
                        }
                    }
                }
                bytes
            })
            .collect();
        let studio = DenoiseSettings::studio(None, 5760, false, 30.0, Some(1600)).scaled(3.0);
        for settings in [DenoiseSettings::default(), studio] {
            let mut cpu = Denoiser::with_settings(WIDTH, HEIGHT, settings).unwrap();
            cpu.gpu = None;
            let mut on_gpu = Denoiser::with_settings(WIDTH, HEIGHT, settings).unwrap();
            // A GPU whose setup fails (for example a shader that does not compile) fails the test.
            on_gpu.gpu = match gpu::Gpu::new(
                WIDTH,
                HEIGHT,
                &weight_table(settings.knee),
                limits(settings),
                true,
            ) {
                Ok(gpu) => Some(gpu),
                Err(gpu::Fail::Unavailable(reason)) => {
                    eprintln!("no GPU ({reason}): the test of the GPU denoise did not run");
                    return;
                }
                Err(fail) => panic!("{fail}"),
            };
            let name = on_gpu.gpu().unwrap();
            eprintln!("GPU: {name}");
            let (a, b) = (run_with(cpu, &frames), run_with(on_gpu, &frames));
            assert_eq!(a.len(), b.len());
            for (index, (a, b)) in a.iter().zip(&b).enumerate() {
                if let Some(at) = a.iter().zip(b).position(|(x, y)| x != y) {
                    panic!(
                        "{settings:?}: frame {index}, byte {at} (of {}): processor {}, GPU {}",
                        a.len(),
                        a[at],
                        b[at]
                    );
                }
            }
        }
    }

    #[test]
    fn the_denoiser_gives_the_gpu_or_the_reason_for_the_processor() {
        let denoiser = Denoiser::new(64, 64, 1.0).unwrap();
        eprintln!(
            "GPU {:?}, reason {:?}",
            denoiser.gpu(),
            denoiser.gpu_reason()
        );
        assert_ne!(denoiser.gpu().is_some(), denoiser.gpu_reason().is_some());
    }

    #[test]
    fn the_denoiser_with_the_gpu_off_uses_the_processor() {
        let denoiser = Denoiser::with_gpu(64, 64, 1.0, None, GpuMode::Off).unwrap();
        assert!(denoiser.gpu().is_none());
        assert_eq!(denoiser.gpu_reason(), Some(crate::GPU_OFF));
        assert!(Denoiser::with_gpu(64, 64, 0.0, None, GpuMode::Off).is_err());
    }

    #[test]
    fn the_flow_finds_a_large_shift_through_the_levels() {
        // 24 pixels: more than the search at the half size reaches from no shift. The frame is large enough for 3
        // levels, and the texture is random (no period).
        const WIDTH: usize = 512;
        const HEIGHT: usize = 256;
        const PAD: usize = 32;
        let mut rng = Rng(23);
        let raw: Vec<f32> = (0..(WIDTH + 2 * PAD) * HEIGHT)
            .map(|_| rng.normal())
            .collect();
        // A 3 x 3 mean gives a texture that a search at a smaller size still sees.
        let texture = |x: usize, y: usize| -> f32 {
            let mut sum = 0.0;
            for (dx, dy) in [
                (0, 0),
                (1, 0),
                (2, 0),
                (0, 1),
                (1, 1),
                (2, 1),
                (0, 2),
                (1, 2),
                (2, 2),
            ] {
                let (sx, sy) = ((x + dx).min(WIDTH + 2 * PAD - 1), (y + dy).min(HEIGHT - 1));
                sum += raw[sy * (WIDTH + 2 * PAD) + sx];
            }
            sum / 9.0
        };
        let frame = |shift: usize| {
            let mut bytes: Vec<u8> = (0..WIDTH * HEIGHT)
                .map(|i| {
                    (128.0 + 120.0 * texture(i % WIDTH + PAD - shift, i / WIDTH)).clamp(0.0, 255.0)
                        as u8
                })
                .collect();
            bytes.extend(std::iter::repeat_n(128u8, WIDTH * HEIGHT / 2));
            Frame::new(&bytes, WIDTH, HEIGHT)
        };
        let motion = flow(&frame(0), &frame(24));
        let cols = WIDTH / BLOCK;
        for index in [5 * cols + 10, 8 * cols + 12, 10 * cols + 20] {
            let m = &motion[index];
            assert_eq!((m.dx, m.dy), (24, 0), "block {index}: {m:?}");
        }
    }

    #[test]
    fn a_strong_setting_of_a_high_iso_is_valid() {
        // ISO 5000 (knee 28.1) with the largest strength of the CLI: a knee above 255 gives every near pixel the
        // full weight, and the filter still works.
        let settings = DenoiseSettings::studio(None, 7680, true, 30.0, Some(5000)).scaled(16.0);
        assert!(settings.knee > 255.0);
        assert!(Denoiser::with_settings(W, H, settings).is_ok());
        assert!(Denoiser::with_settings(
            W,
            H,
            DenoiseSettings {
                knee: f32::INFINITY,
                limit: 4
            }
        )
        .is_err());
    }

    #[test]
    fn the_studio_setting_follows_the_mode_the_size_and_the_iso() {
        let s = |mode: Option<u64>, long_side: usize, hdr_off: bool, fps: f64, iso: Option<u32>| {
            DenoiseSettings::studio(mode.map(SubMediaType::from), long_side, hdr_off, fps, iso)
        };
        let knee = |v: i32| v as f32 / 64.0;
        // A normal 8K video with automatic exposure: the values of the lowest ISO.
        assert_eq!(
            s(Some(0), 7680, true, 30.0, None),
            DenoiseSettings {
                knee: knee(600),
                limit: 4,
            }
        );
        // PUREVIDEO: the smallest knee.
        assert_eq!(
            s(Some(20), 7680, true, 30.0, None),
            DenoiseSettings {
                knee: knee(400),
                limit: 4,
            }
        );
        // 5.7K: the strongest knee only with the HDR off; 4K and 5.7K with HDR are 100 lower.
        assert_eq!(s(Some(0), 5760, true, 24.0, None).knee, knee(600));
        assert_eq!(s(Some(6), 5760, false, 60.0, None).knee, knee(500));
        assert_eq!(s(None, 3840, true, 120.0, None).knee, knee(500));
        // A 5.7K timelapse and an unknown mode are 200 lower.
        assert_eq!(s(Some(2), 5760, true, 30.0, None).knee, knee(400));
        assert_eq!(s(Some(1), 2880, true, 120.0, None).knee, knee(400));
        // Between two ISO values, linear and rounded; above the last value, the last values.
        let i = |iso| s(Some(0), 7680, true, 30.0, Some(iso));
        assert_eq!((i(1900).knee, i(1900).limit), (knee(1300), 15));
        assert_eq!((i(300).knee, i(300).limit), (knee(850), 9));
        assert_eq!((i(6400).knee, i(6400).limit), (knee(1800), 20));
        assert_eq!(i(100), i(50));
        let scaled = i(100).scaled(2.0);
        assert_eq!((scaled.knee, scaled.limit), (knee(1200), 8));
    }

    #[test]
    fn a_limit_above_255_filters_like_the_limit_255() {
        // A limit of 255 or more lets every change through, so a larger limit does not change the result.
        let mut rng = Rng(23);
        let clean = scene(0);
        let frames: Vec<Vec<u8>> = (0..5).map(|_| frame_of(&clean, 6.0, &mut rng)).collect();
        let with = |limit| {
            let settings = DenoiseSettings { knee: KNEE, limit };
            run_with(Denoiser::with_settings(W, H, settings).unwrap(), &frames)
        };
        assert_eq!(with(i32::MAX), with(510));
    }

    #[test]
    fn the_strength_is_checked_also_with_other_settings() {
        let settings = Some(DenoiseSettings::default());
        assert!(Denoiser::with_strength(W, H, 1.0, settings).is_ok());
        for strength in [0.0, -1.0, f32::NAN, 17.0, 1e30] {
            assert!(Denoiser::with_strength(W, H, strength, settings).is_err());
        }
    }

    #[test]
    fn the_constructor_refuses_a_wrong_size_or_strength() {
        assert!(Denoiser::new(30, 96, 1.0).is_err());
        assert!(Denoiser::new(128, 95, 1.0).is_err());
        assert!(Denoiser::new(128, 96, 0.0).is_err());
        let mut denoiser = Denoiser::new(128, 96, 1.0).unwrap();
        assert!(denoiser.push(&[0u8; 10], &mut Vec::new()).is_err());
    }
}
