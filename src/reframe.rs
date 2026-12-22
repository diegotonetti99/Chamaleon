//! Flat views of an equirectangular frame.
//!
//! The projection is a general Panini projection: the picture shows a cylinder around the camera from a point behind its
//! axis. Without a distance it is rectilinear: all lines stay straight, and objects at the sides become wide. At the
//! distance 1, objects at the height of the camera keep their shape, and level lines above and below it are curves.
//!
//! Frames are planar YUV 4:2:0, 8 bit. A direction has x to the right, y up and z forward (the centre of the
//! equirectangular image).

use rayon::prelude::*;

pub const MIN_FOV: f32 = 20.0;
pub const MAX_FOV: f32 = 140.0;

/// The virtual camera. All angles are in degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    /// Positive turns right.
    pub yaw: f32,
    /// Positive looks up.
    pub pitch: f32,
    /// Positive turns the camera clockwise.
    pub roll: f32,
    /// Horizontal field of view.
    pub fov: f32,
    /// How much objects at the sides keep their shape, from 0 (rectilinear) to 1.
    pub natural: f32,
}

impl Default for View {
    fn default() -> Self {
        View { yaw: 0.0, pitch: 0.0, roll: 0.0, fov: 90.0, natural: 0.0 }
    }
}

/// The same angle from -180 to 180 degrees.
pub fn wrap(angle: f64) -> f64 {
    (angle + 180.0).rem_euclid(360.0) - 180.0
}

impl View {
    /// Wraps the yaw and the roll, and limits the pitch and the field of view.
    pub fn normalized(self) -> Self {
        View {
            yaw: wrap(self.yaw as f64) as f32,
            pitch: self.pitch.clamp(-90.0, 90.0),
            roll: wrap(self.roll as f64) as f32,
            fov: self.fov.clamp(MIN_FOV, MAX_FOV),
            natural: self.natural.clamp(0.0, 1.0),
        }
    }

    /// sin(h) / (natural + cos(h)), with half of the field of view h.
    pub fn edge(&self) -> f32 {
        let (sin, cos) = (self.fov.to_radians() / 2.0).sin_cos();
        sin / (self.natural + cos)
    }

    /// Half of the width of the picture, at the distance 1 from the camera.
    fn half_width(&self) -> f32 {
        self.edge() * (1.0 + self.natural)
    }

    /// The vertical field of view in degrees for a picture of this aspect ratio (width / height).
    pub fn vertical_fov(&self, aspect: f32) -> f32 {
        2.0 * (self.half_width() / aspect).atan().to_degrees()
    }

    pub fn camera(&self, width: usize, height: usize) -> Camera {
        let (sy, cy) = self.yaw.to_radians().sin_cos();
        let (sp, cp) = self.pitch.to_radians().sin_cos();
        let (sr, cr) = self.roll.to_radians().sin_cos();
        // The camera axes in the world: roll about the view axis, then pitch, then yaw.
        let right0 = [cy, 0.0, -sy];
        let up0 = [-sp * sy, cp, -sp * cy];
        let forward = [cp * sy, sp, cp * cy];
        let mix = |a: [f32; 3], x: f32, b: [f32; 3], y: f32| std::array::from_fn(|i| a[i] * x + b[i] * y);
        Camera {
            right: mix(right0, cr, up0, -sr),
            up: mix(up0, cr, right0, sr),
            forward,
            // Pixels to the image plane at distance 1.
            scale: self.half_width() * 2.0 / width as f32,
            natural: self.natural,
            centre: [width as f32 / 2.0, height as f32 / 2.0],
        }
    }

    /// The camera for the shaders, column by column: the vectors to the right and to the upper edge of
    /// the picture, and forward. The shaders also need `natural` and [`View::edge`].
    pub fn matrix(&self, aspect: f32) -> [f32; 9] {
        let camera = self.camera(2, 2);
        let mut m = [0.0; 9];
        for i in 0..3 {
            m[i] = camera.right[i] * camera.scale;
            m[3 + i] = camera.up[i] * camera.scale / aspect;
            m[6 + i] = camera.forward[i];
        }
        m
    }

    /// The equirectangular width that has enough detail for a flat picture of `width` pixels, but not much more:
    /// more would alias, because the flat view then skips source pixels.
    pub fn source_width(&self, width: usize) -> usize {
        let focal = width as f32 / 2.0 / self.half_width();
        (focal * std::f32::consts::TAU * 1.5) as usize
    }
}

/// A [`View`] for one picture size.
pub struct Camera {
    right: [f32; 3],
    up: [f32; 3],
    forward: [f32; 3],
    scale: f32,
    natural: f32,
    centre: [f32; 2],
}

impl Camera {
    /// The position (0..1, 0..1) in the equirectangular image for a point of the picture, in pixels from its top
    /// left corner. The centre of the first pixel is (0.5, 0.5).
    #[inline]
    pub fn project(&self, x: f32, y: f32) -> (f32, f32) {
        use std::f32::consts::{PI, TAU};
        let (a, b) = ((x - self.centre[0]) * self.scale, (self.centre[1] - y) * self.scale);
        // The angle on the cylinder, and the distance from its picture.
        let n = self.natural;
        let k = (a / (1.0 + n)).powi(2);
        let cos = ((1.0 + k * (1.0 - n * n)).sqrt() - k * n) / (1.0 + k);
        let near = (n + cos) / (n + 1.0);
        let (a, b) = (a * near, b * near);
        let d: [f32; 3] = std::array::from_fn(|i| self.right[i] * a + self.up[i] * b + self.forward[i] * cos);
        let longitude = d[0].atan2(d[2]);
        let latitude = d[1].atan2(d[0].hypot(d[2]));
        (longitude / TAU + 0.5, 0.5 - latitude / PI)
    }
}

/// The byte lengths of the planes: luma, and each chroma plane.
fn planes(width: usize, height: usize) -> (usize, usize) {
    (width * height, (width / 2) * (height / 2))
}

pub fn frame_bytes(width: usize, height: usize) -> usize {
    let (luma, chroma) = planes(width, height);
    luma + 2 * chroma
}

/// The source positions of each output pixel for one view.
pub struct Remap {
    source: (usize, usize),
    size: (usize, usize),
    luma: Vec<[f32; 2]>,
    chroma: Vec<[f32; 2]>,
}

impl Remap {
    /// All sizes must be even.
    pub fn new(view: &View, source: (usize, usize), size: (usize, usize)) -> Self {
        let (w, h) = size;
        let (sw, sh) = (source.0 as f32, source.1 as f32);
        let camera = view.camera(w, h);
        let luma = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (u, v) = camera.project((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
                [u * sw - 0.5, v * sh - 0.5]
            })
            .collect();
        // Chroma samples are on the left luma column and between two luma rows (MPEG-2 siting).
        let cw = w / 2;
        let chroma = (0..cw * (h / 2))
            .into_par_iter()
            .map(|i| {
                let (u, v) = camera.project((i % cw * 2) as f32 + 0.5, (i / cw * 2) as f32 + 1.0);
                [(u * sw - 0.5) / 2.0, (v * sh - 1.0) / 2.0]
            })
            .collect();
        Remap { source, size, luma, chroma }
    }

    pub fn apply(&self, src: &[u8], out: &mut [u8]) {
        let (sw, sh) = self.source;
        let (sl, sc) = planes(sw, sh);
        let (l, c) = planes(self.size.0, self.size.1);
        assert_eq!(src.len(), sl + 2 * sc);
        assert_eq!(out.len(), l + 2 * c);
        let row = self.size.0;
        let fill = |out: &mut [u8], map: &[[f32; 2]], row: usize, pick: &(dyn Fn(f32, f32) -> u8 + Sync)| {
            out.par_chunks_mut(row).zip(map.par_chunks(row)).for_each(|(out, map)| {
                for (o, p) in out.iter_mut().zip(map) {
                    *o = pick(p[0], p[1]);
                }
            });
        };
        let (y, uv) = src.split_at(sl);
        let (cb, cr) = uv.split_at(sc);
        let (oy, ouv) = out.split_at_mut(l);
        let (ocb, ocr) = ouv.split_at_mut(c);
        fill(oy, &self.luma, row, &|u, v| bicubic(y, sw, sh, u, v));
        fill(ocb, &self.chroma, row / 2, &|u, v| bilinear(cb, sw / 2, sh / 2, u, v) as u8);
        fill(ocr, &self.chroma, row / 2, &|u, v| bilinear(cr, sw / 2, sh / 2, u, v) as u8);
    }
}

/// The columns wrap around, the rows stop at the poles.
#[inline]
fn bilinear(plane: &[u8], w: usize, h: usize, u: f32, v: f32) -> f32 {
    let (x, y) = (u.floor(), v.floor());
    let (fx, fy) = (u - x, v - y);
    let col = |x: i32| x.rem_euclid(w as i32) as usize;
    let row = |y: i32| y.clamp(0, h as i32 - 1) as usize * w;
    let (x0, x1) = (col(x as i32), col(x as i32 + 1));
    let (y0, y1) = (row(y as i32), row(y as i32 + 1));
    let p = |i: usize| plane[i] as f32;
    let top = p(y0 + x0) * (1.0 - fx) + p(y0 + x1) * fx;
    let bottom = p(y1 + x0) * (1.0 - fx) + p(y1 + x1) * fx;
    top * (1.0 - fy) + bottom * fy + 0.5
}

/// Catmull-Rom.
#[inline]
fn bicubic(plane: &[u8], w: usize, h: usize, u: f32, v: f32) -> u8 {
    let (x, y) = (u.floor(), v.floor());
    let weights = |t: f32| {
        [
            ((-0.5 * t + 1.0) * t - 0.5) * t,
            (1.5 * t - 2.5) * t * t + 1.0,
            ((-1.5 * t + 2.0) * t + 0.5) * t,
            (0.5 * t - 0.5) * t * t,
        ]
    };
    let (wx, wy) = (weights(u - x), weights(v - y));
    let (x, y) = (x as i32 - 1, y as i32 - 1);
    let cols: [usize; 4] = if x >= 0 && x + 3 < w as i32 {
        std::array::from_fn(|i| x as usize + i)
    } else {
        std::array::from_fn(|i| (x + i as i32).rem_euclid(w as i32) as usize)
    };
    let mut sum = 0.5;
    for (j, wy) in wy.iter().enumerate() {
        let row = (y + j as i32).clamp(0, h as i32 - 1) as usize * w;
        let line: f32 = (0..4).map(|i| plane[row + cols[i]] as f32 * wx[i]).sum();
        sum += line * wy;
    }
    sum as u8 // Saturates.
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at_centre(view: View) -> (f32, f32) {
        view.camera(1920, 1080).project(960.0, 540.0)
    }

    fn close(a: (f32, f32), b: (f32, f32)) {
        assert!((a.0 - b.0).abs() < 1e-4 && (a.1 - b.1).abs() < 1e-4, "{a:?} != {b:?}");
    }

    #[test]
    fn centre_follows_yaw_and_pitch() {
        close(at_centre(View::default()), (0.5, 0.5));
        close(at_centre(View { yaw: 90.0, ..View::default() }), (0.75, 0.5));
        close(at_centre(View { pitch: 45.0, ..View::default() }), (0.5, 0.25));
        // The roll does not move the centre.
        close(at_centre(View { yaw: -90.0, pitch: -45.0, roll: 30.0, fov: 60.0, natural: 0.6 }), (0.25, 0.75));
    }

    #[test]
    fn the_shader_matrix_is_the_same_camera() {
        let view = View { yaw: 30.0, pitch: 20.0, roll: 10.0, fov: 80.0, natural: 0.0 };
        let m = view.matrix(2.0);
        // The top right corner of the picture.
        let d: [f32; 3] = std::array::from_fn(|i| m[i] + m[3 + i] + m[6 + i]);
        let u = d[0].atan2(d[2]) / std::f32::consts::TAU + 0.5;
        let v = 0.5 - d[1].atan2(d[0].hypot(d[2])) / std::f32::consts::PI;
        close((u, v), view.camera(1000, 500).project(1000.0, 0.0));
    }

    #[test]
    fn edges_are_at_the_field_of_view() {
        let camera = View { fov: 90.0, ..View::default() }.camera(1000, 500);
        close(camera.project(0.0, 250.0), (0.375, 0.5));
        close(camera.project(1000.0, 250.0), (0.625, 0.5));
        assert!((View::default().vertical_fov(1.0) - 90.0).abs() < 1e-3);
    }

    #[test]
    fn the_natural_projection_keeps_shapes_and_the_field_of_view() {
        for natural in [0.0, 0.5, 1.0] {
            let camera = View { fov: 120.0, natural, ..View::default() }.camera(1000, 500);
            close(camera.project(0.0, 250.0), (1.0 / 3.0, 0.5));
            // A vertical line stays one: the same longitude.
            assert!((camera.project(900.0, 20.0).0 - camera.project(900.0, 250.0).0).abs() < 1e-5);
            // The angles for one pixel to the right and one up, near the side of the picture.
            let (a, b) = (camera.project(980.0, 250.0), camera.project(970.0, 240.0));
            let wide = (a.0 - b.0) * 2.0 / (0.5 - b.1);
            let expected = [0.51, 0.8, 1.0][(natural * 2.0) as usize];
            assert!((wide - expected).abs() < 0.03, "{natural}: {wide}");
        }
        let vertical = |natural| View { fov: 120.0, natural, ..View::default() }.vertical_fov(1.0);
        assert!((vertical(0.0) - 120.0).abs() < 1e-3 && (vertical(1.0) - 98.2).abs() < 0.1);
    }

    #[test]
    fn positive_roll_turns_the_camera_clockwise() {
        // The right side of the picture of a camera that turned clockwise shows what is lower in the world.
        let camera = View { roll: 20.0, ..View::default() }.camera(1000, 500);
        assert!(camera.project(1000.0, 250.0).1 > 0.5);
    }

    #[test]
    fn remap_keeps_a_flat_colour_and_the_direction() {
        let (w, h) = (512, 256);
        let mut src = vec![128u8; frame_bytes(w, h)];
        // Luma: a step at the centre column.
        for (i, p) in src[..w * h].iter_mut().enumerate() {
            *p = if i % w < w / 2 { 50 } else { 200 };
        }
        let remap = Remap::new(&View::default(), (w, h), (128, 64));
        let mut out = vec![0; frame_bytes(128, 64)];
        remap.apply(&src, &mut out);
        assert!(out[128 * 32..][..60].iter().all(|&p| p == 50));
        assert!(out[128 * 32 + 68..][..60].iter().all(|&p| p == 200));
        assert!(out[128 * 64..].iter().all(|&p| p == 128));
    }

    #[test]
    fn sampling_wraps_at_the_back_and_stops_at_the_poles() {
        let plane: Vec<u8> = (0..8 * 4).map(|i| if i % 8 == 0 { 100 } else { 0 }).collect();
        assert_eq!(bilinear(&plane, 8, 4, 7.5, 1.0) as u8, 50);
        assert_eq!(bicubic(&plane, 8, 4, 8.0, -3.0), 100);
        assert_eq!(bicubic(&plane, 8, 4, -8.0, 9.0), 100);
    }
}
