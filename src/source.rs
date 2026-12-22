//! An open file: an .insv recording (two lens streams) or a video that is already equirectangular.

use crate::media::{DecodeJob, Decoder, Input, Layout, Probe, probe};
use crate::recording;
use anyhow::{Context, Result, bail};
pub use insta360_stitch::Stabilization;
use insta360_stitch::math::{IDENTITY, Mat3};
use insta360_stitch::{
    FrameRotation, FrameStitcher, Imu, LensModel, Stitcher, Trailer, blend_weight, lens_frame_times_us,
    rolling_rotations,
};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The rotations for the rows of one lens picture, as the stitch library uses.
const ROWS: usize = 5;

pub struct Insv {
    pub stitcher: Stitcher,
    imu: Imu,
    /// The mode that Insta360 Studio uses by default for this recording.
    pub default_mode: Stabilization,
    pub lens_map: Arc<LensMap>,
}

/// One file of the video.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub path: PathBuf,
    /// Its first frame in the video.
    pub first: usize,
}

pub struct Source {
    /// The files, at least one.
    pub parts: Vec<Part>,
    /// The first frame of the file that the user chose.
    pub chosen: usize,
    /// Why a file with the next or the previous number is not in the video.
    pub note: Option<String>,
    pub input: Input,
    /// Of all files together.
    pub probe: Probe,
    /// `None`: the video is already equirectangular.
    pub insv: Option<Insv>,
    /// The GPU decodes this file. Checked with a real frame.
    pub hardware_decode: bool,
}

/// The lens model as a table for the shader of the preview. It has a value for each direction in the camera, thus one
/// table is sufficient for all frames: only the rotation of the camera changes.
pub struct LensMap {
    /// Equirectangular, with the front of the camera (-z) at the centre: the position (0..1) in lens 0 and in lens 1.
    pub positions: Vec<[f32; 4]>,
    /// The weight of lens 0.
    pub weights: Vec<u8>,
}

impl LensMap {
    pub const WIDTH: usize = 1024;
    pub const HEIGHT: usize = 512;

    fn new(stitcher: &Stitcher) -> Result<Self> {
        use std::f64::consts::PI;
        const LENS: usize = 1024;
        let model = LensModel::new(&stitcher.trailer, LENS, IDENTITY)?;
        let (positions, weights) = (0..Self::WIDTH * Self::HEIGHT)
            .into_par_iter()
            .map(|i| {
                let azimuth = 2.0 * PI * ((i % Self::WIDTH) as f64 + 0.5) / Self::WIDTH as f64;
                let polar = PI * ((i / Self::WIDTH) as f64 + 0.5) / Self::HEIGHT as f64;
                let ray = model.ray(&[-polar.sin() * azimuth.sin(), polar.cos(), polar.sin() * azimuth.cos()]);
                let seen = ray.phi.map(|phi| phi <= model.half_fov);
                // Far outside its field of view, the model of a lens can give any number.
                let part = |v: f64| if v.is_finite() { ((v + 0.5) / LENS as f64).clamp(-1.0, 2.0) as f32 } else { 0.0 };
                let position = [part(ray.u[0]), part(ray.v[0]), part(ray.u[1]), part(ray.v[1])];
                (position, (blend_weight(seen[0], seen[1], ray.alpha as f32) * 255.0).round() as u8)
            })
            .unzip();
        Ok(LensMap { positions, weights })
    }
}

impl Source {
    /// Opens a file. With `whole`, also the files before and after it, if the camera divided the recording.
    pub fn open(path: &Path, whole: bool) -> Result<Source> {
        let extension = path.extension().map(|e| e.to_ascii_lowercase().to_string_lossy().into_owned());
        let mut source = match extension.as_deref() {
            Some("lrv") => bail!("this is the small proxy file of a recording. Open the .insv file (VID_...) instead"),
            Some("insv") => Self::open_insv(path, whole)?,
            _ => {
                let probe = probe(path)?;
                if probe.width != 2 * probe.height {
                    bail!(
                        "this is not a 360 video: the picture is {} x {}, and an equirectangular video is 2:1",
                        probe.width,
                        probe.height
                    );
                }
                Source {
                    parts: vec![Part { path: path.to_path_buf(), first: 0 }],
                    chosen: 0,
                    note: None,
                    input: Input::file(path),
                    probe,
                    insv: None,
                    hardware_decode: true,
                }
            }
        };
        source.hardware_decode = source.decodes_on_gpu();
        Ok(source)
    }

    fn open_insv(path: &Path, whole: bool) -> Result<Source> {
        let recording = recording::open(path, whole)?;
        let files: Vec<_> = recording.parts.iter().map(|p| (p.path.clone(), p.probe.seconds(p.probe.frames))).collect();
        let mut first = 0;
        let mut parts = Vec::new();
        for part in &recording.parts {
            parts.push(Part { path: part.path.clone(), first });
            first += part.probe.frames;
        }
        let chosen = parts.iter().find(|p| p.path == path).map_or(0, |p| p.first);
        let input = if files.len() == 1 { Input::file(path) } else { Input::joined(&files)? };
        let note = recording.note;
        let (probe, trailer, imu) = recording::join(recording.parts)?;
        let insv = Some(Insv::new(trailer, imu)?);
        Ok(Source { parts, chosen, note, input, probe, insv, hardware_decode: true })
    }

    /// The number of the file that has this frame.
    pub fn part_at(&self, frame: usize) -> usize {
        self.parts.partition_point(|part| part.first <= frame).saturating_sub(1)
    }

    fn decodes_on_gpu(&self) -> bool {
        let mut frame = vec![0; self.frame_bytes(256)];
        self.decoder(256, 0, 1, Layout::Planar).and_then(|mut d| d.read(&mut frame)).unwrap_or(false)
    }

    /// The largest useful equirectangular width.
    pub fn native_width(&self) -> usize {
        match self.insv {
            Some(_) => self.probe.width * 2,
            None => self.probe.width,
        }
    }

    /// The width of the streams that the decoder gives, for an equirectangular frame of `width`. The two halves
    /// of the picture come from the two lenses.
    pub fn stream_size(&self, width: usize) -> (usize, usize) {
        match self.insv {
            Some(_) => (width / 2, width / 2),
            None => (width, width / 2),
        }
    }

    /// The bytes of a decoded frame for an equirectangular width of `width`.
    pub fn frame_bytes(&self, width: usize) -> usize {
        let (w, h) = self.stream_size(width);
        w * h * 3 / 2 * if self.insv.is_some() { 2 } else { 1 }
    }

    pub fn decoder(&self, width: usize, first: usize, count: usize, layout: Layout) -> Result<Decoder> {
        Decoder::start(&DecodeJob {
            input: &self.input,
            probe: &self.probe,
            dual: self.insv.is_some(),
            size: self.stream_size(width),
            first,
            count,
            hardware: self.hardware_decode,
            layout,
        })
    }

    /// The nearest equirectangular width that all steps can use.
    pub fn fit_width(&self, width: usize) -> usize {
        // The GPU stitch needs a multiple of 8, and the lens streams half of it: a multiple of 16.
        let native = self.native_width();
        if width >= native { native } else { width.next_multiple_of(16).max(1024).min(native) }
    }
}

impl Insv {
    fn new(trailer: Trailer, imu: Imu) -> Result<Insv> {
        let stitcher = Stitcher::new(trailer);
        if let Some(why) = stitcher.unsupported_reason() {
            bail!("this recording is not supported: {why}");
        }
        let default_mode =
            if stitcher.trailer.is_time_shift() { Stabilization::Follow } else { Stabilization::Lock };
        let lens_map = Arc::new(LensMap::new(&stitcher)?);
        Ok(Insv { stitcher, imu, default_mode, lens_map })
    }

    pub fn frame_stitcher(&self, width: usize) -> Result<FrameStitcher> {
        Ok(self.stitcher.frame_stitcher(width / 2, Some(width))?)
    }

    /// A stitcher that makes flat views of `size` directly from lens pictures of `lens` pixels, on the GPU.
    pub fn flat_stitcher(&self, lens: usize, size: (usize, usize)) -> Result<FrameStitcher> {
        Ok(FrameStitcher::flat(&LensModel::new(&self.stitcher.trailer, lens, IDENTITY)?, lens, size.0, size.1)?)
    }

    /// One rotation for each frame, for the preview. `Err`: the motion data does not allow this mode.
    pub fn rotations(&self, probe: &Probe, mode: Stabilization) -> Result<Vec<Mat3>> {
        Ok(self.stitcher.frame_rotations(&self.imu, probe.frames, probe.fps, mode)?)
    }

    /// The rotations with the rolling shutter correction, for a range of frames.
    pub fn motions(
        &self,
        probe: &Probe,
        mode: Stabilization,
        first: usize,
        count: usize,
    ) -> Result<Vec<FrameRotation>> {
        // The view of a frame needs the whole video. The rows of the sensor are a lot of data: only for the range.
        let views = self.rotations(probe, mode)?;
        let views = views.get(first..first + count).context("the range is outside the video")?;
        let trailer = &self.stitcher.trailer;
        let times = lens_frame_times_us(trailer, probe.frames, probe.fps).map(|t| t[first..first + count].to_vec());
        let sweep = trailer.rolling_shutter_ms * 1e3;
        let rows = rolling_rotations(trailer, &self.imu, views, &times, sweep, ROWS)?;
        Ok(views.iter().zip(rows).map(|(&centre, rows)| FrameRotation { centre, rows }).collect())
    }
}
