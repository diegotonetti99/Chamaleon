//! This crate stitches Insta360 dual-fisheye photos (`.insp`) and videos (`.insv`) into equirectangular panoramas.
//! It uses the calibration and motion data in the trailer of each file.
//!
//! The crate does not decode or encode images, and it does not run ffmpeg.
//! It reads the trailer from a seekable source and stitches decoded pixels.
//! For videos, [`FrameStitcher`] stitches decoded frames with a stabilization rotation for each frame
//! ([`frame_orientations`]), and [`video_maps`] makes remap planes for an ffmpeg-only pipeline.
//!
//! ```no_run
//! use insta360_stitch::{read_trailer, orientation, LensModel, stitch_photo, Image};
//!
//! let mut file = std::fs::File::open("IMG_20260101_100000_00_002.insp")?;
//! let trailer = read_trailer(&mut file)?;
//! let (width, height, pixels) = (11904, 5952, vec![0u8; 11904 * 5952 * 3]); // The decoded JPEG
//! let model = LensModel::new(&trailer, height, orientation(&trailer)?)?;
//! let stitched = stitch_photo(&Image { width, height, channels: 3, data: &pixels }, &model)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod align;
mod blend;
mod clock;
mod denoise;
mod dis;
mod error;
mod fusion;
mod gps;
#[cfg(feature = "gpu")]
mod gpu;
mod hdr;
mod lens;
pub mod math;
mod metadata;
mod mp4;
mod orientation;
#[cfg(feature = "gpu")]
mod photo_gpu;
mod preview;
#[cfg(feature = "seam-model")]
mod seam_model;
mod seamflow;
mod stitch;
mod trailer;
mod varref;
mod video;
#[cfg(feature = "wind-filter")]
pub mod wind_filter;

pub use clock::{camera_utc_offset_minutes, wall_clock_seconds};
pub use denoise::{
    DenoiseSettings, Denoiser, KNEE as DENOISE_KNEE, LIMIT as DENOISE_LIMIT,
    RADIUS as DENOISE_RADIUS,
};
pub use error::{Error, Result};
pub use fusion::FusionHistory;
pub use gps::{gps_track, gpx};
pub use hdr::{merge_bracket, Merged};
pub use lens::{band_offset, blend_weight, Lens, LensModel, Mei, RaySample, RowMaps};
pub use metadata::{HdrMode, HdrProcessType, MctfProcessType, OffsetState, SubMediaType};
pub use mp4::{
    check_different_files, video_sample_times, write_spherical_mp4, write_spherical_mp4_file,
};
pub use orientation::{
    box_gravity_quats, butter2_lowpass, filtfilt2, frame_orientations, orientation,
    rolling_rotations, Biquad, GravityQuats, Stabilization,
};
#[cfg(feature = "gpu")]
pub use photo_gpu::{GpuPhoto, GpuStitcher};
pub use preview::preview_rgb;
#[cfg(feature = "seam-model")]
pub use seam_model::SeamModel;
pub use stitch::{
    check_photo_layout, stitch_photo, stitch_photo_band, stitch_photo_band_with, video_maps, Image,
    PhotoSeam, VideoMaps, FFMPEG_FILTER, MAX_VIDEO_WIDTH,
};
pub use trailer::{
    frame_times_us, lens_frame_times_us, parse_trailer, read_imu, read_preview, read_trailer,
    trailer_length, uses_exposure_table, uses_recorded_frame_times, Attitude, Exposure, GpsFix,
    Imu, Preview, Trailer, TAIL_LENGTH,
};
#[cfg(feature = "gpu")]
pub use video::GpuVideo;
pub use video::{FlatView, FrameFlow, FrameFusion, FrameRotation, FrameStitcher};
#[cfg(feature = "seam-dump")]
#[doc(hidden)]
pub use video::{SeamDump, SeamDumpMasks};

/// The use of the GPU, as the "Image Processing Acceleration" setting of Insta360 Studio. `Auto` (the default) uses
/// the GPU when there is one, and the processor when there is no GPU or the GPU cannot do the work. `Off` always uses
/// the processor. The environment variable `INSTA360_STITCH_NO_GPU` also gives the processor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuMode {
    #[default]
    Auto,
    Off,
}

impl std::str::FromStr for GpuMode {
    type Err = Error;

    /// `auto` or `off`.
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "auto" => Ok(GpuMode::Auto),
            "off" => Ok(GpuMode::Off),
            other => error::invalid(format!("gpu must be \"auto\" or \"off\", not {other:?}")),
        }
    }
}

/// The reason for the processor when the GPU is off.
const GPU_OFF: &str = "the GPU is off (gpu option)";

/// The row rotations of a frame for the rolling shutter correction: the first, the last and three rows between.
/// The rotation changes by less than a degree in one frame, thus 5 rotations are sufficient.
const ROLLING_SAMPLES: usize = 5;

/// A trailer and its level rotation. The constructor calculates the rotation one time.
/// Use one `Stitcher` for all the stitch operations on one file.
pub struct Stitcher {
    pub trailer: Trailer,
    level: std::result::Result<math::Mat3, String>,
    unsupported: Option<String>,
    /// The lens model and the seam of the last photo, for the next band of the same photo.
    photo: std::sync::Mutex<Option<(PhotoKey, PhotoPlan)>>,
    /// For the last full photo: the name of the GPU that stitched it, or why the processor stitched it.
    photo_gpu: std::sync::Mutex<Option<std::result::Result<String, String>>>,
    gpu: GpuMode,
}

type PhotoPlan = std::sync::Arc<(LensModel, PhotoSeam)>;

/// The size, the channels and a fingerprint of the pixels of a photo.
/// shortcut: the fingerprint reads 65536 bytes spread over the photo; two photos that differ only in other bytes
/// share a seam. Upgrade: let the caller keep the seam (`stitch_photo_band_with`).
#[derive(PartialEq, Eq, Clone, Copy)]
struct PhotoKey(usize, usize, usize, u64);

impl PhotoKey {
    fn of(source: &Image) -> Self {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        let step = (source.data.len() / 65536).max(1);
        for b in source.data.iter().step_by(step) {
            b.hash(&mut hasher);
        }
        PhotoKey(
            source.width,
            source.height,
            source.channels,
            hasher.finish(),
        )
    }
}

/// The reason of an error without the "unsupported: " prefix.
fn reason(error: Error) -> String {
    match error {
        Error::Unsupported(reason) => reason,
        other => other.to_string(),
    }
}

/// A full photo: its lens model, its seam, and the photo on the GPU of the process when the GPU stitches it.
struct FullPhoto {
    model: LensModel,
    seam: PhotoSeam,
    /// The name of the GPU and the photo on it, or the reason why the processor stitches the photo.
    gpu: std::result::Result<OnGpu, String>,
}

#[cfg(feature = "gpu")]
type OnGpu = (&'static str, GpuPhoto<'static>);
#[cfg(not(feature = "gpu"))]
type OnGpu = std::convert::Infallible;

impl FullPhoto {
    fn new(source: &Image, model: LensModel, mode: GpuMode) -> Result<Self> {
        let seam = PhotoSeam::new(source, &model)?;
        let gpu = match mode {
            GpuMode::Auto => on_gpu(source, &model, &seam),
            GpuMode::Off => Err(GPU_OFF.to_string()),
        };
        Ok(FullPhoto { model, seam, gpu })
    }

    /// Stitches the rows from `first_row` into `out`. After an error of the GPU, the processor stitches the rest.
    fn band(&mut self, source: &Image, first_row: usize, out: &mut [u8]) -> Result<()> {
        #[cfg(feature = "gpu")]
        if let Ok((_, photo)) = &self.gpu {
            match photo.stitch_band(first_row, out) {
                Ok(()) => return Ok(()),
                Err(error) => self.gpu = Err(reason(error)),
            }
        }
        stitch_photo_band_with(source, &self.model, &self.seam, first_row, out)
    }

    /// The name of the GPU, or the reason why the processor stitched (a part of) the photo.
    fn device(&self) -> std::result::Result<String, String> {
        match &self.gpu {
            #[cfg(feature = "gpu")]
            Ok((name, _)) => Ok(name.to_string()),
            #[cfg(not(feature = "gpu"))]
            Ok(never) => match *never {},
            Err(reason) => Err(reason.clone()),
        }
    }
}

/// Puts the photo on the GPU of the process, or gives the reason why the GPU does not stitch it.
#[cfg(feature = "gpu")]
fn on_gpu(
    source: &Image,
    model: &LensModel,
    seam: &PhotoSeam,
) -> std::result::Result<OnGpu, String> {
    // The setup of the GPU takes up to half a second: the process does it at the first photo, and again only after
    // the device is lost (a lost device stays lost, thus a long-running server would else stay on the processor).
    // shortcut: each lost device stays in memory (leaked for the 'static photos), one per GPU reset.
    static GPU: std::sync::Mutex<Option<std::result::Result<&'static GpuStitcher, String>>> =
        std::sync::Mutex::new(None);
    let gpu = usable_gpu(
        &mut GPU.lock().unwrap_or_else(|e| e.into_inner()),
        |gpu| gpu.is_lost(),
        || {
            GpuStitcher::new()
                .map(|gpu| &*Box::leak(Box::new(gpu)))
                .map_err(reason)
        },
    )?;
    let photo = gpu.upload(source, model, seam).map_err(reason)?;
    Ok((gpu.name(), photo))
}

/// The GPU in `slot`, or a new one from `start` for an empty slot or a lost GPU. A lost GPU stays in the slot until
/// the start is good: a driver that restarts can refuse the first photos, and the next photo then tries again.
#[cfg(feature = "gpu")]
fn usable_gpu<G: Copy>(
    slot: &mut Option<std::result::Result<G, String>>,
    lost: impl Fn(G) -> bool,
    start: impl FnOnce() -> std::result::Result<G, String>,
) -> std::result::Result<G, String> {
    match slot {
        Some(Ok(gpu)) if lost(*gpu) => {
            *gpu = start()?;
            Ok(*gpu)
        }
        slot => slot.get_or_insert_with(start).clone(),
    }
}

#[cfg(not(feature = "gpu"))]
fn on_gpu(_: &Image, _: &LensModel, _: &PhotoSeam) -> std::result::Result<OnGpu, String> {
    Err("the library is built without the feature gpu".to_string())
}

/// The number of bytes of the stitched photo, or of the band `(first_row, rows)`. It checks the arguments.
pub fn photo_len(source: &Image, band: Option<(usize, usize)>) -> Result<usize> {
    stitch::check_source(source)?;
    let (first_row, rows) = band.unwrap_or((0, source.height));
    if first_row
        .checked_add(rows)
        .is_none_or(|end| end > source.height)
    {
        return Err(Error::InvalidArgument(format!(
            "rows {first_row}..{first_row}+{rows} are outside the photo"
        )));
    }
    // check_source made sure that width * height * channels does not overflow, and rows <= height.
    Ok(rows * source.width * source.channels)
}

impl Stitcher {
    pub fn new(trailer: Trailer) -> Self {
        let level = orientation(&trailer).map_err(reason);
        let lens = LensModel::check(&trailer).err().map(reason);
        Self::with_level(trailer, level, lens)
    }

    /// Takes the level rotation (which way is down) from the IMU data of `reference`, the trailer of a different
    /// photo, and not from the own IMU data. For an HDR bracket, Insta360 Studio stitched all exposures with the level
    /// of the first photo in our test, thus the exposures line up. The calibration and the lens guard stay the own.
    pub fn with_level_of(self, reference: &Trailer) -> Self {
        let level = orientation(reference).map_err(reason);
        let lens = LensModel::check(&self.trailer).err().map(reason);
        let gpu = self.gpu;
        Self::with_level(self.trailer, level, lens).with_gpu(gpu)
    }

    /// The level reason comes before the lens reason `lens`.
    fn with_level(
        trailer: Trailer,
        level: std::result::Result<math::Mat3, String>,
        lens: Option<String>,
    ) -> Self {
        let unsupported = level.as_ref().err().cloned().or(lens);
        Stitcher {
            trailer,
            level,
            unsupported,
            photo: std::sync::Mutex::new(None),
            photo_gpu: std::sync::Mutex::new(None),
            gpu: GpuMode::Auto,
        }
    }

    /// Sets the use of the GPU for the full photos (see [`GpuMode`]). The default is [`GpuMode::Auto`].
    pub fn with_gpu(mut self, gpu: GpuMode) -> Self {
        self.gpu = gpu;
        self
    }

    /// The reason why the library cannot stitch the file, or `None`.
    /// The calibration, the lens guard and the IMU data must be supported.
    pub fn unsupported_reason(&self) -> Option<&str> {
        self.unsupported.as_deref()
    }

    /// Makes the lens model for a lens crop or lens stream of `lens_size` pixels.
    pub fn model(&self, lens_size: usize) -> Result<LensModel> {
        match &self.level {
            Ok(level) => LensModel::new(&self.trailer, lens_size, *level),
            Err(why) => Err(Error::Unsupported(why.clone())),
        }
    }

    /// Stitches the full photo, or only the band `(first_row, rows)`, into a new buffer.
    /// It checks all the arguments before the allocation.
    pub fn photo(&self, source: &Image, band: Option<(usize, usize)>) -> Result<Vec<u8>> {
        let mut out = vec![0; photo_len(source, band)?];
        self.photo_into(source, band.map_or(0, |b| b.0), &mut out)?;
        Ok(out)
    }

    /// As [`Stitcher::photo`], into `out`: the rows from `first_row`, as many as `out` holds (full rows). A caller
    /// that owns the output buffer (a Python `bytes`, a bitmap) then needs no second copy.
    pub fn photo_into(&self, source: &Image, first_row: usize, out: &mut [u8]) -> Result<()> {
        stitch::check_band(source, first_row, out)?;
        // A full photo has no next band: it does not need the cache, and the fingerprint of the cache cannot then
        // give it the seam of a different photo.
        if out.len() == source.data.len() {
            let mut photo = FullPhoto::new(source, self.model(source.height)?, self.gpu)?;
            photo.band(source, 0, out)?;
            self.set_photo_gpu(photo.device());
            return Ok(());
        }
        let key = PhotoKey::of(source);
        // The lock stays while the seam is calculated: parallel band calls of one photo then calculate it one
        // time. The `Stitcher` is for one file, thus only calls for that file wait.
        let plan = {
            let mut cache = self.photo.lock().unwrap_or_else(|e| e.into_inner());
            match cache.as_ref().filter(|(k, _)| *k == key) {
                Some((_, plan)) => plan.clone(),
                None => {
                    let model = self.model(source.height)?;
                    let seam = PhotoSeam::new(source, &model)?;
                    let plan = std::sync::Arc::new((model, seam));
                    *cache = Some((key, plan.clone()));
                    plan
                }
            }
        };
        stitch_photo_band_with(source, &plan.0, &plan.1, first_row, out)
    }

    /// Stitches the full photo in bands of `band_rows` rows (at least 1) and gives each band to
    /// `each(first_row, band)`. A caller that copies the bands into its own output (a Java array) then holds one band
    /// and not a second copy of the photo. The GPU stitches the photo as in [`Stitcher::photo_into`].
    pub fn photo_bands<E: From<Error>>(
        &self,
        source: &Image,
        band_rows: usize,
        mut each: impl FnMut(usize, &[u8]) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        stitch::check_source(source)?;
        let mut photo = FullPhoto::new(source, self.model(source.height)?, self.gpu)?;
        let (height, row_len) = (source.height, source.width * source.channels);
        let band_rows = band_rows.clamp(1, height);
        let mut buffer = vec![0; band_rows * row_len];
        for first in (0..height).step_by(band_rows) {
            let band = &mut buffer[..band_rows.min(height - first) * row_len];
            photo.band(source, first, band)?;
            each(first, band)?;
        }
        self.set_photo_gpu(photo.device());
        Ok(())
    }

    fn set_photo_gpu(&self, device: std::result::Result<String, String>) {
        *self.photo_gpu.lock().unwrap_or_else(|e| e.into_inner()) = Some(device);
    }

    /// For the last full photo of [`Stitcher::photo_into`] or [`Stitcher::photo_bands`]: `Ok` with the name of the GPU that stitched it, or `Err`
    /// with the reason why the processor stitched it. `None` before the first full photo. A band is stitched on
    /// the processor, except a band of all rows (a full photo).
    pub fn photo_gpu(&self) -> Option<std::result::Result<String, String>> {
        self.photo_gpu
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Makes the per-frame stitcher for lens streams of `lens_size` x `lens_size` and an output of `width` pixels.
    /// The default width is `2 * lens_size`. See [`FrameStitcher`].
    pub fn frame_stitcher(&self, lens_size: usize, width: Option<usize>) -> Result<FrameStitcher> {
        if let Some(why) = &self.unsupported {
            return Err(Error::Unsupported(why.clone()));
        }
        let model = LensModel::new(&self.trailer, lens_size, math::IDENTITY)?;
        FrameStitcher::new(
            &model,
            lens_size,
            width.unwrap_or(lens_size.saturating_mul(2)),
        )
    }

    /// Gives the rotation of each frame of a video, see [`frame_orientations`] and [`frame_times_us`].
    /// `imu` is the full IMU stream from [`read_imu`].
    pub fn frame_rotations(
        &self,
        imu: &Imu,
        frame_count: usize,
        fps: f64,
        mode: Stabilization,
    ) -> Result<Vec<math::Mat3>> {
        if let Some(why) = &self.unsupported {
            return Err(Error::Unsupported(why.clone()));
        }
        let times = frame_times_us(&self.trailer, frame_count, fps);
        frame_orientations(&self.trailer, imu, &times, mode)
    }

    /// Gives the rotations of each frame of a video with the rows of the rolling shutter, see
    /// [`rolling_rotations`] and [`lens_frame_times_us`]. `rolling` false, or a file without a rolling shutter
    /// time, gives one rotation for all rows. `imu` is the full IMU stream from [`read_imu`].
    pub fn frame_motions(
        &self,
        imu: &Imu,
        frame_count: usize,
        fps: f64,
        mode: Stabilization,
        rolling: bool,
    ) -> Result<Vec<FrameRotation>> {
        let frames = self.frame_rotations(imu, frame_count, fps, mode)?;
        let times = lens_frame_times_us(&self.trailer, frame_count, fps);
        let sweep_us = if rolling {
            self.trailer.rolling_shutter_ms * 1e3
        } else {
            0.0
        };
        let rows = rolling_rotations(
            &self.trailer,
            imu,
            &frames,
            &times,
            sweep_us,
            ROLLING_SAMPLES,
        )?;
        Ok(frames
            .into_iter()
            .zip(rows)
            .map(|(centre, rows)| FrameRotation { centre, rows })
            .collect())
    }

    /// Makes the remap planes for lens streams of `lens_width` x `lens_height`. See [`video_maps`].
    /// The default width is `2 * lens_width`.
    pub fn video_maps(
        &self,
        lens_width: usize,
        lens_height: usize,
        width: Option<usize>,
    ) -> Result<VideoMaps> {
        let width = width.unwrap_or(lens_width.saturating_mul(2));
        video_maps(&self.model(lens_width)?, width, lens_width, lens_height)
    }
}

#[cfg(all(test, feature = "gpu"))]
mod gpu_slot_tests {
    use super::usable_gpu;

    #[test]
    fn a_lost_gpu_is_tried_again_until_it_starts() {
        let lost = |gpu: u32| gpu == 1;
        let no_gpu = || Err("the driver restarts".to_string());
        let mut slot = None;
        assert_eq!(usable_gpu(&mut slot, |_| false, || Ok(1)), Ok(1));
        // The driver is not ready at the next photos: these photos use the processor.
        assert!(usable_gpu(&mut slot, lost, no_gpu).is_err());
        assert!(usable_gpu(&mut slot, lost, no_gpu).is_err());
        assert_eq!(usable_gpu(&mut slot, lost, || Ok(2)), Ok(2));
        assert_eq!(
            usable_gpu(&mut slot, lost, || panic!("a second start")),
            Ok(2)
        );
    }

    #[test]
    fn a_computer_without_a_gpu_is_asked_one_time() {
        let mut slot = None;
        let no_gpu = || Err::<u32, _>("no GPU adapter".to_string());
        assert!(usable_gpu(&mut slot, |_| false, no_gpu).is_err());
        assert!(usable_gpu(&mut slot, |_| false, || panic!("a second start")).is_err());
    }
}
