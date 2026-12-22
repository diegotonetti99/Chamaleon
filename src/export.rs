//! The export: decode, stitch, reframe and encode, all at the same time.
//!
//! Every channel is bounded and the frame buffers go around, thus the memory does not grow with the length of the
//! video. The slowest step sets the speed of all the others.

use crate::camera::CameraPath;
use crate::media::{EncodeJob, Encoder, EncoderProcess, Layout};
use crate::reframe::{Remap, View, frame_bytes};
use crate::source::{Insv, Source, Stabilization};
use anyhow::{Context, Result, anyhow, bail};
use crossbeam_channel::{Receiver, Sender, bounded, unbounded};
use insta360_stitch::math::{Mat3, apply};
use insta360_stitch::{
    Denoiser, FlatView, FrameFlow, FrameFusion, FrameRotation, FrameStitcher, FusionHistory, GpuVideo,
    write_spherical_mp4_file,
};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[derive(Clone, Debug, PartialEq)]
pub enum Output {
    /// The stitched 360 video, with the metadata for 360 players.
    Panorama { width: usize },
    Flat { width: usize, height: usize, camera: CameraPath },
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub output: Output,
    pub first: usize,
    pub count: usize,
    pub stabilization: Stabilization,
    /// Aligns near objects at the seam between the lenses.
    pub seam_flow: bool,
    pub denoise: bool,
    pub encoder: Encoder,
    pub quality: u8,
}

#[derive(Default)]
pub struct Progress {
    pub done: AtomicUsize,
    pub cancel: AtomicBool,
}

impl Progress {
    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

/// The frames on each side whose seam flows are averaged, as Insta360 Studio does.
const FLOW_RADIUS: usize = 2;

/// The threads for the seam flow, the slowest step on the processor. Each one can hold a frame of 25 MB.
fn flow_workers() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get() * 2 / 3).clamp(2, 8)
}

/// Gives `false` if the export was cancelled. The output appears only when it is complete.
pub fn export(source: &Source, settings: &Settings, output: &Path, progress: &Progress) -> Result<bool> {
    check(source, settings, output)?;
    let part = Part(part_path(output));
    let panorama = matches!(settings.output, Output::Panorama { .. });
    if !run(source, settings, &part.0, !panorama, progress)? {
        return Ok(false);
    }
    if panorama {
        write_spherical_mp4_file(&part.0, output).context("cannot write the 360 metadata")?;
    } else {
        std::fs::rename(&part.0, output).context("cannot move the finished video to its place")?;
    }
    Ok(true)
}

fn check(source: &Source, settings: &Settings, output: &Path) -> Result<()> {
    let camera_file = output
        .extension()
        .is_some_and(|e| ["insv", "insp", "lrv"].iter().any(|c| e.eq_ignore_ascii_case(c)));
    let is_output = |path: &PathBuf| output.canonicalize().is_ok_and(|o| path.canonicalize().is_ok_and(|s| s == o));
    let same = source.parts.iter().any(|part| is_output(&part.path));
    if camera_file || same {
        bail!("the output would replace a recording. Choose a different name");
    }
    if settings.count == 0 || settings.first + settings.count > source.probe.frames {
        bail!("the range is outside the video");
    }
    let (w, h) = match settings.output {
        Output::Panorama { .. } if source.insv.is_none() => bail!("this video is already stitched"),
        Output::Panorama { width } => (width, width / 2),
        Output::Flat { width, height, .. } => (width, height),
    };
    if w < 128 || h < 128 || w % 2 != 0 || h % 2 != 0 {
        bail!("the picture size {w} x {h} is not possible: use even numbers from 128");
    }
    if !settings.encoder.fits(w, h) {
        bail!("{} cannot make a picture of {w} x {h}", settings.encoder.label());
    }
    Ok(())
}

/// The unfinished output. Removed when the export ends.
struct Part(PathBuf);

impl Drop for Part {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).ok();
    }
}

fn part_path(output: &Path) -> PathBuf {
    let name = output.file_name().unwrap_or_default().to_string_lossy();
    output.with_file_name(format!(".{name}.{}.part", std::process::id()))
}

/// The first thread that fails has the cause. The others see a closed channel and stop without an error.
fn run(source: &Source, settings: &Settings, part: &Path, fast_start: bool, progress: &Progress) -> Result<bool> {
    let (width, size, camera) = match &settings.output {
        Output::Panorama { width } => {
            let width = source.fit_width(*width);
            (width, (width, width / 2), None)
        }
        Output::Flat { width, height, camera } => {
            // The largest zoom needs the most detail.
            let detail = |frame| camera.at(frame).source_width(*width);
            let most = (settings.first..settings.first + settings.count).map(detail).max().unwrap_or(0);
            (source.fit_width(most), (*width, *height), Some(camera))
        }
    };
    // The GPU makes the flat pictures directly from the lenses.
    let direct = match (&source.insv, camera) {
        (Some(insv), Some(camera)) => Direct::new(insv, width, size, camera)
            .inspect_err(|why| eprintln!("a slower way, through a panorama: {why:#}"))
            .ok(),
        _ => None,
    };
    // The noise filter compares each picture with its neighbours in time, thus it also works on the flat pictures: they
    // have a lot fewer pixels than the panoramas.
    let mut denoiser = match &source.insv {
        Some(insv) if settings.denoise => {
            let set = insv.stitcher.trailer.denoise_settings(source.probe.width, source.probe.fps);
            let (w, h) = if direct.is_some() { size } else { (width, width / 2) };
            Some(Denoiser::with_settings(w, h, set)?)
        }
        _ => None,
    };
    let mut remap = camera.filter(|_| direct.is_none()).map(|camera| Reframe::new(camera, width, size));
    let mut encoder = EncoderProcess::start(&EncodeJob {
        source: &source.input,
        crosses_files: source.part_at(settings.first) != source.part_at(settings.first + settings.count - 1),
        probe: &source.probe,
        size,
        first: settings.first,
        count: settings.count,
        encoder: settings.encoder,
        quality: settings.quality,
        fast_start,
        output: part,
    })?;
    // The pictures from the stitch, and their buffers on the way back. Then the same for the ones without noise.
    let (made_tx, made_rx) = bounded::<Vec<u8>>(2);
    let (free_tx, free) = unbounded::<Vec<u8>>();
    let spare = || free.try_recv().unwrap_or_default();
    let (clean_tx, clean_rx) = bounded::<Vec<u8>>(2);
    let (used_tx, used) = unbounded::<Vec<u8>>();

    std::thread::scope(|scope| {
        let (to_write, back, filter) = match &mut denoiser {
            None => (made_rx, free_tx, None),
            Some(denoiser) => {
                let filter = scope.spawn(move || denoise(denoiser, made_rx, &free_tx, &clean_tx, &used));
                (clean_rx, used_tx, Some(filter))
            }
        };
        let writer = scope.spawn(move || -> Result<usize> {
            let mut count = 0;
            for frame in to_write {
                match &mut remap {
                    Some(remap) => encoder.write(remap.make(settings.first + count, &frame))?,
                    None => encoder.write(&frame)?,
                }
                count += 1;
                progress.done.store(count, Ordering::Relaxed);
                back.send(frame).ok();
            }
            if !progress.cancelled() {
                encoder.finish()?;
            }
            Ok(count)
        });
        let made = match &source.insv {
            Some(insv) => stitch(source, insv, settings, width, direct, &spare, made_tx, progress),
            None => read(source, settings, width, &spare, made_tx, progress),
        };
        let written = writer.join().map_err(|_| anyhow!("the encoder thread stopped"))?;
        // An error of the writer closes the channel, thus it is the cause.
        let written = written?;
        if let Some(filter) = filter {
            filter.join().map_err(|_| anyhow!("the noise filter stopped"))??;
        }
        made?;
        if progress.cancelled() {
            return Ok(false);
        }
        if written == 0 {
            bail!("the decoder gave no frames");
        }
        // The frame count in the file can be a little too high; more than that is a damaged file.
        if written + 5 < settings.count {
            bail!("the video stopped after {written} of {} frames: the recording is damaged", settings.count);
        }
        Ok(true)
    })
}

/// Filters the noise of all pictures. Each one needs the three after it.
fn denoise(
    denoiser: &mut Denoiser,
    pictures: Receiver<Vec<u8>>,
    back: &Sender<Vec<u8>>,
    out: &Sender<Vec<u8>>,
    used: &Receiver<Vec<u8>>,
) -> Result<()> {
    for picture in pictures {
        let mut clean = used.try_recv().unwrap_or_default();
        let ready = denoiser.push(&picture, &mut clean)?;
        back.send(picture).ok();
        if ready && out.send(clean).is_err() {
            return Ok(());
        }
    }
    loop {
        let mut clean = used.try_recv().unwrap_or_default();
        if !denoiser.finish(&mut clean)? || out.send(clean).is_err() {
            return Ok(());
        }
    }
}

/// The flat pictures of a camera that can move, from equirectangular frames.
struct Reframe<'a> {
    camera: &'a CameraPath,
    source: (usize, usize),
    size: (usize, usize),
    map: Option<(View, Remap)>,
    out: Vec<u8>,
}

impl<'a> Reframe<'a> {
    fn new(camera: &'a CameraPath, width: usize, size: (usize, usize)) -> Self {
        Reframe { camera, source: (width, width / 2), size, map: None, out: vec![0; frame_bytes(size.0, size.1)] }
    }

    fn make(&mut self, index: usize, frame: &[u8]) -> &[u8] {
        let view = self.camera.at(index);
        let map = match self.map.take() {
            Some((old, map)) if old == view => map,
            _ => Remap::new(&view, self.source, self.size),
        };
        map.apply(frame, &mut self.out);
        self.map = Some((view, map));
        &self.out
    }
}

/// The stitch and the flat view in one step on the GPU.
struct Direct<'a> {
    stitcher: FrameStitcher,
    gpu: GpuVideo,
    camera: &'a CameraPath,
    aspect: f32,
}

impl<'a> Direct<'a> {
    /// Fails if this computer or this picture size needs the way with a panorama.
    fn new(insv: &Insv, width: usize, size: (usize, usize), camera: &'a CameraPath) -> Result<Self> {
        let stitcher = insv.flat_stitcher(width / 2, size)?;
        let gpu = stitcher.gpu_video()?;
        Ok(Direct { stitcher, gpu, camera, aspect: size.0 as f32 / size.1 as f32 })
    }

    fn view(&self, index: usize) -> FlatView {
        flat_view(&self.camera.at(index), self.aspect)
    }
}

/// The camera for the stitch library: its z axis points back.
fn flat_view(view: &View, aspect: f32) -> FlatView {
    let m = view.matrix(aspect);
    FlatView {
        matrix: std::array::from_fn(|r| {
            std::array::from_fn(|c| if r == 2 { -m[3 * c + r] as f64 } else { m[3 * c + r] as f64 })
        }),
        distance: view.natural as f64,
        edge: view.edge() as f64,
    }
}

/// If the picture of this view shows the part that the seam flow changes: 12 degrees on each side of the seam, which is
/// the circle z = 0 of the camera.
fn shows_seam(view: &FlatView, rotation: &Mat3) -> bool {
    const POINTS: usize = 48;
    // The sine of 12 degrees, and more because of the space between the points and the rolling shutter.
    const NEAR: f64 = 0.27;
    let place = |i: usize| 2.0 * i as f64 / POINTS as f64 - 1.0;
    let (mut front, mut back) = (false, false);
    for i in 0..(POINTS + 1) * (POINTS + 1) {
        let d = apply(rotation, &view.ray(place(i % (POINTS + 1)), place(i / (POINTS + 1))));
        let z = d[2] / d.iter().map(|v| v * v).sum::<f64>().sqrt();
        front |= z < NEAR;
        back |= z > -NEAR;
    }
    front && back
}

/// The frames of a video that is already equirectangular.
fn read(
    source: &Source,
    settings: &Settings,
    width: usize,
    spare: &dyn Fn() -> Vec<u8>,
    out: Sender<Vec<u8>>,
    progress: &Progress,
) -> Result<()> {
    let mut decoder = source.decoder(width, settings.first, settings.count, Layout::Planar)?;
    while !progress.cancelled() {
        let mut frame = spare();
        frame.resize(source.frame_bytes(width), 0);
        if !decoder.read(&mut frame)? || out.send(frame).is_err() {
            break;
        }
    }
    Ok(())
}

/// A decoded frame. The other threads calculate its seam data while it waits.
struct Item {
    frame: Arc<Vec<u8>>,
    flow: Option<Receiver<insta360_stitch::Result<Option<FrameFlow>>>>,
    fusion: Option<Receiver<insta360_stitch::Result<FrameFusion>>>,
}

type Work<T> = (Arc<Vec<u8>>, Sender<insta360_stitch::Result<T>>);

fn stitch(
    source: &Source,
    insv: &Insv,
    settings: &Settings,
    width: usize,
    direct: Option<Direct>,
    spare: &dyn Fn() -> Vec<u8>,
    out: Sender<Vec<u8>>,
    progress: &Progress,
) -> Result<()> {
    let panorama = if direct.is_none() { Some(insv.frame_stitcher(width)?) } else { None };
    let Some(stitcher) = panorama.as_ref().or(direct.as_ref().map(|d| &d.stitcher)) else { return Ok(()) };
    let rotations = insv.motions(&source.probe, settings.stabilization, settings.first, settings.count)?;
    let mut decoder = source.decoder(width, settings.first, settings.count, Layout::Planar)?;
    let views: Option<Vec<FlatView>> =
        direct.as_ref().map(|d| (0..rotations.len()).map(|i| d.view(settings.first + i)).collect());
    // The frames that need the seam flow. A view that does not show the seam is the same without it.
    let seam: Vec<bool> = match &views {
        _ if !settings.seam_flow => vec![false; rotations.len()],
        Some(views) => views.iter().zip(&rotations).map(|(view, r)| shows_seam(view, &r.centre)).collect(),
        None => vec![true; rotations.len()],
    };
    let seam = &seam;
    // The colour fusion needs the full range, as the X5 records.
    let fuse = source.probe.full_range;

    let (items_tx, items) = bounded::<Item>(flow_workers());
    let (back_tx, back) = unbounded::<Vec<u8>>();
    let (flow_tx, flow_rx) = unbounded::<Work<Option<FrameFlow>>>();
    let (fusion_tx, fusion_rx) = unbounded::<Work<FrameFusion>>();
    std::thread::scope(|scope| {
        let reader = scope.spawn(move || -> Result<()> {
            for index in 0usize.. {
                if progress.cancelled() {
                    break;
                }
                let mut frame = back.try_recv().unwrap_or_default();
                frame.resize(source.frame_bytes(width), 0);
                if !decoder.read(&mut frame)? {
                    break;
                }
                let frame = Arc::new(frame);
                // Also for the frames near one that shows the seam: it uses the mean of their flows.
                let near = index.saturating_sub(FLOW_RADIUS)..(index + FLOW_RADIUS + 1).min(seam.len());
                let flow = seam.get(near).is_some_and(|near| near.contains(&true)).then(|| {
                    let (tx, rx) = bounded(1);
                    flow_tx.send((frame.clone(), tx)).ok();
                    rx
                });
                let fusion = fuse.then(|| {
                    let (tx, rx) = bounded(1);
                    fusion_tx.send((frame.clone(), tx)).ok();
                    rx
                });
                if items_tx.send(Item { frame, flow, fusion }).is_err() {
                    break;
                }
            }
            Ok(())
        });
        if settings.seam_flow {
            for _ in 0..flow_workers() {
                let work = flow_rx.clone();
                scope.spawn(move || {
                    for (frame, tx) in work {
                        let flow = stitcher.frame_flow(&frame);
                        // Before the answer: the receiver can then use the buffer again.
                        drop(frame);
                        tx.send(flow).ok();
                    }
                });
            }
        }
        drop(flow_rx);
        scope.spawn(move || {
            // Each solve starts from the frame before, thus one thread does all of them in order.
            let mut history = FusionHistory::default();
            for (frame, tx) in fusion_rx {
                let fusion = stitcher.frame_fusion_after(&frame, &mut history);
                drop(frame);
                tx.send(fusion).ok();
            }
        });
        // Moved into the scope: when this part stops, the reader stops too.
        let items = items;
        let mut maker = Maker { stitcher, direct: direct.as_ref(), gpu: None };
        if maker.direct.is_none() {
            maker.gpu = stitcher.gpu_video().ok();
        }
        let frames = Frames { rotations: &rotations, views: views.as_deref(), seam };
        let made = stitch_items(&maker, &frames, &items, &back_tx, spare, out, progress);
        drop(items);
        let read = reader.join().map_err(|_| anyhow!("the decoder thread stopped"))?;
        made.and(read)
    })
}

/// What makes the pictures: one GPU step for flat views, or panoramas on the GPU or the processor.
struct Maker<'a> {
    stitcher: &'a FrameStitcher,
    direct: Option<&'a Direct<'a>>,
    gpu: Option<GpuVideo>,
}

/// What is different for each frame.
struct Frames<'a> {
    rotations: &'a [FrameRotation],
    views: Option<&'a [FlatView]>,
    seam: &'a [bool],
}

fn stitch_items(
    maker: &Maker,
    frames: &Frames,
    items: &Receiver<Item>,
    back: &Sender<Vec<u8>>,
    spare: &dyn Fn() -> Vec<u8>,
    out: Sender<Vec<u8>>,
    progress: &Progress,
) -> Result<()> {
    let stitcher = maker.stitcher;
    let mut waiting: VecDeque<Item> = VecDeque::new();
    // The flows of the frames from `first_flow`. Some have none.
    let mut flows: VecDeque<Option<FrameFlow>> = VecDeque::new();
    let mut first_flow = 0;
    let mut open = true;
    for (index, rotation) in frames.rotations.iter().enumerate() {
        // The flow of this frame needs the frames after it.
        while open && waiting.len() <= FLOW_RADIUS {
            match items.recv() {
                Ok(item) => {
                    flows.push_back(match &item.flow {
                        Some(flow) => flow.recv().context("the seam thread stopped")??,
                        None => None,
                    });
                    waiting.push_back(item);
                }
                Err(_) => open = false,
            }
        }
        let Some(item) = waiting.pop_front() else { break };
        if progress.cancelled() {
            return Ok(());
        }
        while first_flow + FLOW_RADIUS < index && !flows.is_empty() {
            flows.pop_front();
            first_flow += 1;
        }
        let near: Vec<_> = flows.iter().take(index + FLOW_RADIUS + 1 - first_flow).flatten().collect();
        let flow = (frames.seam[index] && !near.is_empty()).then(|| FrameFlow::mean(&near));
        let fusion = item.fusion.map(|f| f.recv().context("the colour thread stopped")).transpose()?.transpose()?;
        let mut pano = spare();
        pano.resize(frame_bytes(stitcher.width(), stitcher.height()), 0);
        let (flow, fusion) = (flow.as_ref(), fusion.as_ref());
        // The GPU gives each frame one call later.
        let done = match (maker.direct, &maker.gpu, frames.views) {
            (Some(direct), _, Some(views)) => {
                stitcher.stitch_flat_gpu(&direct.gpu, &views[index], rotation, flow, fusion, &item.frame, pano)?
            }
            (_, Some(gpu), _) => stitcher.stitch_yuv420_gpu(gpu, rotation, flow, fusion, &item.frame, pano)?,
            _ => {
                stitcher.stitch_yuv420_full(rotation, flow, fusion, &item.frame, &mut pano)?;
                Some(pano)
            }
        };
        if let Ok(buffer) = Arc::try_unwrap(item.frame) {
            back.send(buffer).ok();
        }
        if let Some(done) = done
            && out.send(done).is_err()
        {
            return Ok(());
        }
    }
    if let Some(gpu) = maker.direct.map(|d| &d.gpu).or(maker.gpu.as_ref())
        && let Some(last) = stitcher.finish_gpu(gpu)?
    {
        out.send(last).ok();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_view_near_the_seam_needs_its_flow() {
        use insta360_stitch::math::IDENTITY;
        let shows = |yaw: f32, fov: f32| {
            let view = View { yaw, fov, ..View::default() };
            let natural = View { natural: 1.0, ..view };
            let [a, b] = [view, natural].map(|v| shows_seam(&flat_view(&v, 16.0 / 9.0), &IDENTITY));
            assert_eq!(a, b, "the projection keeps the horizontal field of view");
            a
        };
        // The seam is at 90 degrees from the front.
        assert!(!shows(0.0, 90.0) && !shows(180.0, 90.0) && !shows(20.0, 90.0));
        assert!(shows(90.0, 20.0) && shows(40.0, 90.0) && shows(-100.0, 60.0) && shows(15.0, 140.0));
        // The edge of the picture stops 11 degrees from the seam, then 25 degrees.
        assert!(shows(49.0, 60.0) && !shows(35.0, 60.0));
    }

    #[test]
    fn the_noise_filter_gives_each_picture_once_and_in_order() {
        const COUNT: usize = 9;
        for ready in [COUNT, 2, 0] {
            let mut denoiser = Denoiser::new(64, 64, 1.0).unwrap();
            let (pictures, input) = unbounded();
            let (back, returned) = unbounded();
            let (out, clean) = unbounded();
            // Steps that are too large for the filter to mix them.
            (0..ready).for_each(|i| pictures.send(vec![i as u8 * 28; frame_bytes(64, 64)]).unwrap());
            drop(pictures);
            denoise(&mut denoiser, input, &back, &out, &unbounded().1).unwrap();
            drop((back, out));
            let first: Vec<u8> = clean.iter().map(|p| p[0]).collect();
            assert_eq!(first, (0..ready).map(|i| i as u8 * 28).collect::<Vec<_>>());
            assert_eq!(returned.iter().count(), ready);
        }
    }

    /// Needs ffmpeg with libx264.
    #[test]
    fn exports_a_flat_part_and_cancels_without_a_trace() {
        let folder = std::env::temp_dir().join(format!("chamaleon-export-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let (input, output) = (folder.join("in.mp4"), folder.join("out.mp4"));
        let made = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1024x512:r=25:d=2"])
            .args(["-c:v", "libx264", "-preset", "ultrafast"])
            .arg(&input)
            .status();
        assert!(made.unwrap().success());
        let source = Source::open(&input, true).unwrap();
        let settings = Settings {
            output: Output::Flat { width: 320, height: 180, camera: View::default().into() },
            first: 10,
            count: 20,
            stabilization: Stabilization::Off,
            seam_flow: false,
            denoise: false,
            encoder: Encoder::X264,
            quality: 25,
        };

        let cancelled = Progress::default();
        cancelled.cancel.store(true, Ordering::Relaxed);
        assert!(!export(&source, &settings, &output, &cancelled).unwrap());
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 1, "only the input is left");

        assert!(export(&source, &settings, &output, &Progress::default()).unwrap());
        let made = crate::media::probe(&output).unwrap();
        assert_eq!((made.width, made.height, made.frames), (320, 180, 20));
        assert!(export(&source, &settings, &input, &Progress::default()).is_err(), "never replaces the input");
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// Needs a recording: CHAMALEON_TEST_FILE=VID.insv cargo test --release -- --include-ignored
    #[test]
    #[ignore]
    fn cancels_while_the_noise_filter_works() {
        let source = Source::open(Path::new(&std::env::var("CHAMALEON_TEST_FILE").unwrap()), false).unwrap();
        let folder = std::env::temp_dir().join(format!("chamaleon-cancel-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let settings = Settings {
            output: Output::Flat { width: 1280, height: 720, camera: View::default().into() },
            first: 0,
            count: 3000,
            stabilization: Stabilization::Off,
            seam_flow: true,
            denoise: true,
            encoder: Encoder::X264,
            quality: 30,
        };
        let progress = Progress::default();
        std::thread::scope(|scope| {
            let work = scope.spawn(|| export(&source, &settings, &folder.join("out.mp4"), &progress));
            while progress.done.load(Ordering::Relaxed) < 20 && !work.is_finished() {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            progress.cancel.store(true, Ordering::Relaxed);
            assert!(!work.join().unwrap().unwrap());
        });
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 0);
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
