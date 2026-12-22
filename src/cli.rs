//! `chamaleon export`: the same export as in the window, for scripts.

use crate::camera::CameraPath;
use crate::export::{Output, Progress, Settings, export};
use crate::media::Encoder;
use crate::reframe::{MAX_FOV, MIN_FOV, View};
use crate::source::{Source, Stabilization};
use anyhow::{Context, Result, bail};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

pub const HELP: &str = "\
chamaleon [FILE]                         opens the window
chamaleon export INPUT OUTPUT [options]  exports without a window

INPUT is an Insta360 .insv recording or an equirectangular (2:1) video.
The camera starts a new file after 30 minutes: all files of the recording open as one
video, and all times are from the start of its first file.

  --flat WxH          a flat video of this size (without it: the stitched 360 video)
  --yaw, --pitch, --roll, --fov DEGREES
                      the camera of the flat video (default 0, 0, 0, 90)
  --key SECONDS:YAW,PITCH,ROLL,FOV
                      a moving camera: its view at this time of INPUT. Use it for each key.
                      Between two keys, the camera takes the short way
  --natural-edges PERCENT
                      0 to 100: people at the sides of a wide view keep their shape, but level
                      lines become curves (default 0). For the whole video
  --width PIXELS      the width of the 360 video (default: the full resolution)
  --start, --end SECONDS
  --single            opens only this file of a recording with more files
  --stabilization lock|follow|off
  --encoder hevc_vaapi|h264_vaapi|libx264|libx265
                      (default: the first one that works)
  --quality N         0 to 51, lower is better (default 22)
  --denoise           filters the noise (slower for a 360 video)
  --no-seam-flow      does not align near objects at the seam (faster)
  -y                  replaces an output that exists";

pub fn run(args: Vec<String>) -> Result<()> {
    let mut files = Vec::new();
    let (mut flat, mut width, mut view) = (None, None, View::default());
    let (mut fixed, mut natural) = (false, 0.0);
    let mut keys: Vec<(f64, View)> = Vec::new();
    let (mut start, mut end) = (None, None);
    let (mut mode, mut encoder, mut quality) = (None, None, 22);
    let mut whole = true;
    let (mut denoise, mut seam_flow, mut replace) = (false, true, false);
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        fixed |= matches!(arg.as_str(), "--yaw" | "--pitch" | "--roll" | "--fov");
        match arg.as_str() {
            "--key" => keys.push(key(&value()?)?),
            "--flat" => {
                let text = value()?;
                let (w, h) = text.split_once('x').context("--flat needs a size, for example 1920x1080")?;
                flat = Some((w.parse()?, h.parse()?));
            }
            "--yaw" => view.yaw = value()?.parse()?,
            "--pitch" => view.pitch = value()?.parse()?,
            "--roll" => view.roll = value()?.parse()?,
            "--fov" => {
                view.fov = value()?.parse()?;
                check_fov(view.fov)?;
            }
            "--natural-edges" => {
                let percent: f32 = value()?.parse()?;
                if !(0.0..=100.0).contains(&percent) {
                    bail!("--natural-edges must be from 0 to 100");
                }
                natural = percent / 100.0;
            }
            "--width" => width = Some(value()?.parse()?),
            "--start" => start = Some(value()?.parse::<f64>()?),
            "--end" => end = Some(value()?.parse::<f64>()?),
            "--stabilization" => {
                mode = Some(match value()?.as_str() {
                    "lock" => Stabilization::Lock,
                    "follow" => Stabilization::Follow,
                    "off" => Stabilization::Off,
                    other => bail!("unknown stabilization {other}"),
                })
            }
            "--encoder" => {
                let name = value()?;
                encoder =
                    Some(Encoder::ALL.into_iter().find(|e| e.name() == name).context("unknown encoder")?);
            }
            "--quality" => quality = value()?.parse()?,
            "--single" => whole = false,
            "--denoise" => denoise = true,
            "--no-seam-flow" => seam_flow = false,
            "-y" => replace = true,
            _ if arg.starts_with('-') => bail!("unknown option {arg}\n\n{HELP}"),
            _ => files.push(PathBuf::from(arg)),
        }
    }
    let [input, output] = files.as_slice() else { bail!("give an input and an output\n\n{HELP}") };
    if !keys.is_empty() && (fixed || flat.is_none()) {
        bail!("--key needs --flat, and replaces --yaw, --pitch, --roll and --fov");
    }
    if output.exists() && !replace {
        bail!("{} exists. Use -y to replace it", output.display());
    }
    let opened = Instant::now();
    let source = Source::open(input, whole)?;
    let probe = &source.probe;
    eprintln!(
        "{} frames at {:.2} fps, opened in {:.1} s, {} decoder",
        probe.frames,
        probe.fps,
        opened.elapsed().as_secs_f64(),
        if source.hardware_decode { "GPU" } else { "CPU" }
    );
    if source.parts.len() > 1 {
        for part in &source.parts {
            eprintln!("  from {:.1} s: {}", probe.seconds(part.first), part.path.display());
        }
    }
    if let Some(note) = &source.note {
        eprintln!("{note}");
    }
    let frame = |t: f64| ((t * probe.fps).round().max(0.0) as usize).min(probe.frames);
    let first = start.map_or(0, frame);
    let last = end.map_or(probe.frames, frame);
    let mut camera = CameraPath::default();
    for (time, view) in keys {
        camera.set(frame(time), view);
    }
    if camera.is_empty() {
        camera = view.normalized().into();
    }
    camera.set_natural(natural);
    let output_kind = match flat {
        Some((width, height)) => Output::Flat { width, height, camera },
        None => Output::Panorama { width: source.fit_width(width.unwrap_or(usize::MAX)) },
    };
    let (w, h) = match output_kind {
        Output::Panorama { width } => (width, width / 2),
        Output::Flat { width, height, .. } => (width, height),
    };
    let encoder = match encoder {
        Some(encoder) => encoder,
        None => Encoder::available().into_iter().find(|e| e.fits(w, h)).context("ffmpeg has no usable encoder")?,
    };
    let settings = Settings {
        output: output_kind,
        first,
        count: last.saturating_sub(first),
        stabilization: mode
            .unwrap_or_else(|| source.insv.as_ref().map_or(Stabilization::Off, |i| i.default_mode)),
        seam_flow,
        denoise,
        encoder,
        quality,
    };
    let progress = Progress::default();
    let started = Instant::now();
    std::thread::scope(|scope| {
        let work = scope.spawn(|| export(&source, &settings, output, &progress));
        while !work.is_finished() {
            std::thread::sleep(Duration::from_millis(200));
            let done = progress.done.load(Ordering::Relaxed);
            eprint!(
                "\r{done}/{} frames, {:.1} fps ",
                settings.count,
                done as f64 / started.elapsed().as_secs_f64()
            );
        }
        eprintln!();
        work.join().unwrap_or_else(|_| bail!("the export stopped"))
    })?;
    eprintln!("{} ({}, {w} x {h})", output.display(), encoder.name());
    Ok(())
}

fn check_fov(fov: f32) -> Result<()> {
    if !(MIN_FOV..=MAX_FOV).contains(&fov) {
        bail!("the field of view must be from {MIN_FOV} to {MAX_FOV}");
    }
    Ok(())
}

/// Reads `SECONDS:YAW,PITCH,ROLL,FOV`.
fn key(text: &str) -> Result<(f64, View)> {
    let read = || {
        let (time, view) = text.split_once(':')?;
        let numbers: Vec<f32> = view.split(',').map(|v| v.trim().parse().ok()).collect::<Option<_>>()?;
        let time: f64 = time.trim().parse().ok()?;
        let [yaw, pitch, roll, fov] = numbers[..] else { return None };
        (time.is_finite() && numbers.iter().all(|n| n.is_finite())).then_some((time, View { yaw, pitch, roll, fov, natural: 0.0 }))
    };
    let (time, view) = read().with_context(|| format!("--key {text} is not SECONDS:YAW,PITCH,ROLL,FOV"))?;
    check_fov(view.fov)?;
    Ok((time, view.normalized()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_key() {
        assert_eq!(key("12.5:-30,10,0,75").unwrap(), (12.5, View { yaw: -30.0, pitch: 10.0, roll: 0.0, fov: 75.0, natural: 0.0 }));
        for wrong in ["12", "1:2,3,4", "x:0,0,0,90", "1:0,0,0,5", "1:NaN,0,0,90"] {
            assert!(key(wrong).is_err(), "{wrong}");
        }
    }
}
