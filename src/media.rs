//! The ffmpeg processes: probe, decoder, encoder. ffmpeg runs as a separate program, thus a decoder problem does not
//! stop the application, and its memory goes back to the system after each job.

use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;
use std::ffi::{OsStr, OsString};
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::thread::JoinHandle;

pub const VAAPI_DEVICE: &str = "/dev/dri/renderD128";

#[derive(Clone, Debug)]
pub struct Probe {
    pub width: usize,
    pub height: usize,
    /// The frame rate as ffmpeg writes it, for example "30000/1001".
    pub rate: String,
    pub fps: f64,
    pub frames: usize,
    pub video_streams: usize,
    pub audio_codec: Option<String>,
    pub full_range: bool,
    /// The colour options for a raw video input with the colours of this file.
    pub colour_args: Vec<String>,
    /// The date of the recording, as the file gives it.
    pub created: Option<String>,
}

impl Probe {
    pub fn seconds(&self, frame: usize) -> f64 {
        frame as f64 / self.fps
    }
}

/// A path that ffmpeg does not read as an option or a protocol.
fn file(path: &Path) -> OsString {
    let mut arg = OsString::from("file:");
    arg.push(path);
    arg
}

/// What ffmpeg opens: one file, or the files of one recording as if they were one. The value is the options and the
/// input.
#[derive(Clone, Debug)]
pub struct Input(Vec<OsString>);

impl Input {
    pub fn file(path: &Path) -> Self {
        Input(vec!["-i".into(), file(path)])
    }

    /// The files one after the other, with the length of each in seconds. The list goes into the argument, thus there
    /// is no temporary file. Only for videos without B-frames, as the camera makes them: with them, ffmpeg can seek to
    /// the wrong file.
    pub fn joined(parts: &[(PathBuf, f64)]) -> Result<Self> {
        let mut list = OsString::from("data:text/plain,ffconcat version 1.0\n");
        for (path, seconds) in parts {
            let path = std::path::absolute(path)?;
            let quoted = path.as_os_str().as_bytes().split(|&b| b == b'\'').collect::<Vec<_>>().join(&b"'\\''"[..]);
            list.push("file 'file:");
            list.push(OsString::from_vec(quoted));
            list.push(format!("'\nduration {seconds:.6}\n"));
        }
        let mut args: Vec<OsString> =
            ["-f", "concat", "-safe", "0", "-protocol_whitelist", "file,data", "-i"].map(OsString::from).into();
        args.push(list);
        Ok(Input(args))
    }
}

pub fn probe(path: &Path) -> Result<Probe> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-show_streams", "-show_format", "-of", "json"])
        .arg(file(path))
        .stdin(Stdio::null())
        .output()
        .context("cannot start ffprobe (is ffmpeg installed?)")?;
    if !out.status.success() {
        bail!("ffprobe cannot read the file: {}", String::from_utf8_lossy(&out.stderr).trim());
    }
    parse_probe(&serde_json::from_slice(&out.stdout)?)
}

fn parse_probe(json: &Value) -> Result<Probe> {
    let streams = json["streams"].as_array().context("the file has no streams")?;
    let of_type = |kind: &'static str| {
        streams.iter().filter(move |s| s["codec_type"] == kind && s["disposition"]["attached_pic"] != 1)
    };
    let video: Vec<_> = of_type("video").collect();
    let first = *video.first().context("the file has no video")?;
    let text = |key: &str| first[key].as_str();
    let ratio = |s: &str| {
        let (n, d) = s.split_once('/')?;
        let (n, d): (f64, f64) = (n.parse().ok()?, d.parse().ok()?);
        (n > 0.0 && d > 0.0).then_some(n / d)
    };
    let (rate, fps) = ["avg_frame_rate", "r_frame_rate"]
        .iter()
        .find_map(|k| text(k).and_then(|s| Some((s.to_string(), ratio(s)?))))
        .context("the video has no frame rate")?;
    let number = |v: &Value| v.as_str().and_then(|s| s.parse::<f64>().ok());
    let frames = video
        .iter()
        .map(|s| {
            number(&s["nb_frames"])
                .or_else(|| Some(number(&s["duration"]).or_else(|| number(&json["format"]["duration"]))? * fps))
        })
        .collect::<Option<Vec<_>>>()
        .and_then(|counts| counts.into_iter().reduce(f64::min))
        .context("the video has no duration")?;
    if frames < 1.0 {
        bail!("the video has no frames");
    }
    let size = |key: &str| first[key].as_u64().map(|v| v as usize).context("the video has no size");
    let options = [
        ("color_range", "-color_range"),
        ("color_space", "-colorspace"),
        ("color_primaries", "-color_primaries"),
        ("color_transfer", "-color_trc"),
    ];
    let colour_args = options
        .iter()
        .filter_map(|(key, option)| Some((option, text(key).filter(|v| !matches!(*v, "unknown" | "reserved"))?)))
        .flat_map(|(option, value)| [option.to_string(), value.to_string()])
        .collect();
    Ok(Probe {
        width: size("width")?,
        height: size("height")?,
        rate,
        fps,
        frames: frames as usize,
        video_streams: video.len(),
        audio_codec: of_type("audio").next().and_then(|s| s["codec_name"].as_str()).map(String::from),
        full_range: text("color_range") == Some("pc"),
        colour_args,
        created: json["format"]["tags"]["creation_time"].as_str().map(String::from),
    })
}

/// An ffmpeg process. It stops when the value is dropped.
struct Process {
    child: Child,
    errors: Option<JoinHandle<String>>,
}

impl Process {
    fn start(command: &mut Command) -> Result<Self> {
        // If the app is killed, ffmpeg must not continue alone. Linux sends the signal when the thread that started the
        // process ends: each one is started by the thread that uses it.
        // SAFETY: `prctl` is a system call without memory access, thus it is allowed between fork and exec.
        unsafe {
            command.pre_exec(|| {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
                Ok(())
            });
        }
        let mut child = command.stderr(Stdio::piped()).spawn().context("cannot start ffmpeg (is it installed?)")?;
        let mut stderr = child.stderr.take().context("no error pipe")?;
        // ffmpeg stops when this pipe is full, thus a thread reads it.
        let errors = std::thread::spawn(move || {
            let (mut text, mut buffer) = (Vec::new(), [0; 4096]);
            while let Ok(n @ 1..) = stderr.read(&mut buffer) {
                if text.len() < 16_384 {
                    text.extend_from_slice(&buffer[..n]);
                }
            }
            String::from_utf8_lossy(&text).trim().to_string()
        });
        Ok(Process { child, errors: Some(errors) })
    }

    /// Waits for the end of the process, and gives its error messages if it failed.
    fn finish(&mut self) -> Result<()> {
        let status = self.child.wait()?;
        let errors = self.errors.take().and_then(|t| t.join().ok()).unwrap_or_default();
        if !status.success() {
            let last: Vec<_> = errors.lines().rev().take(6).collect();
            bail!("ffmpeg failed ({status}): {}", last.into_iter().rev().collect::<Vec<_>>().join("\n"));
        }
        Ok(())
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        self.child.kill().ok();
        self.child.wait().ok();
    }
}

/// How the chroma samples are stored.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// Two planes (yuv420p), for the stitch library and the encoder.
    Planar,
    /// Pairs (NV12), as the hardware decoder gives them: no conversion.
    Pairs,
}

/// What the decoder gives.
pub struct DecodeJob<'a> {
    pub input: &'a Input,
    pub probe: &'a Probe,
    /// Two lens streams, lens 0 first. Lens 0 is the second video stream of an .insv file.
    pub dual: bool,
    /// The size of each stream after the decoder.
    pub size: (usize, usize),
    pub first: usize,
    pub count: usize,
    pub hardware: bool,
    pub layout: Layout,
}

/// Gives raw YUV 4:2:0 frames, with the range of the source.
pub struct Decoder {
    /// One process for each lens: they work at the same time, and no filter has to join their pictures.
    streams: Vec<Stream>,
    layout: Layout,
}

struct Stream {
    // Before `process`: the pipe closes first.
    stdout: ChildStdout,
    process: Process,
    size: (usize, usize),
    /// The pipe has pairs, but the frame needs planes. This holds the pairs.
    pairs: Option<Vec<u8>>,
}

/// The default pipe of 64 kB needs hundreds of thread switches for a frame.
fn enlarge(pipe: &impl AsRawFd) {
    // SAFETY: the descriptor is open. If the system refuses, the pipe keeps its size.
    unsafe { libc::fcntl(pipe.as_raw_fd(), libc::F_SETPIPE_SZ, 1 << 20) };
}

impl Decoder {
    pub fn start(job: &DecodeJob) -> Result<Self> {
        // Lens 0 comes first.
        let numbers: &[usize] = if job.dual { &[1, 0] } else { &[0] };
        let streams = numbers.iter().map(|&number| Stream::start(job, number)).collect::<Result<_>>()?;
        Ok(Decoder { streams, layout: job.layout })
    }

    /// Reads the next frame. `false`: the end of the video.
    pub fn read(&mut self, frame: &mut [u8]) -> Result<bool> {
        let mut parts = split(frame, self.streams.len(), self.layout)?.into_iter();
        std::thread::scope(|scope| {
            let mut streams = self.streams.iter_mut().zip(&mut parts);
            let Some((first, part)) = streams.next() else { return Ok(false) };
            let others: Vec<_> = streams.map(|(stream, part)| scope.spawn(move || stream.read(part))).collect();
            let mut more = first.read(part)?;
            for other in others {
                more &= other.join().map_err(|_| anyhow!("a decoder thread stopped"))??;
            }
            Ok(more)
        })
    }
}

/// The planes of one stream in a frame: the luma, and the pairs, or Cb and Cr.
struct Part<'a> {
    luma: &'a mut [u8],
    chroma: Vec<&'a mut [u8]>,
}

/// A frame has the luma of all streams, then their pairs, or their Cb and then their Cr.
fn split(frame: &mut [u8], streams: usize, layout: Layout) -> Result<Vec<Part<'_>>> {
    if frame.is_empty() || !frame.len().is_multiple_of(6 * streams) {
        bail!("a frame cannot have {} bytes", frame.len());
    }
    let one = frame.len() / streams * 2 / 3;
    let (luma, mut chroma) = frame.split_at_mut(one * streams);
    let mut parts: Vec<_> = luma.chunks_mut(one).map(|luma| Part { luma, chroma: Vec::new() }).collect();
    let planes = if layout == Layout::Pairs { 1 } else { 2 };
    for _ in 0..planes {
        for part in &mut parts {
            let (plane, rest) = chroma.split_at_mut(one / 2 / planes);
            part.chroma.push(plane);
            chroma = rest;
        }
    }
    Ok(parts)
}

impl Stream {
    fn start(job: &DecodeJob, number: usize) -> Result<Self> {
        // The hardware decoder has pairs. A change to planes is faster here than in ffmpeg.
        let format = match job.layout {
            _ if job.hardware => "nv12",
            Layout::Pairs => "nv12",
            Layout::Planar if job.probe.full_range => "yuvj420p",
            Layout::Planar => "yuv420p",
        };
        let (w, h) = job.size;
        let scaled = (w, h) != (job.probe.width, job.probe.height);
        let scale = match (job.hardware, scaled) {
            // The scaler of the GPU: only the small frame comes back through system memory.
            (true, true) => format!("scale_vaapi=w={w}:h={h}:format=nv12,hwdownload"),
            (true, false) => "hwdownload".to_string(),
            (false, true) => format!("scale={w}:{h}:flags=area"),
            (false, false) => "null".to_string(),
        };
        let filter = format!("[0:v:{number}]{scale},format={format}[v]");
        let mut command = Command::new("ffmpeg");
        command.args(["-v", "error", "-nostdin"]);
        if job.hardware {
            command.args(["-hwaccel", "vaapi", "-hwaccel_device", VAAPI_DEVICE, "-hwaccel_output_format", "vaapi"]);
            command.args(["-threads", "2"]);
        } else {
            // Frame threads cost a lot of memory for large frames.
            command.args(["-threads", "4"]);
        }
        if job.first > 0 {
            // Half a frame before: rounding does not skip the frame.
            command.args(["-ss", &format!("{:.6}", (job.first as f64 - 0.5) / job.probe.fps)]);
        }
        command
            .args(&job.input.0)
            .args(["-filter_complex", &filter, "-map", "[v]", "-fps_mode", "passthrough"])
            .args(["-frames:v", &job.count.to_string(), "-f", "rawvideo", "-pix_fmt", format, "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped());
        let mut process = Process::start(&mut command)?;
        let stdout = process.child.stdout.take().context("no output pipe")?;
        enlarge(&stdout);
        let pairs = (job.hardware && job.layout == Layout::Planar).then(|| vec![0; w * h / 2]);
        Ok(Stream { stdout, process, size: (w, h), pairs })
    }

    fn read(&mut self, part: Part) -> Result<bool> {
        if part.luma.len() != self.size.0 * self.size.1 {
            bail!("the frame buffer has the wrong size");
        }
        let result = match (&mut self.pairs, part.chroma) {
            (Some(pairs), mut chroma) if chroma.len() == 2 => {
                let done = self.stdout.read_exact(part.luma).and_then(|()| self.stdout.read_exact(pairs));
                let (cb, cr) = chroma.split_at_mut(1);
                for ((pair, b), r) in pairs.chunks_exact(2).zip(cb[0].iter_mut()).zip(cr[0].iter_mut()) {
                    (*b, *r) = (pair[0], pair[1]);
                }
                done
            }
            (_, chroma) => self
                .stdout
                .read_exact(part.luma)
                .and_then(|()| chroma.into_iter().try_for_each(|plane| self.stdout.read_exact(plane))),
        };
        match result {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => self.process.finish().map(|()| false),
            Err(e) => Err(e.into()),
        }
    }
}

/// The filter that puts silence in the gaps: sample n is then always at the time n / rate. By default it ignores a gap
/// below 0.1 s, but a new file of a recording has one of 50 to 80 ms before it, and the sound would come too early.
const FILL_GAPS: &str = "aresample=async=1:min_hard_comp=0.01:first_pts=0";

pub const AUDIO_RATE: usize = 48_000;
pub const AUDIO_CHANNELS: usize = 2;

/// Gives the sound of a video as interleaved 32-bit floats.
pub struct AudioDecoder {
    stdout: ChildStdout,
    _process: Process,
}

impl AudioDecoder {
    pub fn start(input: &Input, seconds: f64) -> Result<Self> {
        let mut command = Command::new("ffmpeg");
        command
            .args(["-v", "error", "-nostdin", "-ss", &format!("{seconds:.6}")])
            .args(&input.0)
            .args(["-map", "0:a:0", "-af", FILL_GAPS])
            .args(["-f", "f32le", "-ar", &AUDIO_RATE.to_string(), "-ac", &AUDIO_CHANNELS.to_string(), "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped());
        let mut process = Process::start(&mut command)?;
        let stdout = process.child.stdout.take().context("no output pipe")?;
        Ok(AudioDecoder { stdout, _process: process })
    }

    /// Fills `samples`. `false`: the end of the sound.
    pub fn read(&mut self, samples: &mut [u8]) -> Result<bool> {
        match self.stdout.read_exact(samples) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(false),
            Err(e) => Err(e.into()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoder {
    HevcVaapi,
    H264Vaapi,
    X264,
    X265,
}

impl Encoder {
    pub const ALL: [Encoder; 4] = [Encoder::HevcVaapi, Encoder::H264Vaapi, Encoder::X264, Encoder::X265];

    pub fn label(self) -> &'static str {
        match self {
            Encoder::HevcVaapi => "H.265 (GPU)",
            Encoder::H264Vaapi => "H.264 (GPU)",
            Encoder::X264 => "H.264 (CPU)",
            Encoder::X265 => "H.265 (CPU, slow)",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Encoder::HevcVaapi => "hevc_vaapi",
            Encoder::H264Vaapi => "h264_vaapi",
            Encoder::X264 => "libx264",
            Encoder::X265 => "libx265",
        }
    }

    fn is_vaapi(self) -> bool {
        matches!(self, Encoder::HevcVaapi | Encoder::H264Vaapi)
    }

    /// The encoders in `available` that can do this size. H.264 hardware stops at 4096 pixels.
    pub fn fits(self, width: usize, height: usize) -> bool {
        self != Encoder::H264Vaapi || (width <= 4096 && height <= 4096)
    }

    /// The encoders that work on this computer.
    pub fn available() -> Vec<Encoder> {
        std::thread::scope(|scope| {
            let tests = Self::ALL.map(|e| (e, scope.spawn(move || e.works())));
            tests.into_iter().filter_map(|(e, test)| test.join().is_ok_and(|ok| ok).then_some(e)).collect()
        })
    }

    /// Encodes a test picture, decodes it and compares the two. An exit code is not sufficient: a driver can write a
    /// damaged video without an error.
    fn works(self) -> bool {
        const TEST: [&str; 4] = ["-f", "lavfi", "-i", "testsrc2=s=640x360:r=30,noise=alls=20,format=yuv420p"];
        let path = std::env::temp_dir().join(format!("chamaleon-test-{}-{}.mp4", self.name(), std::process::id()));
        let raw = |input: &[&OsStr]| -> Option<Vec<u8>> {
            let mut command = Command::new("ffmpeg");
            command.args(["-v", "error", "-nostdin"]).args(input);
            command.args(["-frames:v", "3", "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1"]);
            Some(command.stdin(Stdio::null()).output().ok()?.stdout)
        };
        let mut command = Command::new("ffmpeg");
        command.args(["-v", "error", "-nostdin", "-y"]);
        self.device_args(&mut command);
        command.args(TEST).args(["-frames:v", "3"]);
        self.codec_args(&mut command, 20, 30.0);
        command.arg(file(&path)).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        let encoded = command.status().is_ok_and(|s| s.success());
        let pictures = encoded
            .then(|| Some((raw(&TEST.map(OsStr::new))?, raw(&[OsStr::new("-i"), &file(&path)])?)))
            .flatten();
        std::fs::remove_file(&path).ok();
        pictures.is_some_and(|(expected, got)| {
            let error: u64 = expected.iter().zip(&got).map(|(a, b)| a.abs_diff(*b) as u64).sum();
            !expected.is_empty() && expected.len() == got.len() && error / (expected.len() as u64) < 8
        })
    }

    fn device_args(self, command: &mut Command) {
        if self.is_vaapi() {
            command.args(["-vaapi_device", VAAPI_DEVICE]);
        }
    }

    /// `quality` is a quantizer: lower is better.
    fn codec_args(self, command: &mut Command, quality: u8, fps: f64) {
        let quality = quality.to_string();
        if self.is_vaapi() {
            command.args(["-vf", "format=nv12,hwupload", "-c:v", self.name(), "-rc_mode", "CQP", "-qp", &quality]);
        } else {
            let preset = if self == Encoder::X264 { "fast" } else { "veryfast" };
            command.args(["-c:v", self.name(), "-preset", preset, "-crf", &quality, "-pix_fmt", "yuv420p"]);
            if self == Encoder::X265 {
                command.args(["-x265-params", "log-level=error"]);
            }
        }
        // One key frame each second: the players and the preview seek fast.
        command.args(["-g", &format!("{}", fps.round().max(1.0))]);
        // Apple players need this tag. It moves the stream headers out of the video, and the headers of ffmpeg are not
        // the ones that the Radeon driver uses: a VAAPI video with this tag is damaged.
        if self == Encoder::X265 {
            command.args(["-tag:v", "hvc1"]);
        }
    }
}

pub struct EncodeJob<'a> {
    /// The audio and the metadata come from this file.
    pub source: &'a Input,
    /// The range has parts of two files: a copy of the sound would have a gap that some players skip.
    pub crosses_files: bool,
    pub probe: &'a Probe,
    pub size: (usize, usize),
    pub first: usize,
    pub count: usize,
    pub encoder: Encoder,
    pub quality: u8,
    /// Puts the index at the start of the file.
    pub fast_start: bool,
    pub output: &'a Path,
}

pub struct EncoderProcess {
    stdin: Option<ChildStdin>,
    process: Process,
}

impl EncoderProcess {
    pub fn start(job: &EncodeJob) -> Result<Self> {
        let probe = job.probe;
        let mut command = Command::new("ffmpeg");
        command.args(["-v", "error", "-y"]);
        job.encoder.device_args(&mut command);
        command
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", &format!("{}x{}", job.size.0, job.size.1)])
            .args(["-framerate", &probe.rate])
            // On the input: ffmpeg then does not convert the range.
            .args(&probe.colour_args)
            .args(["-i", "pipe:0"])
            .args(["-ss", &format!("{:.6}", probe.seconds(job.first))])
            .args(["-t", &format!("{:.6}", probe.seconds(job.count))])
            .args(&job.source.0)
            .args(["-map", "0:v:0", "-map", "1:a:0?", "-map_metadata", "1"]);
        // Joined files give no date.
        if let Some(created) = &probe.created {
            command.args(["-metadata", &format!("creation_time={created}")]);
        }
        job.encoder.codec_args(&mut command, job.quality, probe.fps);
        match probe.audio_codec.as_deref() {
            Some("aac") if !job.crosses_files => command.args(["-c:a", "copy"]),
            _ if job.crosses_files => {
                command.args(["-af", FILL_GAPS, "-c:a", "aac", "-b:a", "256k"])
            }
            _ => command.args(["-c:a", "aac", "-b:a", "256k"]),
        };
        if job.fast_start {
            command.args(["-movflags", "+faststart"]);
        }
        command.args(["-f", "mp4"]).arg(file(job.output)).stdin(Stdio::piped()).stdout(Stdio::null());
        let mut process = Process::start(&mut command)?;
        let stdin = process.child.stdin.take();
        stdin.iter().for_each(enlarge);
        Ok(EncoderProcess { stdin, process })
    }

    pub fn write(&mut self, frame: &[u8]) -> Result<()> {
        let pipe = self.stdin.as_mut().context("the encoder is closed")?;
        if let Err(error) = pipe.write_all(frame) {
            // The message of ffmpeg tells more than "broken pipe".
            self.finish()?;
            return Err(error.into());
        }
        Ok(())
    }

    pub fn finish(&mut self) -> Result<()> {
        drop(self.stdin.take());
        self.process.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_frame_has_the_planes_of_both_lenses_in_order() {
        let mut frame: Vec<u8> = (0..12).collect();
        let planes = |layout, frame: &mut [u8]| -> Vec<(Vec<u8>, Vec<Vec<u8>>)> {
            let parts = split(frame, 2, layout).unwrap();
            parts.iter().map(|p| (p.luma.to_vec(), p.chroma.iter().map(|c| c.to_vec()).collect())).collect()
        };
        let planar = planes(Layout::Planar, &mut frame);
        assert_eq!(planar[0], (vec![0, 1, 2, 3], vec![vec![8], vec![10]]));
        assert_eq!(planar[1], (vec![4, 5, 6, 7], vec![vec![9], vec![11]]));
        assert_eq!(planes(Layout::Pairs, &mut frame)[1], (vec![4, 5, 6, 7], vec![vec![10, 11]]));
        assert!(split(&mut frame[..11], 2, Layout::Planar).is_err());
    }

    /// CHAMALEON_TEST_FILE=VID.insv cargo test --release -- --ignored
    #[test]
    #[ignore = "needs a recording"]
    fn both_decoders_give_the_picture_of_one_ffmpeg() {
        let path = std::env::var_os("CHAMALEON_TEST_FILE").expect("CHAMALEON_TEST_FILE has a recording");
        let source = crate::source::Source::open(Path::new(&path), false).unwrap();
        let width = source.native_width();
        let (first, time) = (100, format!("{:.6}", 99.5 / source.probe.fps));
        let joined = "[0:v:1][0:v:0]vstack,format=yuvj420p[v]";
        let expected = Command::new("ffmpeg")
            .args(["-v", "error", "-nostdin", "-ss", &time, "-i"])
            .arg(&path)
            .args(["-filter_complex", joined, "-map", "[v]", "-fps_mode", "passthrough", "-frames:v", "2"])
            .args(["-f", "rawvideo", "pipe:1"])
            .output()
            .unwrap()
            .stdout;
        let size = source.frame_bytes(width);
        assert_eq!(expected.len(), 2 * size);
        for hardware in [false, true] {
            let mut decoder = Decoder::start(&DecodeJob {
                input: &source.input,
                probe: &source.probe,
                dual: true,
                size: source.stream_size(width),
                first,
                count: 2,
                hardware,
                layout: Layout::Planar,
            })
            .unwrap();
            let mut frame = vec![0; size];
            for (n, expected) in expected.chunks(size).enumerate() {
                assert!(decoder.read(&mut frame).unwrap());
                let different = frame.iter().zip(expected).filter(|(a, b)| a != b).count();
                let place = frame.iter().zip(expected).position(|(a, b)| a != b);
                assert_eq!(different, 0, "frame {n}, hardware {hardware}, of {size}, first at {place:?}");
            }
            assert!(!decoder.read(&mut frame).unwrap(), "the end");
        }
    }

    /// Needs ffmpeg with libx264.
    #[test]
    fn ffmpeg_reads_joined_files_as_one() {
        let folder = std::env::temp_dir().join(format!("chamaleon joined' {}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let parts = [40, 200].map(|grey: u8| {
            let path = folder.join(format!("it's {grey}.mp4"));
            let input = format!("color=c=0x{grey:02x}{grey:02x}{grey:02x}:s=64x32:r=25:d=1");
            let made = Command::new("ffmpeg")
                .args(["-v", "error", "-f", "lavfi", "-i", &input, "-c:v", "libx264", "-bf", "0", "-pix_fmt", "yuv420p"])
                .arg(&path)
                .status();
            assert!(made.unwrap().success());
            (path, 1.0)
        });
        let mut probe = probe(&parts[0].0).unwrap();
        probe.frames = 50;
        let input = Input::joined(&parts).unwrap();
        // Over the end of the first file, and from the middle of the second one.
        for (first, count, dark) in [(20, 10, 5), (40, 10, 0)] {
            let job = DecodeJob {
                input: &input,
                probe: &probe,
                dual: false,
                size: (64, 32),
                first,
                count,
                hardware: false,
                layout: Layout::Planar,
            };
            let mut decoder = Decoder::start(&job).unwrap();
            let mut frame = vec![0; 64 * 32 * 3 / 2];
            for i in 0..count {
                assert!(decoder.read(&mut frame).unwrap());
                assert_eq!(frame[0] < 100, i < dark, "frame {i} from {first}");
            }
            assert!(!decoder.read(&mut frame).unwrap());
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn probe_uses_the_shorter_lens_stream() {
        let stream = |frames: &str| {
            json!({"codec_type": "video", "width": 2880, "height": 2880, "nb_frames": frames,
                   "avg_frame_rate": "30000/1001", "color_range": "pc", "color_space": "bt709",
                   "color_transfer": "unknown"})
        };
        let audio = json!({"codec_type": "audio", "codec_name": "aac"});
        let p = parse_probe(&json!({"streams": [stream("100"), stream("99"), audio]})).unwrap();
        assert_eq!((p.width, p.frames, p.video_streams), (2880, 99, 2));
        assert!(p.full_range && (p.fps - 29.97).abs() < 0.01);
        assert_eq!(p.colour_args, ["-color_range", "pc", "-colorspace", "bt709"]);
        assert_eq!(p.audio_codec.as_deref(), Some("aac"));
    }

    #[test]
    fn probe_refuses_a_file_without_video() {
        assert!(parse_probe(&json!({"streams": [{"codec_type": "audio"}]})).is_err());
    }

    /// Needs ffmpeg with libx264.
    #[test]
    fn the_software_encoder_passes_its_test() {
        assert!(Encoder::X264.works());
    }
}
