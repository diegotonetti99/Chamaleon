//! The files of one recording. After 30 minutes, the camera closes its file and continues in a new one: the names have
//! the same start time and the next number (VID_20260101_120000_00_001.insv, then _002).
//!
//! No frame is missing between two files, and all have the same clock. The motion data must be one stream too: a file by
//! itself starts with a new view direction, and the picture would jump at each new file.

use crate::media::{Probe, probe};
use anyhow::{Context, Result, bail};
use insta360_stitch::{Exposure, Imu, Trailer, read_imu, read_trailer};
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

pub struct Part {
    pub path: PathBuf,
    pub probe: Probe,
    trailer: Trailer,
    imu: Imu,
}

pub struct Recording {
    /// In their order, at least one.
    pub parts: Vec<Part>,
    /// Why the recording stops at a file that has the next number.
    pub note: Option<String>,
}

/// The longest time between the last frame of a file and the first frame of the next one (microseconds).
const MAX_GAP: f64 = 100_000.0;

pub fn open(path: &Path, whole: bool) -> Result<Recording> {
    let chosen = Part::open(path)?;
    if !whole {
        return Ok(Recording { parts: vec![chosen], note: None });
    }
    // The files are large, but only their ends are read: all at the same time.
    let open_all = |step: i64| -> Vec<(PathBuf, Result<Part>)> {
        let paths: Vec<_> = (1..).map_while(|n| neighbour(path, n * step).filter(|p| p.is_file())).collect();
        std::thread::scope(|scope| {
            let threads: Vec<_> = paths.iter().map(|p| scope.spawn(|| Part::open(p))).collect();
            let results = threads.into_iter().map(|t| t.join().unwrap_or_else(|_| bail!("it cannot be read")));
            paths.iter().cloned().zip(results).collect()
        })
    };
    let (before, after) = (open_all(-1), open_all(1));
    let mut parts = std::collections::VecDeque::from([chosen]);
    let mut notes = Vec::new();
    for (path, part) in after {
        match part.and_then(|part| parts.back().map_or(Ok(()), |last| follows(last, &part)).map(|()| part)) {
            Ok(part) => parts.push_back(part),
            Err(why) => {
                notes.push(note(&path, &why));
                break;
            }
        }
    }
    for (path, part) in before {
        match part.and_then(|part| parts.front().map_or(Ok(()), |next| follows(&part, next)).map(|()| part)) {
            Ok(part) => parts.push_front(part),
            Err(why) => {
                notes.push(note(&path, &why));
                break;
            }
        }
    }
    Ok(Recording { parts: parts.into(), note: (!notes.is_empty()).then(|| notes.join("\n")) })
}

fn note(path: &Path, why: &anyhow::Error) -> String {
    format!("Without {}: {why:#}", path.file_name().unwrap_or_default().to_string_lossy())
}

/// The path of the file `step` numbers later in the same recording.
fn neighbour(path: &Path, step: i64) -> Option<PathBuf> {
    let stem = path.file_stem()?.to_str()?;
    let (start, number) = stem.rsplit_once('_')?;
    // VID, date, time, lens.
    if !start.starts_with("VID_") || start.split('_').count() != 4 || !number.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let next = number.parse::<i64>().ok()?.checked_add(step).filter(|&n| n >= 0)?;
    let mut name = std::ffi::OsString::from(format!("{start}_{next:0width$}.", width = number.len()));
    name.push(path.extension()?);
    Some(path.with_file_name(name))
}

impl Part {
    fn open(path: &Path) -> Result<Part> {
        let probe = probe(path)?;
        if probe.video_streams < 2 {
            // Older cameras write one file for each lens.
            bail!("the file has only one lens stream. Recordings with one file for each lens are not supported");
        }
        if probe.width != probe.height {
            bail!("lens streams of {} x {} (Bullet Time) are not supported", probe.width, probe.height);
        }
        let mut reader = BufReader::new(File::open(path)?);
        let trailer = read_trailer(&mut reader).context("cannot read the camera data at the end of the file")?;
        let imu = match read_imu(&mut reader, &trailer) {
            Err(insta360_stitch::Error::Unsupported(_)) => Imu::default(),
            imu => imu.context("cannot read the motion sensor data")?,
        };
        Ok(Part { path: path.to_path_buf(), probe, trailer, imu })
    }
}

/// The exposures of the frames of a file. The camera also writes some before and after them.
fn exposures<'a>(table: Option<&'a Vec<Exposure>>, part: &Part) -> Option<&'a [Exposure]> {
    let (table, first) = (table?, part.trailer.first_frame_us?);
    let at = table.partition_point(|e| e.timestamp_us < first - 1000.0);
    table.get(at..at + part.probe.frames).filter(|t| t.first().is_some_and(|e| e.timestamp_us <= first + 1000.0))
}

/// Fails with the reason if `next` does not continue `part` without a gap.
fn follows(part: &Part, next: &Part) -> Result<()> {
    let (a, b) = (&part.probe, &next.probe);
    if (a.width, a.height, &a.rate, a.video_streams, &a.audio_codec, a.full_range)
        != (b.width, b.height, &b.rate, b.video_streams, &b.audio_codec, b.full_range)
    {
        bail!("it has a different video format");
    }
    let (a, b) = (&part.trailer, &next.trailer);
    if (a.offset, a.offset_v6, a.window_crop, a.acc_range, a.gyro_range)
        != (b.offset, b.offset_v6, b.window_crop, b.acc_range, b.gyro_range)
        || a.offset_state != b.offset_state
        || part.imu.gyro_bias_removed != next.imu.gyro_bias_removed
    {
        bail!("it has a different calibration");
    }
    let (Some(a), Some(b)) = (exposures(a.exposures.as_ref(), part), exposures(b.exposures.as_ref(), next)) else {
        bail!("the camera did not write the times of its frames");
    };
    gap(a, b)
}

fn gap(a: &[Exposure], b: &[Exposure]) -> Result<()> {
    let (Some(end), Some(start)) = (a.last(), b.first()) else { bail!("it has no frames") };
    let gap = start.timestamp_us - end.timestamp_us;
    if !(0.0..=MAX_GAP).contains(&gap) || gap == 0.0 {
        bail!("it does not continue the recording ({:.1} s between them)", gap / 1e6);
    }
    Ok(())
}

/// The data of the whole recording, as if the camera had made one file.
pub fn join(parts: Vec<Part>) -> Result<(Probe, Trailer, Imu)> {
    if parts.len() > 1 {
        let table = |get: fn(&Trailer) -> Option<&Vec<Exposure>>| -> Option<Vec<Exposure>> {
            let tables = parts.iter().map(|p| exposures(get(&p.trailer), p)).collect::<Option<Vec<_>>>()?;
            Some(tables.concat())
        };
        let (lens0, lens1) = (table(|t| t.exposures.as_ref()), table(|t| t.exposures_lens1.as_ref()));
        let mut parts = parts.into_iter();
        let Part { mut probe, mut trailer, mut imu, .. } = parts.next().context("a recording has a file")?;
        (trailer.exposures, trailer.exposures_lens1) = (lens0, lens1);
        for part in parts {
            probe.frames += part.probe.frames;
            append(&mut imu, &part.imu);
        }
        return Ok((probe, trailer, imu));
    }
    let part = parts.into_iter().next().context("a recording has a file")?;
    Ok((part.probe, part.trailer, part.imu))
}

/// The motion data of a file starts some seconds before its first frame: these samples are also in the file before.
fn append(imu: &mut Imu, next: &Imu) {
    let last = imu.ts.last().copied().unwrap_or(f64::MIN);
    let new = next.ts.partition_point(|&t| t <= last);
    imu.ts.extend_from_slice(&next.ts[new..]);
    imu.raw.extend_from_slice(&next.raw[new * 6..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_next_file_has_the_next_number() {
        let at = |name: &str, step| neighbour(&Path::new("/a").join(name), step);
        let name = "VID_20260101_120000_00_099.insv";
        assert_eq!(at(name, 1), Some("/a/VID_20260101_120000_00_100.insv".into()));
        assert_eq!(at(name, -98), Some("/a/VID_20260101_120000_00_001.insv".into()));
        assert_eq!(at(name, -100), None);
        for other in ["clip_1.insv", "VID_20260101_120000_00_x.insv", "VID_20260101_1.insv", "VID.insv"] {
            assert_eq!(at(other, 1), None, "{other}");
        }
    }

    #[test]
    fn only_a_file_without_a_gap_continues() {
        let table = |first: f64| -> Vec<Exposure> {
            (0..3).map(|i| Exposure { timestamp_us: first + i as f64 * 33_366.0, duration_s: 0.01 }).collect()
        };
        assert!(gap(&table(0.0), &table(3.0 * 33_366.0)).is_ok());
        assert!(gap(&table(0.0), &table(5e6)).is_err());
        assert!(gap(&table(5e6), &table(0.0)).is_err());
    }

    #[test]
    fn the_same_motion_samples_come_once() {
        let imu = |times: &[f64]| Imu {
            ts: times.to_vec(),
            raw: times.iter().flat_map(|&t| [t as u16; 6]).collect(),
            gyro_bias_removed: true,
        };
        let mut all = imu(&[1.0, 2.0, 3.0]);
        append(&mut all, &imu(&[2.0, 3.0, 4.0, 5.0]));
        assert_eq!(all.ts, [1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(all.raw, imu(&all.ts).raw);
    }
}
