//! This module reads the trailer that Insta360 adds to the end of .insp (JPEG) and .insv (MP4) files.
//!
//! The trailer is a sequence of records. Each record has its data first, then a `[u16 id][u32 length]` header.
//! The reader starts at the 78-byte tail at the end of the file and moves back one record at a time.
//! The tail contains the total length of the trailer (`u32` at offset 38) and a 32-byte magic value (at offset 46).
//! In a video file, a directory record (id 0) replaces this sequence.
//! Each directory entry is `[u16 id][u32 size][u32 offset]`.
//!
//! The reader reads only the data that it needs: the headers, the metadata, the exposure table of a video and the
//! IMU samples until a time limit.
//! It reads the preview and the full IMU stream only if you ask for them.
//! It does not read the full trailer, because the trailer becomes larger when the video becomes longer.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};

use crate::error::{unsupported, Error, Result};
use crate::math::Vec3;
use crate::metadata::{HdrMode, HdrProcessType, MctfProcessType, OffsetState, SubMediaType};
use crate::orientation::StillBias;

/// The number of bytes at the end of each Insta360 file that give the position of the trailer.
pub const TAIL_LENGTH: usize = 78;
const MAGIC: &[u8; 32] = b"8db42d694ccc418790edff439fe026bf";

const RECORD_DIRECTORY: u16 = 0x0;
const RECORD_EXTRA_METADATA: u16 = 0x101;
const RECORD_PREVIEW: u16 = 0x200;
const RECORD_IMU: u16 = 0x300;
const RECORD_EXPOSURE_LENS1: u16 = 0xc00;
const RECORD_EXPOSURE: u16 = 0x400;
const RECORD_FRAME_TIMES: u16 = 0x600;
const RECORD_ATTITUDE: u16 = 0x1800;
/// The flicker flags of the camera (Insta360 `EXTRA_TYPE_AEFLICKER`).
const RECORD_FLICKER: u16 = 0x1d00;
/// The GPS fixes of the camera: entries of [`GPS_ENTRY_BYTES`].
const RECORD_GPS: u16 = 0x700;
/// One GPS entry: `[u64 time, s][u16 ms][u8 'A' valid / 'V' void][f64 latitude][u8 'N'/'S'][f64 longitude]
/// [u8 'E'/'W'][f64 speed][f64 heading][f64 altitude, m]`.
const GPS_ENTRY_BYTES: u64 = 53;
/// One hour at 10 entries each second is 1.9 MB.
const MAX_GPS_BYTES: u64 = 16 << 20;
/// One exposure entry: `[u64 exposure start, us on the IMU clock][f64 exposure duration, s]`.
const EXPOSURE_BYTES: u64 = 16;
/// The exposure table of one hour at 120 fps has 432 000 entries (6.9 MB).
const MAX_EXPOSURE_BYTES: u64 = 16 << 20;
/// The longest exposure (s) that is real: the X5 gives 0.213 s at most (timelapse). A huge value made the frame time
/// infinite.
const MAX_EXPOSURE_S: f64 = 3600.0;
const MAX_FRAME_TIMES_BYTES: u64 = 16 << 20;
/// An entry of record 0x1d00: the time (`u64`, µs on the IMU clock) and a flag (`u8`, 1 = flicker).
const FLICKER_ENTRY_BYTES: u64 = 9;
/// The camera writes an entry approximately each 0.2 s. 4 MiB is more than 25 hours.
const MAX_FLICKER_BYTES: u64 = 4 << 20;
/// Insta360 Studio starts a flicker span this time before the first flagged entry (ms). It agrees with the spans in
/// the Studio export log to 0.1 ms (one clip, see issue #74).
const FLICKER_LEAD_MS: f64 = 5000.0;
const MAX_ATTITUDE_BYTES: u64 = 64 << 20;
/// `read_imu` averages the IMU samples down to this rate. The gyroscope changes slowly compared with it.
const IMU_FULL_MAX_RATE_HZ: f64 = 250.0;
const IMU_SAMPLE_BYTES: usize = 20;
const PREVIEW_HEADER_BYTES: u64 = 40;
/// The reader decodes IMU samples until this time after the first frame (µs).
/// The 0.02 Hz low-pass filter gives no weight to later samples.
/// The IMU stream has approximately 1000 samples per second for the full length of a video.
const IMU_WINDOW_US: f64 = 120e6;
const IMU_READ_CHUNK: usize = 4096;
/// Real trailers have fewer than 20 records. A crafted file must not make the reader walk millions of them.
const MAX_RECORDS: usize = 256;
/// Real metadata records have some kB. The reader refuses larger records instead of a large allocation.
const MAX_METADATA_BYTES: u64 = 1 << 20;
const MAX_DIRECTORY_BYTES: u64 = 64 << 10;
/// The first frame comes less than 1 s after the IMU start (0.93 s at most in 81 files). A later value is not real.
/// We did not check a recording with pre-record (field 120): if it has a longer delay, increase this limit.
/// The reader limits it, thus it does not decode the full IMU stream of a long video.
const MAX_FIRST_FRAME_DELAY_US: f64 = 60e6;
/// The most samples of the IMU window: the delay and the window at 2 kHz (two times the 1 kHz of the X5), 360,000
/// samples. A file whose times do not increase stops here and does not fill the memory with the full IMU record.
const MAX_IMU_WINDOW_SAMPLES: usize =
    ((MAX_FIRST_FRAME_DELAY_US + IMU_WINDOW_US) / 1e6) as usize * 2000;
/// The largest side of the preview. The X5 previews are 2560 pixels wide or less.
const MAX_PREVIEW_SIDE: u32 = 8192;

/// The raw data from the motion sensor.
/// Each sample has a time (µs) and 6 raw `u16` values: accelerometer x, y, z, then gyroscope x, y, z.
/// The value 32768 is zero.
#[derive(Debug, Clone, Default)]
pub struct Imu {
    pub ts: Vec<f64>,
    pub raw: Vec<u16>,
    /// `true` if the gyroscope values have no still bias (see [`read_imu`]). Else the levelling removes it.
    pub gyro_bias_removed: bool,
}

impl Imu {
    pub fn len(&self) -> usize {
        self.ts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ts.is_empty()
    }
}

/// One video frame in the exposure table of the camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Exposure {
    /// The end of the exposure on the IMU clock (µs).
    pub timestamp_us: f64,
    /// The exposure time (s).
    pub duration_s: f64,
}

/// A small equirectangular image that the camera stitched. The format is NV12 (BT.601, limited range).
#[derive(Debug, Clone)]
pub struct Preview {
    pub width: u32,
    pub height: u32,
    pub nv12: Vec<u8>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PreviewLocation {
    pub width: u32,
    pub height: u32,
    pub offset: u64,
}

/// The data in a trailer that the stitcher needs.
#[derive(Debug, Clone)]
pub struct Trailer {
    /// The calibration: count, two sets of [radius cx cy rx ry rz], calibration width, calibration height, lens word.
    pub offset: [f64; 16],
    /// The v6 calibration (ExtraMetadata field 111 `offset_v6`), if the file has one. Insta360 uses it before the
    /// older calibrations. For each lens: xi fx fy cx cy rx ry rz tx ty tz d0..d12 width height lens-type.
    pub offset_v6: Option<[[f64; V6_LENS_VALUES]; 2]>,
    /// The part of the calibration frame that the image shows (ExtraMetadata field 27 `window_crop_info`):
    /// source width and height, image width and height, x and y offset. A video shows 5312 of 5376 pixels.
    pub window_crop: Option<[f64; 6]>,
    /// The lens guard or accessory (ExtraMetadata field 68).
    pub offset_state: OffsetState,
    /// The recording mode (ExtraMetadata field 26, first value), if the file has one.
    pub sub_media_type: Option<SubMediaType>,
    /// The ISO that the user set by hand (ExtraMetadata field 109, value 3). `None` if the exposure was automatic: the
    /// camera then writes 0 and does not give the ISO of the frames.
    pub iso: Option<u32>,
    /// The HDR mode of the recording (ExtraMetadata field 97).
    pub hdr_mode: Option<HdrMode>,
    /// Where the HDR merge of the recording is made (ExtraMetadata field 74).
    pub hdr_process_type: Option<HdrProcessType>,
    /// The temporal filter of the camera (ExtraMetadata field 149). See [`Trailer::studio_denoises`].
    pub mctf_process_type: Option<MctfProcessType>,
    /// The time on the camera clock when the camera made the file, as `YYYYMMDDhhmmss` digits.
    pub local_time: Option<String>,
    /// The time when the camera exposed the first frame, on the IMU clock (µs).
    pub first_frame_us: Option<f64>,
    /// The full-scale range of the accelerometer (g).
    pub acc_range: f64,
    /// The full-scale range of the gyroscope (degrees per second).
    pub gyro_range: f64,
    pub imu: Option<Imu>,
    /// The exposure table of a video (lens 0), one entry for each recorded frame. The camera records some frames
    /// before and after the frames of the MP4 file, thus the table can be longer than the video.
    pub exposures: Option<Vec<Exposure>>,
    /// The exposure table of lens 1 (record 0xc00, `EXPOTIME_VIN1`), if the file has one.
    pub exposures_lens1: Option<Vec<Exposure>>,
    /// The capture time (µs, IMU clock) of each frame of a TimeShift or timelapse recording (record 0x600), one entry
    /// for each frame of the MP4 file. The camera captures such frames up to seconds apart, thus the frame rate does
    /// not give their times.
    pub frame_times: Option<Vec<f64>>,
    /// The attitude that the camera calculated (record 0x1800), for a file without an IMU record (a timelapse).
    pub attitude: Option<Vec<Attitude>>,
    /// The valid GPS fixes of the camera (record 0x700), in the order of the file. See [`crate::gps_track`].
    pub gps: Option<Vec<GpsFix>>,
    /// A UTC time (ms) at the start of a video (ExtraMetadata field 36). Insta360 Studio does not put a GPS fix before
    /// this time in the GPX file. A photo does not have it.
    pub gps_start_ms: Option<u64>,
    /// The flicker flags of the camera (record 0x1d00): the time (µs, IMU clock) and the flag of each entry. See
    /// [`Trailer::flicker_spans_ms`].
    pub flicker: Option<Vec<(f64, bool)>>,
    /// The time from the first to the last row of a frame (rolling shutter, ExtraMetadata field 25
    /// `rolling_shutter_time`, ms). 0 if the file does not give it.
    pub rolling_shutter_ms: f64,
    /// The time from an exposure to its IMU samples (ExtraMetadata field 28 `gyro_timestamp`, ms). Insta360 adds
    /// it to the frame times.
    pub gyro_delay_ms: f64,
    /// The time that the camera tells to cut from the start and from the end of a video (ExtraMetadata fields 154
    /// and 155, ms). Insta360 Studio removes these frames by default. 0 if the file does not give it.
    pub trim_ms: [u64; 2],
    pub(crate) preview: Option<PreviewLocation>,
    /// The position and the length of the full IMU record.
    pub(crate) imu_location: Option<(u64, u64)>,
}

/// One sample of the attitude that the camera calculated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Attitude {
    /// The time on the IMU clock (µs).
    pub time_us: f64,
    /// The unit quaternion `w x y z` from the world (z is up) to the camera.
    pub quat: [f64; 4],
}

/// The number of values for one lens in the v6 calibration.
pub const V6_LENS_VALUES: usize = 27;

impl Trailer {
    /// The time spans in which the camera found flicker, in ms from the first frame. Insta360 Studio applies its
    /// anti-flicker filter only to the frames in these spans. A span starts 5 s before the first flagged entry of a
    /// run (not before the first frame) and ends at the first entry without the flag (or at the last entry). Studio
    /// cuts the spans to the exported range. Empty if the file has no flags or no first frame time.
    pub fn flicker_spans_ms(&self) -> Vec<[f64; 2]> {
        let (Some(flicker), Some(first)) = (&self.flicker, self.first_frame_us) else {
            return Vec::new();
        };
        let ms = |us: f64| (us - first) / 1000.0;
        let mut spans = Vec::new();
        let mut start = None;
        for &(time, flag) in flicker {
            match (flag, start) {
                (true, None) => start = Some(time),
                (false, Some(from)) => {
                    // A span that ends before the first frame is not in the video.
                    if ms(time) > 0.0 {
                        spans.push([(ms(from) - FLICKER_LEAD_MS).max(0.0), ms(time)]);
                    }
                    start = None;
                }
                _ => {}
            }
        }
        if let (Some(from), Some(&(last, _))) = (start, flicker.last()) {
            if ms(last) > 0.0 {
                spans.push([(ms(from) - FLICKER_LEAD_MS).max(0.0), ms(last)]);
            }
        }
        spans
    }

    /// Whether the file is a `PUREVIDEO` (night video) recording.
    pub fn is_pure_video(&self) -> bool {
        self.sub_media_type == Some(SubMediaType::VideoPure)
    }

    /// The denoise setting of Insta360 Studio for this video: `lens_size` is the size of a lens stream (the video
    /// width of the file), `fps` its frame rate. See [`crate::DenoiseSettings::studio`].
    pub fn denoise_settings(&self, lens_size: usize, fps: f64) -> crate::DenoiseSettings {
        crate::DenoiseSettings::studio(
            self.sub_media_type,
            2 * lens_size,
            self.hdr_mode == Some(HdrMode::Off),
            fps,
            self.iso,
        )
    }

    /// Whether Insta360 Studio denoises this video when its denoise is on. Studio 6.0.8 does not run its block denoise
    /// when the camera chip filtered the video in time ([`MctfProcessType::Amba`]). Its export logs of 46 clips show
    /// this: it filtered all clips with the types 1 (off) and 4 (`PUREVIDEO`), and no clip with type 2. We have no
    /// clips with the other types.
    pub fn studio_denoises(&self) -> bool {
        self.mctf_process_type != Some(MctfProcessType::Amba)
    }

    /// Whether the file is a Bullet Time recording.
    pub fn is_bullet_time(&self) -> bool {
        self.sub_media_type == Some(SubMediaType::VideoBulletTime)
    }

    /// Whether the file is a TimeShift (hyperlapse) recording.
    pub fn is_time_shift(&self) -> bool {
        self.sub_media_type == Some(SubMediaType::VideoTimeShift)
    }

    /// Gives the rotation angles (rx, ry, rz, degrees) of lens `lens` (0 or 1) in the calibration that Insta360
    /// uses (`RenderModelType::GetOffsetInUsed`): v6 if the file has it, else the first calibration.
    pub fn lens_angles(&self, lens: usize) -> [f64; 3] {
        match &self.offset_v6 {
            Some(v6) => [v6[lens][5], v6[lens][6], v6[lens][7]],
            None => {
                let o = &self.offset[1 + 6 * lens..];
                [o[3], o[4], o[5]]
            }
        }
    }

    /// Gives the width and height of the preview. Gives `None` if the trailer has no preview.
    pub fn preview_size(&self) -> Option<(u32, u32)> {
        self.preview.map(|p| (p.width, p.height))
    }
}

/// Gives the total length of the trailer from the last 78 bytes of a file.
/// This function checks the length before the reader reads that number of bytes.
pub fn trailer_length(tail: &[u8], file_size: u64) -> Result<u64> {
    if tail.len() != TAIL_LENGTH || &tail[46..] != MAGIC {
        return unsupported("no Insta360 trailer");
    }
    let length = u64::from(u32::from_le_bytes(tail[38..42].try_into().unwrap()));
    if length < TAIL_LENGTH as u64 || length > file_size {
        return unsupported("no Insta360 trailer");
    }
    Ok(length)
}

fn read_at<R: Read + Seek>(reader: &mut R, position: u64, length: usize) -> Result<Vec<u8>> {
    reader.seek(SeekFrom::Start(position))?;
    let mut buffer = vec![0; length];
    // A short read is an I/O error, and a retry can work. It does not mean "no records"
    reader.read_exact(&mut buffer).map_err(Error::Io)?;
    Ok(buffer)
}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

/// Reads a trailer from an Insta360 file, or from a different seekable source that contains a trailer.
pub fn read_trailer<R: Read + Seek>(reader: &mut R) -> Result<Trailer> {
    let size = reader.seek(SeekFrom::End(0))?;
    if size < TAIL_LENGTH as u64 {
        return unsupported("no Insta360 trailer");
    }
    let tail = read_at(reader, size - TAIL_LENGTH as u64, TAIL_LENGTH)?;
    let length = trailer_length(&tail, size)?;
    let start = size - length;
    let records = index_records(reader, start, length)?;

    let Some(&(metadata_at, metadata_len)) = records.get(&RECORD_EXTRA_METADATA) else {
        return unsupported("no ExtraMetadata record in trailer");
    };
    if metadata_len > MAX_METADATA_BYTES {
        return unsupported("ExtraMetadata record is too large");
    }
    let metadata = read_at(reader, metadata_at, metadata_len as usize)?;
    let mut trailer = parse_metadata(&metadata)?;

    if let Some(&(imu_at, imu_len)) = records.get(&RECORD_IMU) {
        trailer.imu = read_imu_window(reader, imu_at, imu_len, trailer.first_frame_us)?;
        trailer.imu_location = Some((imu_at, imu_len));
    } else {
        trailer.attitude = read_attitude(reader, records.get(&RECORD_ATTITUDE))?;
    }

    trailer.exposures = read_exposures(reader, records.get(&RECORD_EXPOSURE))?;
    trailer.exposures_lens1 = read_exposures(reader, records.get(&RECORD_EXPOSURE_LENS1))?;
    trailer.frame_times = read_frame_times(reader, records.get(&RECORD_FRAME_TIMES))?;
    trailer.flicker = read_flicker(reader, records.get(&RECORD_FLICKER))?;
    trailer.gps = read_gps(reader, records.get(&RECORD_GPS))?;

    if let Some(&(preview_at, preview_len)) = records.get(&RECORD_PREVIEW) {
        if preview_len >= PREVIEW_HEADER_BYTES {
            // The header is [u32 1][u32 record length][u32 1][u32 0][u32 width][u32 height].
            // Zero bytes fill it to 40 bytes. The NV12 data follows the header.
            let header = read_at(reader, preview_at, PREVIEW_HEADER_BYTES as usize)?;
            let (width, height) = (u32_at(&header, 16), u32_at(&header, 20));
            let pixels = u64::from(width) * u64::from(height);
            // NV12 keeps one chroma pair for each 2x2 block. Thus, the width and the height must be even.
            if u32_at(&header, 0) == 1
                && pixels > 0
                && width.max(height) <= MAX_PREVIEW_SIDE
                && width % 2 == 0
                && height % 2 == 0
                && pixels
                    .checked_mul(3)
                    .map(|bytes| PREVIEW_HEADER_BYTES + bytes / 2)
                    == Some(preview_len)
            {
                trailer.preview = Some(PreviewLocation {
                    width,
                    height,
                    offset: preview_at + PREVIEW_HEADER_BYTES,
                });
            }
        }
    }
    Ok(trailer)
}

/// Reads a trailer that is in memory. The bytes start at the trailer and continue to the end of the file.
pub fn parse_trailer(bytes: &[u8]) -> Result<Trailer> {
    read_trailer(&mut std::io::Cursor::new(bytes))
}

/// Reads the preview from the trailer. Use the same source that you used to read `trailer`.
pub fn read_preview<R: Read + Seek>(reader: &mut R, trailer: &Trailer) -> Result<Preview> {
    let Some(location) = trailer.preview else {
        return unsupported("no preview in trailer");
    };
    let length = (u64::from(location.width) * u64::from(location.height) * 3 / 2) as usize;
    let nv12 = read_at(reader, location.offset, length)?;
    Ok(Preview {
        width: location.width,
        height: location.height,
        nv12,
    })
}

/// Makes a table of record id -> (absolute offset, length). It reads only the headers.
fn index_records<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    length: u64,
) -> Result<HashMap<u16, (u64, u64)>> {
    let mut records = HashMap::new();
    let mut header = length - TAIL_LENGTH as u64;
    let mut walked = 0;
    while header >= 6 {
        walked += 1;
        if walked > MAX_RECORDS {
            return unsupported("too many trailer records");
        }
        let bytes = read_at(reader, start + header, 6)?;
        let (id, record_len) = (u16_at(&bytes, 0), u64::from(u32_at(&bytes, 2)));
        if record_len > header {
            break;
        }
        if id == RECORD_DIRECTORY {
            if record_len > MAX_DIRECTORY_BYTES {
                return unsupported("trailer directory is too large");
            }
            let table = read_at(reader, start + header - record_len, record_len as usize)?;
            for entry in table.as_chunks::<10>().0 {
                let size = u64::from(u32_at(entry, 2));
                let offset = u64::from(u32_at(entry, 6));
                if size > 0 && offset + size + 6 <= length {
                    // The table gives short ids (0x3 for 0x300). The footer of each record gives the full id.
                    let footer = read_at(reader, start + offset + size, 2)?;
                    records.insert(u16_at(&footer, 0), (start + offset, size));
                }
            }
            break;
        }
        records.insert(id, (start + header - record_len, record_len));
        let Some(previous) = header.checked_sub(record_len + 6) else {
            break;
        };
        header = previous;
    }
    Ok(records)
}

/// Reads the full IMU stream of a video, not only the first two minutes that `read_trailer` reads.
/// It averages consecutive samples down to at most 250 Hz. Thus, one hour needs approximately 18 MB.
/// Use the same source that you used to read `trailer`.
/// For a file that has the attitude of the camera and no IMU record (a timelapse), it gives an empty stream.
pub fn read_imu<R: Read + Seek>(reader: &mut R, trailer: &Trailer) -> Result<Imu> {
    let Some((at, len)) = trailer.imu_location else {
        if trailer.attitude.is_some() {
            return Ok(Imu::default());
        }
        return unsupported("no IMU record in trailer");
    };
    let total = (len / IMU_SAMPLE_BYTES as u64) as usize;
    if total == 0 {
        return unsupported("no IMU record in trailer");
    }
    let mut imu = Imu {
        gyro_bias_removed: true,
        ..Imu::default()
    };
    // As Insta360, the still bias comes from the samples at the sensor rate, before the averages.
    let mut still = StillBias::new();
    let (mut warm_up, mut index, mut last_ts) = (0, 0, -1.0f64);
    while index < total && warm_up < StillBias::WARM_UP {
        let count = IMU_READ_CHUNK.min(total - index);
        let chunk = read_at(
            reader,
            at + (index * IMU_SAMPLE_BYTES) as u64,
            count * IMU_SAMPLE_BYTES,
        )?;
        for sample in chunk.as_chunks::<IMU_SAMPLE_BYTES>().0 {
            if warm_up < StillBias::WARM_UP && usable_sample(sample, &mut last_ts) {
                still.process(&gyro_rate(sample, trailer.gyro_range));
                warm_up += 1;
            }
        }
        index += count;
    }
    let raw_per_rad = 32768.0 / trailer.gyro_range.to_radians();
    let (mut first, mut last_ts) = (true, -1.0f64);
    let mut group: usize = 0; // samples in each average, from the sample rate of the first chunk
    let (mut ts_sum, mut raw_sum, mut in_group) = (0f64, [0f64; 6], 0usize);
    let mut remainder = [0f64; 6];
    let mut index = 0;
    while index < total {
        let count = IMU_READ_CHUNK.min(total - index);
        let chunk = read_at(
            reader,
            at + (index * IMU_SAMPLE_BYTES) as u64,
            count * IMU_SAMPLE_BYTES,
        )?;
        let samples = chunk.as_chunks::<IMU_SAMPLE_BYTES>().0;
        if group == 0 {
            let first = u64::from_le_bytes(samples[0][..8].try_into().unwrap()) as f64;
            let last =
                u64::from_le_bytes(samples[samples.len() - 1][..8].try_into().unwrap()) as f64;
            let rate = (samples.len() - 1) as f64 / ((last - first) / 1e6);
            group = if rate.is_finite() && rate > IMU_FULL_MAX_RATE_HZ {
                // The tolerance keeps exactly 1000 Hz at groups of 4, not 5.
                (rate / IMU_FULL_MAX_RATE_HZ - 1e-3).ceil() as usize
            } else {
                1
            };
        }
        for sample in samples {
            // As Insta360 (`PrecomputeStabilization::ConverToInsGyroData`), the stream does not get a sample at
            // the end of a range or with an earlier time.
            if !usable_sample(sample, &mut last_ts) {
                continue;
            }
            ts_sum += u64::from_le_bytes(sample[..8].try_into().unwrap()) as f64;
            // Each sample after the first loses the bias of the statistic after that sample.
            let mut bias = [0.0; 3];
            if !first {
                still.process(&gyro_rate(sample, trailer.gyro_range));
                bias = still.bias();
            }
            first = false;
            for (k, sum) in raw_sum.iter_mut().enumerate() {
                let correction = if k < 3 {
                    0.0
                } else {
                    bias[k - 3] * raw_per_rad
                };
                *sum += f64::from(u16_at(sample, 8 + k * 2)) - correction;
            }
            in_group += 1;
            if in_group == group {
                push_average(&mut imu, ts_sum, &raw_sum, in_group, &mut remainder);
                (ts_sum, raw_sum, in_group) = (0.0, [0.0; 6], 0);
            }
        }
        index += count;
    }
    if in_group > 0 {
        push_average(&mut imu, ts_sum, &raw_sum, in_group, &mut remainder);
    }
    Ok(imu)
}

/// Gives `true` for a sample that the levelling uses: no channel at the end of its range (raw 0), and a time
/// after the times of all earlier samples. `last_ts` is the latest time so far.
fn usable_sample(sample: &[u8; IMU_SAMPLE_BYTES], last_ts: &mut f64) -> bool {
    let ts = u64::from_le_bytes(sample[..8].try_into().unwrap()) as f64;
    let usable = (0..6).all(|k| u16_at(sample, 8 + k * 2) != 0) && ts > *last_ts;
    *last_ts = last_ts.max(ts);
    usable
}

/// The gyroscope rate of a sample (rad/s, sensor axes).
fn gyro_rate(sample: &[u8; IMU_SAMPLE_BYTES], gyro_range: f64) -> Vec3 {
    std::array::from_fn(|k| {
        (gyro_range * (f64::from(u16_at(sample, 14 + k * 2)) - 32768.0) / 32768.0).to_radians()
    })
}

/// Adds the mean of a group. The rounding remainder of each channel goes into the next mean.
/// Thus, the rounding adds no bias, and the integrated gyroscope does not drift because of it.
fn push_average(
    imu: &mut Imu,
    ts_sum: f64,
    raw_sum: &[f64; 6],
    n: usize,
    remainder: &mut [f64; 6],
) {
    imu.ts.push(ts_sum / n as f64);
    for (&sum, rest) in raw_sum.iter().zip(remainder.iter_mut()) {
        let mean = sum / n as f64 + *rest;
        let value = mean.round().clamp(0.0, u16::MAX as f64);
        *rest = mean - value;
        imu.raw.push(value as u16);
    }
}

/// The index of the exposure of the first video frame in `table`: the entry at the first-frame time of the
/// metadata (the end of its exposure). Without a first-frame time, the last `frame_count` entries.
fn first_exposure(
    table: &[Exposure],
    first_frame_us: Option<f64>,
    frame_count: usize,
) -> Option<usize> {
    let first = match first_frame_us {
        Some(first) => table
            .iter()
            .enumerate()
            .min_by(|a, b| {
                (a.1.timestamp_us - first)
                    .abs()
                    .total_cmp(&(b.1.timestamp_us - first).abs())
            })
            // The entry is at the first-frame time (0 µs in all sample files, about 11 µs for the second lens). A
            // table that does not have that time is not used: the frame rate then gives the times.
            .filter(|(_, e)| (e.timestamp_us - first).abs() <= 1000.0)
            .map(|(i, _)| i)?,
        None => table.len().checked_sub(frame_count)?,
    };
    (frame_count > 0 && first + frame_count <= table.len()).then_some(first)
}

/// Tells if [`frame_times_us`] gets the frame times from the exposure table, not from the frame rate.
pub fn uses_exposure_table(trailer: &Trailer, frame_count: usize) -> bool {
    trailer
        .exposures
        .as_ref()
        .and_then(|t| first_exposure(t, trailer.first_frame_us, frame_count))
        .is_some()
}

/// Tells if [`frame_times_us`] gets the frame times from a recorded table (the exposure table, or the capture times of
/// a TimeShift or timelapse), and not from the frame rate.
pub fn uses_recorded_frame_times(trailer: &Trailer, frame_count: usize) -> bool {
    uses_exposure_table(trailer, frame_count) || frame_times_of(trailer, frame_count).is_some()
}

/// The capture times of the first `frame_count` frames of a TimeShift or timelapse, if the file has enough of them.
fn frame_times_of(trailer: &Trailer, frame_count: usize) -> Option<&[f64]> {
    trailer
        .frame_times
        .as_deref()
        .filter(|times| frame_count > 0 && times.len() >= frame_count)
        .map(|times| &times[..frame_count])
}

/// Gives the time (µs, IMU clock) of each frame of lens 0 of a video with `frame_count` frames at `fps`.
/// As Insta360 (`GyroTimeConverter::ConvertToGyroTimeMs`): the middle of the exposure, `end - duration / 2`,
/// plus the gyro delay of the metadata. Frame 0 is the exposure that ends at the first-frame time. Without a long
/// enough exposure table, the first-frame time and the frame rate give the times.
pub fn frame_times_us(trailer: &Trailer, frame_count: usize, fps: f64) -> Vec<f64> {
    lens_frame_times(trailer, trailer.exposures.as_deref(), frame_count, fps)
}

/// Gives the frame times of each lens, see [`frame_times_us`]. Lens 1 uses its own exposure table
/// (`EXPOTIME_VIN1`) if the file has one, else the times of lens 0.
pub fn lens_frame_times_us(trailer: &Trailer, frame_count: usize, fps: f64) -> [Vec<f64>; 2] {
    let lens0 = frame_times_us(trailer, frame_count, fps);
    let lens1 = match trailer.exposures_lens1.as_deref() {
        Some(table) if first_exposure(table, trailer.first_frame_us, frame_count).is_some() => {
            lens_frame_times(trailer, Some(table), frame_count, fps)
        }
        _ => lens0.clone(),
    };
    [lens0, lens1]
}

fn lens_frame_times(
    trailer: &Trailer,
    table: Option<&[Exposure]>,
    frame_count: usize,
    fps: f64,
) -> Vec<f64> {
    let delay = trailer.gyro_delay_ms * 1e3;
    // A TimeShift or timelapse keeps only some of the captured frames. The exposure table has all the captured frames,
    // thus each recorded time picks its own exposure.
    if let Some(times) = frame_times_of(trailer, frame_count) {
        return times
            .iter()
            .map(
                |&time| match table.and_then(|table| exposure_at(table, time)) {
                    Some(e) => e.timestamp_us - e.duration_s * 0.5e6 + delay,
                    None => time + delay,
                },
            )
            .collect();
    }
    if let Some(table) = table {
        if let Some(first) = first_exposure(table, trailer.first_frame_us, frame_count) {
            return table[first..first + frame_count]
                .iter()
                .map(|e| e.timestamp_us - e.duration_s * 0.5e6 + delay)
                .collect();
        }
    }
    let start = trailer
        .first_frame_us
        .or_else(|| trailer.imu.as_ref().and_then(|imu| imu.ts.first().copied()))
        .unwrap_or(0.0);
    let step = if fps.is_finite() && fps > 0.0 {
        1e6 / fps
    } else {
        0.0
    };
    (0..frame_count)
        .map(|i| start + i as f64 * step + delay)
        .collect()
}

/// The exposure of `table` that ends at `time_us` (within 0.5 ms), if there is one. The table times increase.
fn exposure_at(table: &[Exposure], time_us: f64) -> Option<&Exposure> {
    let at = table.partition_point(|e| e.timestamp_us < time_us - 500.0);
    table
        .get(at)
        .filter(|e| (e.timestamp_us - time_us).abs() <= 500.0)
}

/// Reads an exposure table. A table with times that do not increase, or with a duration that is not valid, is
/// not used: then the frame times come from the frame rate.
fn read_exposures<R: Read + Seek>(
    reader: &mut R,
    location: Option<&(u64, u64)>,
) -> Result<Option<Vec<Exposure>>> {
    let Some(&(at, len)) = location else {
        return Ok(None);
    };
    if len == 0 || !len.is_multiple_of(EXPOSURE_BYTES) || len > MAX_EXPOSURE_BYTES {
        return Ok(None);
    }
    let bytes = read_at(reader, at, len as usize)?;
    let exposures: Vec<Exposure> = bytes
        .as_chunks::<16>()
        .0
        .iter()
        .map(|e| Exposure {
            timestamp_us: u64::from_le_bytes(e[..8].try_into().unwrap()) as f64,
            duration_s: f64::from_le_bytes(e[8..].try_into().unwrap()),
        })
        .collect();
    // The frame time is the middle of the exposure, thus the durations must be valid too.
    let valid = exposures
        .iter()
        .all(|e| (0.0..=MAX_EXPOSURE_S).contains(&e.duration_s))
        && exposures
            .windows(2)
            .all(|w| w[1].timestamp_us > w[0].timestamp_us);
    Ok(valid.then_some(exposures))
}

/// Reads the capture times of a TimeShift or timelapse (u64 µs for each frame). Times that do not increase are not used:
/// then the frame times come from the frame rate.
fn read_frame_times<R: Read + Seek>(
    reader: &mut R,
    location: Option<&(u64, u64)>,
) -> Result<Option<Vec<f64>>> {
    let Some(&(at, len)) = location else {
        return Ok(None);
    };
    if len == 0 || !len.is_multiple_of(8) || len > MAX_FRAME_TIMES_BYTES {
        return Ok(None);
    }
    let bytes = read_at(reader, at, len as usize)?;
    let times: Vec<f64> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|t| u64::from_le_bytes(*t) as f64)
        .collect();
    Ok(times.windows(2).all(|w| w[1] > w[0]).then_some(times))
}

/// Reads the flicker flags (record 0x1d00). A record that is not whole entries, or with times that do not increase,
/// is not used.
fn read_flicker<R: Read + Seek>(
    reader: &mut R,
    location: Option<&(u64, u64)>,
) -> Result<Option<Vec<(f64, bool)>>> {
    let Some(&(at, len)) = location else {
        return Ok(None);
    };
    if len == 0 || !len.is_multiple_of(FLICKER_ENTRY_BYTES) || len > MAX_FLICKER_BYTES {
        return Ok(None);
    }
    let bytes = read_at(reader, at, len as usize)?;
    let entries: Vec<(f64, bool)> = bytes
        .as_chunks::<{ FLICKER_ENTRY_BYTES as usize }>()
        .0
        .iter()
        .map(|e| {
            (
                u64::from_le_bytes(e[..8].try_into().unwrap()) as f64,
                e[8] != 0,
            )
        })
        .collect();
    Ok(entries
        .windows(2)
        .all(|w| w[1].0 > w[0].0)
        .then_some(entries))
}

/// One GPS fix of the camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpsFix {
    /// The UTC time (s from 1970-01-01).
    pub time_s: u64,
    /// The milliseconds of the time. The camera writes 999 or 0 for most entries.
    pub ms: u16,
    /// Degrees, + north.
    pub latitude: f64,
    /// Degrees, + east.
    pub longitude: f64,
    /// Metres.
    pub altitude_m: f64,
}

/// Reads the GPS fixes of the camera. Only valid ('A') entries with a time are used: the record ends with an entry
/// of time 0. Gives `None` for a record that is not whole entries or has no valid fix.
fn read_gps<R: Read + Seek>(
    reader: &mut R,
    location: Option<&(u64, u64)>,
) -> Result<Option<Vec<GpsFix>>> {
    let Some(&(at, len)) = location else {
        return Ok(None);
    };
    if !len.is_multiple_of(GPS_ENTRY_BYTES) || len > MAX_GPS_BYTES {
        return Ok(None);
    }
    let bytes = read_at(reader, at, len as usize)?;
    let f64_at = |e: &[u8], i: usize| f64::from_le_bytes(e[i..i + 8].try_into().unwrap());
    let fixes: Vec<GpsFix> = bytes
        .as_chunks::<{ GPS_ENTRY_BYTES as usize }>()
        .0
        .iter()
        .filter_map(|e| {
            let time_s = u64::from_le_bytes(e[..8].try_into().unwrap());
            let fix = GpsFix {
                time_s,
                ms: u16::from_le_bytes([e[8], e[9]]),
                latitude: if e[19] == b'S' { -1.0 } else { 1.0 } * f64_at(e, 11),
                longitude: if e[28] == b'W' { -1.0 } else { 1.0 } * f64_at(e, 20),
                altitude_m: f64_at(e, 45),
            };
            // A damaged entry (not a position, a time after 2106, or more than 999 ms) is not used.
            let valid = fix.latitude.abs() <= 90.0
                && fix.longitude.abs() <= 180.0
                && fix.altitude_m.is_finite()
                && time_s <= u64::from(u32::MAX)
                && fix.ms <= 999;
            (time_s != 0 && e[10] == b'A' && valid).then_some(fix)
        })
        .collect();
    Ok((!fixes.is_empty()).then_some(fixes))
}

/// Reads the attitude of the camera: time (f64 s) and quaternion (4 f64) for each sample. A sample that is not a unit
/// quaternion, or with a time that does not increase, is not used. Gives `None` with fewer than 2 samples.
fn read_attitude<R: Read + Seek>(
    reader: &mut R,
    location: Option<&(u64, u64)>,
) -> Result<Option<Vec<Attitude>>> {
    let Some(&(at, len)) = location else {
        return Ok(None);
    };
    if !len.is_multiple_of(40) || len > MAX_ATTITUDE_BYTES {
        return Ok(None);
    }
    let bytes = read_at(reader, at, len as usize)?;
    let mut samples: Vec<Attitude> = Vec::new();
    for sample in bytes.as_chunks::<40>().0 {
        let value = |i: usize| f64::from_le_bytes(sample[i * 8..i * 8 + 8].try_into().unwrap());
        let quat = [value(1), value(2), value(3), value(4)];
        let time_us = value(0) * 1e6;
        let norm = quat.iter().map(|v| v * v).sum::<f64>().sqrt();
        let later = samples.last().is_none_or(|last| time_us > last.time_us);
        // A NaN fails these comparisons.
        if (norm - 1.0).abs() < 1e-3 && time_us.is_finite() && later {
            samples.push(Attitude { time_us, quat });
        }
    }
    Ok((samples.len() >= 2).then_some(samples))
}

fn read_imu_window<R: Read + Seek>(
    reader: &mut R,
    at: u64,
    len: u64,
    first_frame_us: Option<f64>,
) -> Result<Option<Imu>> {
    let total = (len / IMU_SAMPLE_BYTES as u64) as usize;
    if total == 0 {
        return Ok(None);
    }
    let mut imu = Imu::default();
    let mut limit = f64::INFINITY;
    let mut index = 0;
    'chunks: while index < total {
        let count = IMU_READ_CHUNK.min(total - index);
        let chunk = read_at(
            reader,
            at + (index * IMU_SAMPLE_BYTES) as u64,
            count * IMU_SAMPLE_BYTES,
        )?;
        for sample in chunk.as_chunks::<IMU_SAMPLE_BYTES>().0 {
            let ts = u64::from_le_bytes(sample[..8].try_into().unwrap()) as f64;
            if imu.ts.is_empty() {
                let first_frame = first_frame_us.unwrap_or(ts);
                limit = first_frame.clamp(ts, ts + MAX_FIRST_FRAME_DELAY_US) + IMU_WINDOW_US;
            }
            if ts > limit || imu.ts.len() >= MAX_IMU_WINDOW_SAMPLES {
                break 'chunks;
            }
            imu.ts.push(ts);
            imu.raw.extend((0..6).map(|k| u16_at(sample, 8 + k * 2)));
        }
        index += count;
    }
    Ok((!imu.is_empty()).then_some(imu))
}

fn parse_metadata(metadata: &[u8]) -> Result<Trailer> {
    let mut trailer = Trailer {
        offset: [0.0; 16],
        offset_v6: None,
        window_crop: None,
        offset_state: OffsetState::Common,
        sub_media_type: None,
        iso: None,
        hdr_mode: None,
        hdr_process_type: None,
        mctf_process_type: None,
        local_time: None,
        first_frame_us: None,
        acc_range: 8.0,
        gyro_range: 2000.0,
        imu: None,
        exposures: None,
        exposures_lens1: None,
        frame_times: None,
        attitude: None,
        flicker: None,
        gps: None,
        gps_start_ms: None,
        rolling_shutter_ms: 0.0,
        gyro_delay_ms: 0.0,
        trim_ms: [0, 0],
        preview: None,
        imu_location: None,
    };
    let mut offset: Option<Vec<f64>> = None;
    for field in ProtobufFields::new(metadata) {
        match field? {
            (5, Value::Bytes(bytes)) if offset.is_none() => {
                offset = Some(
                    String::from_utf8_lossy(bytes)
                        .split('_')
                        .map(|v| v.parse().unwrap_or(f64::NAN))
                        .collect(),
                );
            }
            (7, Value::Varint(value)) => trailer.local_time = Some(value.to_string()),
            (24, Value::Varint(value)) => trailer.first_frame_us = Some(value as f64),
            (36, Value::Varint(value)) => trailer.gps_start_ms = Some(value),
            (25, Value::Fixed64(value)) if value.is_finite() && value >= 0.0 => {
                trailer.rolling_shutter_ms = value
            }
            (28, Value::Fixed64(value)) if value.is_finite() => trailer.gyro_delay_ms = value,
            (68, Value::Varint(value)) => trailer.offset_state = value.into(),
            (74, Value::Varint(value)) => trailer.hdr_process_type = Some(value.into()),
            (97, Value::Varint(value)) => trailer.hdr_mode = Some(value.into()),
            (149, Value::Varint(value)) => trailer.mctf_process_type = Some(value.into()),
            (154, Value::Varint(value)) => trailer.trim_ms[0] = value,
            (155, Value::Varint(value)) => trailer.trim_ms[1] = value,
            (26, Value::Bytes(bytes)) => {
                for field in ProtobufFields::new(bytes) {
                    if let (1, Value::Varint(value)) = field? {
                        trailer.sub_media_type = Some(value.into());
                    }
                }
            }
            (109, Value::Bytes(bytes)) => {
                for field in ProtobufFields::new(bytes) {
                    if let (3, Value::Varint(value)) = field? {
                        trailer.iso = u32::try_from(value).ok().filter(|&iso| iso > 0);
                    }
                }
            }
            (111, Value::Bytes(bytes)) => trailer.offset_v6 = parse_offset_v6(bytes),
            (27, Value::Bytes(bytes)) => {
                // As Insta360: a missing size is 1 and a missing offset is 0. Without a source width, no crop.
                let mut crop = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0];
                let mut source = false;
                for field in ProtobufFields::new(bytes) {
                    if let (k @ 1..=6, Value::Varint(value)) = field? {
                        crop[k as usize - 1] = value as i64 as f64;
                        source |= k == 1;
                    }
                }
                // A size of 1 or less divides by zero in the lens model (NaN lens positions, a flat panorama).
                trailer.window_crop = source
                    .then_some(crop)
                    .filter(|c| c[..4].iter().all(|&size| size > 1.0));
            }
            (65, Value::Bytes(ranges)) => {
                for range in ProtobufFields::new(ranges) {
                    match range? {
                        (1, Value::Varint(value)) => trailer.acc_range = value as f64,
                        (2, Value::Varint(value)) => trailer.gyro_range = value as f64,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    match offset {
        Some(values) if values.len() == 16 && values.iter().all(|v| v.is_finite()) => {
            trailer.offset.copy_from_slice(&values);
            Ok(trailer)
        }
        _ => unsupported("no ExtraMetadata calibration offset"),
    }
}

/// Reads the v6 calibration: `2`, the values of the two lenses, and a version word (version = word >> 16).
/// A field in a different form gives `None`: then the stitcher uses the first calibration.
fn parse_offset_v6(bytes: &[u8]) -> Option<[[f64; V6_LENS_VALUES]; 2]> {
    let values: Vec<f64> = String::from_utf8_lossy(bytes)
        .split('_')
        .map(|v| v.parse().unwrap_or(f64::NAN))
        .collect();
    let [2.0, lenses @ .., version] = values.as_slice() else {
        return None;
    };
    if lenses.len() != 2 * V6_LENS_VALUES || (*version as u64) >> 16 != 6 {
        return None;
    }
    let lens = |l: usize| -> [f64; V6_LENS_VALUES] {
        std::array::from_fn(|k| lenses[l * V6_LENS_VALUES + k])
    };
    let v6 = [lens(0), lens(1)];
    // The projection divides by z + xi: xi > 0.5 keeps it positive for all rays up to 120 degrees.
    let usable = |c: &[f64; V6_LENS_VALUES]| {
        c.iter().all(|v| v.is_finite())
            && c[0] > 0.5
            && c[1] > 0.0
            && c[2] > 0.0
            && c[24] > 2.0
            && c[25] > 1.0
    };
    v6.iter().all(usable).then_some(v6)
}

enum Value<'a> {
    Varint(u64),
    Fixed64(f64),
    Bytes(&'a [u8]),
}

/// A small reader for the protobuf wire format.
/// It reads varint, 64-bit (as f64) and length-delimited fields. It skips 32-bit fields.
struct ProtobufFields<'a> {
    buffer: &'a [u8],
    i: usize,
    done: bool,
}

impl<'a> ProtobufFields<'a> {
    fn new(buffer: &'a [u8]) -> Self {
        Self {
            buffer,
            i: 0,
            done: false,
        }
    }

    fn varint(&mut self) -> Result<u64> {
        let mut result = 0u64;
        let mut shift = 0;
        while self.i < self.buffer.len() {
            let byte = self.buffer[self.i];
            self.i += 1;
            if shift < 64 {
                result |= u64::from(byte & 0x7f) << shift;
            }
            if byte & 0x80 == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        unsupported("truncated protobuf")
    }
}

impl<'a> Iterator for ProtobufFields<'a> {
    type Item = Result<(u64, Value<'a>)>;

    fn next(&mut self) -> Option<Self::Item> {
        while !self.done && self.i < self.buffer.len() {
            let tag = match self.varint() {
                Ok(tag) => tag,
                Err(error) => return Some(Err(error)),
            };
            let field = tag >> 3;
            match tag & 7 {
                0 => return Some(self.varint().map(|value| (field, Value::Varint(value)))),
                1 => {
                    let Some(bytes) = self.buffer.get(self.i..self.i + 8) else {
                        self.done = true;
                        continue;
                    };
                    self.i += 8;
                    let value = f64::from_le_bytes(bytes.try_into().unwrap());
                    return Some(Ok((field, Value::Fixed64(value))));
                }
                5 => self.i += 4,
                2 => {
                    let length = match self.varint() {
                        Ok(length) => length as usize,
                        Err(error) => return Some(Err(error)),
                    };
                    let end = self.i.saturating_add(length).min(self.buffer.len());
                    let bytes = &self.buffer[self.i..end];
                    self.i = end;
                    return Some(Ok((field, Value::Bytes(bytes))));
                }
                _ => self.done = true,
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_imu_window_of_a_file_whose_times_do_not_increase_stops_at_its_limit() {
        // A large IMU record with all times 0: the time limit never stops the read.
        let len = ((MAX_IMU_WINDOW_SAMPLES + 5000) * IMU_SAMPLE_BYTES) as u64;
        let mut zeros = std::io::Cursor::new(vec![0u8; len as usize]);
        let imu = read_imu_window(&mut zeros, 0, len, None).unwrap().unwrap();
        assert_eq!(imu.ts.len(), MAX_IMU_WINDOW_SAMPLES);
    }

    #[test]
    fn the_flicker_spans_start_5_s_before_the_first_flag_and_end_at_the_first_entry_without_it() {
        // The flags of a clip (times in ms from the first frame), and the spans that the
        // Studio export log gives for them (cut to its range of 3000 to 10320 ms).
        let first = 248_799_756u64;
        let entries = [
            (2134.441, 0),
            (2338.654, 1),
            (4209.103, 1),
            (4409.098, 0),
            (12452.101, 1),
            (14063.0, 1),
        ];
        let mut bytes = Vec::new();
        for (ms, flag) in entries {
            bytes.extend((first + (ms * 1000.0) as u64).to_le_bytes());
            bytes.push(flag);
        }
        let len = bytes.len() as u64;
        let flicker = read_flicker(&mut std::io::Cursor::new(bytes), Some(&(0, len))).unwrap();
        let mut trailer = parse_metadata(&metadata(&[])).unwrap();
        trailer.flicker = flicker;
        assert!(
            trailer.flicker_spans_ms().is_empty(),
            "no first frame time, no spans"
        );
        trailer.first_frame_us = Some(first as f64);
        let spans = trailer.flicker_spans_ms();
        assert_eq!(spans.len(), 2);
        let near = |a: f64, b: f64| (a - b).abs() < 0.01;
        assert!(
            near(spans[0][0], 0.0) && near(spans[0][1], 4409.098),
            "{spans:?}"
        );
        assert!(
            near(spans[1][0], 7452.101) && near(spans[1][1], 14063.0),
            "{spans:?}"
        );
    }

    #[test]
    fn a_flicker_span_that_ends_before_the_first_frame_is_not_given() {
        let first = 10_000_000u64;
        let mut bytes = Vec::new();
        for (ms, flag) in [(-3000.0, 1u8), (-1000.0, 0), (500.0, 1), (900.0, 0)] {
            bytes.extend(((first as f64 + ms * 1000.0) as u64).to_le_bytes());
            bytes.push(flag);
        }
        let len = bytes.len() as u64;
        let mut trailer = parse_metadata(&metadata(&[])).unwrap();
        trailer.flicker = read_flicker(&mut std::io::Cursor::new(bytes), Some(&(0, len))).unwrap();
        trailer.first_frame_us = Some(first as f64);
        assert_eq!(trailer.flicker_spans_ms(), vec![[0.0, 900.0]]);
        // A span that is still open at the last entry, before the first frame.
        trailer.flicker = Some(vec![(first as f64 - 3e6, true), (first as f64 - 1e6, true)]);
        assert_eq!(trailer.flicker_spans_ms(), Vec::<[f64; 2]>::new());
    }

    /// One entry of record 0x700: time (s), ms, flag, latitude, N/S, longitude, E/W, speed, heading, altitude.
    fn gps_entry(time: u64, flag: u8, lat: f64, ns: u8, lon: f64, ew: u8, alt: f64) -> Vec<u8> {
        let mut e = time.to_le_bytes().to_vec();
        e.extend(999u16.to_le_bytes());
        e.push(flag);
        e.extend(lat.to_le_bytes());
        e.push(ns);
        e.extend(lon.to_le_bytes());
        e.push(ew);
        e.extend([1.25f64, 90.0, alt].iter().flat_map(|v| v.to_le_bytes()));
        e
    }

    #[test]
    fn the_gps_record_gives_the_valid_fixes_with_signed_degrees() {
        let bytes: Vec<u8> = [
            gps_entry(1_764_578_483, b'A', 12.5, b'N', 3.25, b'E', 101.5),
            gps_entry(1_764_578_484, b'A', 0.125, b'S', 45.0, b'W', -2.0),
            // A void fix and the entry with time 0 at the end of the record are not used.
            gps_entry(1_764_578_485, b'V', 1.0, b'N', 1.0, b'E', 0.0),
            // A damaged fix (not a position, not a number, a time after 2106) is not used.
            gps_entry(1_764_578_486, b'A', f64::NAN, b'N', 1.0, b'E', 0.0),
            gps_entry(1_764_578_487, b'A', 1.0, b'N', 1e300, b'E', 0.0),
            gps_entry(1_764_578_488, b'A', 91.0, b'N', 1.0, b'E', 0.0),
            gps_entry(1_764_578_489, b'A', 1.0, b'N', 1.0, b'E', f64::INFINITY),
            gps_entry(1 << 40, b'A', 1.0, b'N', 1.0, b'E', 0.0),
            gps_entry(0, b'A', 0.0, b'N', 0.0, b'E', 0.0),
            // A millisecond value of more than 999 would put the fix seconds later in the track.
            {
                let mut e = gps_entry(1_764_578_490, b'A', 1.0, b'N', 1.0, b'E', 0.0);
                e[8..10].copy_from_slice(&5000u16.to_le_bytes());
                e
            },
        ]
        .concat();
        let len = bytes.len() as u64;
        let fixes = read_gps(&mut std::io::Cursor::new(bytes), Some(&(0, len)))
            .unwrap()
            .unwrap();
        assert_eq!(
            fixes,
            vec![
                GpsFix {
                    time_s: 1_764_578_483,
                    ms: 999,
                    latitude: 12.5,
                    longitude: 3.25,
                    altitude_m: 101.5
                },
                GpsFix {
                    time_s: 1_764_578_484,
                    ms: 999,
                    latitude: -0.125,
                    longitude: -45.0,
                    altitude_m: -2.0
                },
            ]
        );
        let mut odd = std::io::Cursor::new(vec![0u8; 54]);
        assert!(read_gps(&mut odd, Some(&(0, 54))).unwrap().is_none());
    }

    #[test]
    fn a_flicker_record_that_is_not_whole_entries_or_goes_back_in_time_is_not_used() {
        let mut odd = std::io::Cursor::new(vec![0u8; 10]);
        assert!(read_flicker(&mut odd, Some(&(0, 10))).unwrap().is_none());
        let mut back = Vec::new();
        for t in [2000u64, 1000] {
            back.extend(t.to_le_bytes());
            back.push(1);
        }
        assert!(
            read_flicker(&mut std::io::Cursor::new(back), Some(&(0, 18)))
                .unwrap()
                .is_none()
        );
    }

    /// ExtraMetadata with a calibration offset and, if `media_type` is not empty, field 26.
    fn metadata(media_type: &[u8]) -> Vec<u8> {
        let offset = vec!["0"; 16].join("_");
        let mut bytes = vec![0x2a, offset.len() as u8];
        bytes.extend(offset.as_bytes());
        if !media_type.is_empty() {
            bytes.extend([0xd2, 0x01, media_type.len() as u8]);
            bytes.extend(media_type);
        }
        bytes
    }

    #[test]
    fn the_sub_media_type_comes_from_field_26() {
        let trailer = parse_metadata(&metadata(&[0x08, 20, 0x10, 0])).unwrap();
        assert_eq!(trailer.sub_media_type, Some(SubMediaType::VideoPure));
        assert!(trailer.is_pure_video());
        let trailer = parse_metadata(&metadata(&[0x08, 6])).unwrap();
        assert_eq!(trailer.sub_media_type, Some(SubMediaType::VideoHdr));
        assert!(!trailer.is_pure_video());
    }

    /// ExtraMetadata with field 109 (the exposure settings) that holds `inner`.
    fn metadata_with_exposure(inner: &[u8]) -> Vec<u8> {
        let mut bytes = metadata(&[]);
        bytes.extend([0xea, 0x06, inner.len() as u8]);
        bytes.extend(inner);
        bytes
    }

    #[test]
    fn the_iso_comes_from_field_109_and_is_only_there_when_the_user_set_it() {
        // field 3 = 1600 (varint c0 0c)
        let trailer = parse_metadata(&metadata_with_exposure(&[0x18, 0xc0, 0x0c])).unwrap();
        assert_eq!(trailer.iso, Some(1600));
        // automatic exposure: the camera writes 0
        let trailer = parse_metadata(&metadata_with_exposure(&[0x18, 0x00])).unwrap();
        assert_eq!(trailer.iso, None);
        // other values of the field are not the ISO; a value that does not fit in 32 bits is refused
        let trailer = parse_metadata(&metadata_with_exposure(&[0x10, 0x05])).unwrap();
        assert_eq!(trailer.iso, None);
        let big = [0x18, 0x80, 0x80, 0x80, 0x80, 0x10];
        assert_eq!(
            parse_metadata(&metadata_with_exposure(&big)).unwrap().iso,
            None
        );
        // no field 109 at all
        assert_eq!(parse_metadata(&metadata(&[])).unwrap().iso, None);
    }

    #[test]
    fn studio_does_not_denoise_a_video_that_the_camera_chip_filtered() {
        // field 149 (key a8 09) = mctf_process_type
        let with = |value: u8| {
            let mut bytes = metadata(&[]);
            bytes.extend([0xa8, 0x09, value]);
            parse_metadata(&bytes).unwrap()
        };
        assert_eq!(with(2).mctf_process_type, Some(MctfProcessType::Amba));
        assert!(!with(2).studio_denoises());
        assert!(with(1).studio_denoises());
        assert!(with(4).studio_denoises());
        assert!(parse_metadata(&metadata(&[])).unwrap().studio_denoises());
    }

    #[test]
    fn the_hdr_process_type_comes_from_field_74() {
        // field 74 (key d0 04) = 2
        let mut bytes = metadata(&[]);
        bytes.extend([0xd0, 0x04, 2]);
        assert_eq!(
            parse_metadata(&bytes).unwrap().hdr_process_type,
            Some(HdrProcessType::NoHdr)
        );
        assert_eq!(
            parse_metadata(&metadata(&[])).unwrap().hdr_process_type,
            None
        );
    }

    #[test]
    fn a_crop_with_a_size_of_1_or_less_is_no_crop() {
        // field 27 (key da 01)
        let with = |inner: &[u8]| {
            let mut bytes = metadata(&[]);
            bytes.extend([0xda, 0x01, inner.len() as u8]);
            bytes.extend(inner);
            parse_metadata(&bytes).unwrap().window_crop
        };
        // source 5376x5376 (varint 80 2a), image 5312x5312 (varint c0 29)
        let video = [
            0x08, 0x80, 0x2a, 0x10, 0x80, 0x2a, 0x18, 0xc0, 0x29, 0x20, 0xc0, 0x29,
        ];
        assert_eq!(
            with(&video),
            Some([5376.0, 5376.0, 5312.0, 5312.0, 0.0, 0.0])
        );
        assert_eq!(with(&[0x08, 0, 0x10, 0, 0x18, 0, 0x20, 0]), None);
        // no image size: Insta360 uses 1
        assert_eq!(with(&video[..6]), None);
    }

    #[test]
    fn the_first_exposure_is_at_the_first_frame_time() {
        let table: Vec<Exposure> = (0..10)
            .map(|i| Exposure {
                timestamp_us: 1e6 + f64::from(i) * 33_333.0,
                duration_s: 0.01,
            })
            .collect();
        assert_eq!(first_exposure(&table, Some(1e6 + 66_666.0), 5), Some(2));
        // A table that starts 1 s after the first frame does not have its time.
        assert_eq!(first_exposure(&table, Some(0.0), 5), None);
        assert_eq!(first_exposure(&table, None, 5), Some(5));
    }

    #[test]
    fn the_camera_trim_comes_from_fields_154_and_155() {
        // field 154 = 3000 (key d0 09, varint b8 17), field 155 = 2000 (key d8 09, varint d0 0f)
        let mut bytes = metadata(&[]);
        bytes.extend([0xd0, 0x09, 0xb8, 0x17, 0xd8, 0x09, 0xd0, 0x0f]);
        assert_eq!(parse_metadata(&bytes).unwrap().trim_ms, [3000, 2000]);
        assert_eq!(parse_metadata(&metadata(&[])).unwrap().trim_ms, [0, 0]);
    }

    #[test]
    fn a_file_without_field_26_is_not_a_pure_video() {
        let trailer = parse_metadata(&metadata(&[])).unwrap();
        assert_eq!(trailer.sub_media_type, None);
        assert!(!trailer.is_pure_video());
    }
}
