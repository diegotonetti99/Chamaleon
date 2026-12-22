//! This module finds the "up" direction at the time of the photo, or at the time of each frame of a video.
//!
//! It integrates the gyroscope data of the IMU stream.
//! It gets the mean gravity from the accelerometer in a 10 s window.
//! Then it normalizes the gravity and smooths it with a zero-phase, 2nd-order Butterworth low-pass filter.
//! A minimal rotation, which it adds to step by step, levels each orientation.
//! As Insta360 (`GyroProcessImpl::inputGyroDataBatchWithBoxGravityFilter`), a stream shorter than the window
//! gets one gravity, the mean of all its samples, and one levelling rotation for all orientations.
//! Before the integration, it removes the gyroscope bias of the last still period (see `remove_still_bias`).
//! We compared all constants with exports from Insta360 Studio.

use crate::error::{invalid, unsupported, Result};
use crate::math::*;
use crate::trailer::{frame_times_us, Attitude, Imu, Trailer};
use std::collections::VecDeque;

const GRAVITY_BOX_WINDOW_S: f64 = 10.0;
const GRAVITY_LOWPASS_HZ: f64 = 0.02;
const QUAT_TIME_OFFSET_S: f64 = 0.001;

// These are signed-permutation frames. They give the axes of the X5 IMU,
// and the sphere <- camera and output <- sphere conventions of the projection.
const IMU_ALIGN: Mat3 = [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]];
const SPHERE_IN: Mat3 = [[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]];
const SPHERE_OUT: Mat3 = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]];

/// A second-order Butterworth low-pass filter (bilinear transform with prewarp).
#[derive(Debug, Clone, Copy)]
pub struct Biquad {
    pub b: [f64; 3],
    pub a: [f64; 3],
}

pub fn butter2_lowpass(fc: f64, fs: f64) -> Biquad {
    let k = (std::f64::consts::PI * fc / fs).tan();
    let n = 1.0 / (1.0 + std::f64::consts::SQRT_2 * k + k * k);
    let b0 = k * k * n;
    Biquad {
        b: [b0, 2.0 * b0, b0],
        a: [
            1.0,
            2.0 * (k * k - 1.0) * n,
            (1.0 - std::f64::consts::SQRT_2 * k + k * k) * n,
        ],
    }
}

fn lfilter2(f: &Biquad, x: &[f64], mut z0: f64, mut z1: f64) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    for i in 0..x.len() {
        y[i] = f.b[0] * x[i] + z0;
        z0 = f.b[1] * x[i] - f.a[1] * y[i] + z1;
        z1 = f.b[2] * x[i] - f.a[2] * y[i];
    }
    y
}

/// A zero-phase filter, the same as MATLAB filtfilt.
/// It extends the signal by 3 * (order) samples with odd symmetry and starts in the steady state.
/// A signal with 6 samples or fewer is too short for the extension. The function gives it back without a change.
pub fn filtfilt2(f: &Biquad, x: &[f64]) -> Vec<f64> {
    let nf = 6;
    if x.len() <= nf {
        return x.to_vec();
    }
    let (b, a) = (f.b, f.a);
    // This is lfilter_zi. Solve (I - companion(a)^T) zi = b[1:] - a[1:] * b[0].
    let (m00, m01, m10, m11) = (1.0 + a[1], -1.0, a[2], 1.0);
    let (r0, r1) = (b[1] - a[1] * b[0], b[2] - a[2] * b[0]);
    let det = m00 * m11 - m01 * m10;
    let zi = [(r0 * m11 - m01 * r1) / det, (m00 * r1 - m10 * r0) / det];
    let n = x.len();
    let mut ext = Vec::with_capacity(n + 2 * nf);
    ext.extend((0..nf).map(|i| 2.0 * x[0] - x[nf - i]));
    ext.extend_from_slice(x);
    ext.extend((0..nf).map(|i| 2.0 * x[n - 1] - x[n - 2 - i]));
    let mut forward = lfilter2(f, &ext, zi[0] * ext[0], zi[1] * ext[0]);
    forward.reverse();
    let mut backward = lfilter2(f, &forward, zi[0] * forward[0], zi[1] * forward[0]);
    backward.reverse();
    backward[nf..backward.len() - nf].to_vec()
}

/// Level orientation quaternions (frame 0 -> body) at `times`.
/// The function gives `None` if the stream is shorter than the gravity window.
pub struct GravityQuats {
    pub times: Vec<f64>,
    pub quats: Vec<Quat>,
}

pub fn box_gravity_quats(ts: &[f64], acc: &[Vec3], gyr: &[Vec3]) -> Option<GravityQuats> {
    box_gravity_quats_window(ts, acc, gyr, GRAVITY_BOX_WINDOW_S)
}

/// The same as [`box_gravity_quats`], with a gravity window of `window_s` seconds.
fn box_gravity_quats_window(
    ts: &[f64],
    acc: &[Vec3],
    gyr: &[Vec3],
    window_s: f64,
) -> Option<GravityQuats> {
    let n = ts.len();
    if n < 2 || acc.len() != n || gyr.len() != n {
        return None;
    }
    let dt = (ts[n - 1] - ts[0]) / (n - 1) as f64;
    if dt.is_nan() || dt <= 0.0 {
        return None;
    }
    let mut q: Quat = [0.0, 0.0, 0.0, 1.0];
    let mut quats = Vec::with_capacity(n);
    let mut times = Vec::with_capacity(n);
    let mut sums: Vec<Vec3> = Vec::with_capacity(n);
    quats.push(q);
    times.push(ts[0]);
    sums.push(acc[0]);
    for j in 1..n {
        let step = ts[j] - ts[j - 1];
        let th: Vec3 = std::array::from_fn(|k| -(gyr[j - 1][k] + gyr[j][k]) * 0.5 * step);
        let angle = norm(&th);
        let s = if angle <= 1e-7 {
            0.5
        } else {
            (angle * 0.5).sin() / angle
        };
        let w = if angle <= 1e-7 {
            1.0 - angle * angle / 8.0
        } else {
            (angle * 0.5).cos()
        };
        let dq: Quat = [th[0] * s, th[1] * s, th[2] * s, w];
        q = qnormalize(&qmul(&qnormalize(&dq), &q));
        quats.push(q);
        times.push((ts[j - 1] + ts[j]) * 0.5 + QUAT_TIME_OFFSET_S);
        let rotated = qrotate(&qconj(&q), &acc[j]);
        let last = sums[j - 1];
        sums.push([
            last[0] + rotated[0],
            last[1] + rotated[1],
            last[2] + rotated[2],
        ]);
    }

    if window_s / dt + 3.0 > n as f64 {
        // Shorter than the window: the mean gravity of all samples levels all orientations.
        let gravity = normalize(&sums[n - 1]);
        if gravity.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let levelling = level_step(&[0.0, 0.0, 0.0, 1.0], &gravity);
        let quats = quats.iter().map(|q| qmul(q, &qconj(&levelling))).collect();
        return Some(GravityQuats { times, quats });
    }
    // The low-pass filter needs more than 6 samples.
    if n < 7 {
        return None;
    }
    let h = ((window_s * 0.5) / dt).floor() as usize;
    let mut gravity: Vec<Vec3> = vec![[0.0; 3]; n];
    for c in h..n - h {
        gravity[c] = normalize(&std::array::from_fn(|k| sums[c + h][k] - sums[c - h][k]));
    }
    let (first, last) = (gravity[h], gravity[n - h - 1]);
    gravity[..h].fill(first);
    gravity[n - h..].fill(last);
    let filter = butter2_lowpass(GRAVITY_LOWPASS_HZ, 1.0 / dt);
    let smooth: [Vec<f64>; 3] = std::array::from_fn(|k| {
        filtfilt2(&filter, &gravity.iter().map(|g| g[k]).collect::<Vec<_>>())
    });
    // A window with zero gravity gives NaN. The levelling would then turn the image 180 degrees without an error.
    // A photo then uses the first sample, which `finite` checks. Video stabilization then gives an error.
    if smooth.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }

    let mut levelling: Quat = [0.0, 0.0, 0.0, 1.0];
    let quats = quats
        .iter()
        .enumerate()
        .map(|(i, qn)| {
            levelling = level_step(&levelling, &[smooth[0][i], smooth[1][i], smooth[2][i]]);
            qmul(qn, &qconj(&levelling))
        })
        .collect();
    Some(GravityQuats { times, quats })
}

/// Adds to `levelling` the minimal rotation that turns `-gravity` (after `levelling`) to +z.
fn level_step(levelling: &Quat, gravity: &Vec3) -> Quat {
    let p = normalize(&qrotate(
        levelling,
        &[-gravity[0], -gravity[1], -gravity[2]],
    ));
    let w = ((p[2] + 1.0) * 0.5).sqrt();
    let step: Quat = if w > 1e-6 {
        [(p[1] * 0.5) / w, (-p[0] * 0.5) / w, 0.0, w]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    };
    qnormalize(&qmul(&step, levelling))
}

// A sample with zero gravity can stitch a black image without an error. This check prevents that.
fn finite(m: Mat3) -> Result<Mat3> {
    if m.iter().flatten().any(|v| !v.is_finite()) {
        return unsupported("IMU gives no usable gravity");
    }
    Ok(m)
}

/// The levelled orientation of the camera over the IMU stream, and the levelling of the first sample.
/// `sequence` is `None` if the stream is too short for the gravity window, or its gravity is not finite.
struct Levelled {
    sequence: Option<GravityQuats>,
    /// The samples in the range of the sensor and in time order, for the sequence.
    usable: usize,
    /// Not checked: `finite` checks it only when a frame uses it.
    first_sample: Mat3,
}

/// Integrates and levels the IMU stream. `with_sequence` is false when only the first sample is necessary.
fn levelled(trailer: &Trailer, imu: &Imu, with_sequence: bool) -> Result<Levelled> {
    if imu.is_empty() {
        // Without gravity and without an attitude, there is no "up". A frame that is not level is also not upright.
        // The file reader keeps an attitude only with 2 or more samples; a `Trailer` made by hand can have fewer.
        return match trailer.attitude.as_deref() {
            Some(samples) if samples.len() >= 2 => Ok(levelled_attitude(trailer, samples)),
            _ => unsupported("no IMU record in trailer"),
        };
    }
    let (acc_range, gyro_range) = (trailer.acc_range, trailer.gyro_range);
    // The motion sensor has the nominal alignment of the camera body: the calibration rotations belong to the
    // lenses only. With the rotation of lens 0 here, the level was 0.3 to 0.6 degree from the Studio export.
    let body = rotate_matrix(0.0, 0.0, 90.0);
    let count = imu.len();
    let value = |i: usize, k: usize| f64::from(imu.raw[i * 6 + k]) - 32768.0;
    let acc: Vec<Vec3> = (0..count)
        .map(|i| std::array::from_fn(|k| acc_range * value(i, k) / 32768.0))
        .collect();
    let first_sample = {
        let levelled =
            rotation_between(&apply(&mul(&body, &IMU_ALIGN), &acc[0]), &[0.0, 0.0, -1.0]);
        mul(&mul(&SPHERE_IN, &transpose(&levelled)), &SPHERE_OUT)
    };
    if !with_sequence {
        return Ok(Levelled {
            sequence: None,
            usable: 0,
            first_sample,
        });
    }
    let gyr: Vec<Vec3> = (0..count)
        .map(|i| std::array::from_fn(|k| (gyro_range * value(i, k + 3) / 32768.0).to_radians()))
        .collect();

    let sequence_frame = mul(&IMU_ALIGN, &transpose(&body));
    let gyro_limit = gyro_range.to_radians();
    let (mut ts, mut seq_acc, mut kept_gyr) = (Vec::new(), Vec::new(), Vec::new());
    let mut last_ts = -1.0f64;
    for i in 0..count {
        let keep = acc[i].iter().all(|v| v.abs() < acc_range)
            && gyr[i].iter().all(|v| v.abs() < gyro_limit)
            && imu.ts[i] > last_ts;
        last_ts = last_ts.max(imu.ts[i]);
        if !keep {
            continue;
        }
        ts.push(imu.ts[i] / 1e6);
        seq_acc.push(apply(&sequence_frame, &acc[i]));
        kept_gyr.push(gyr[i]);
    }
    // `read_imu` removes the bias at the sensor rate, before it averages the samples.
    let rates = if imu.gyro_bias_removed {
        kept_gyr
    } else {
        remove_still_bias(&kept_gyr)
    };
    let seq_gyr: Vec<Vec3> = rates.iter().map(|g| apply(&sequence_frame, g)).collect();
    Ok(Levelled {
        sequence: box_gravity_quats(&ts, &seq_acc, &seq_gyr),
        usable: ts.len(),
        first_sample,
    })
}

/// The levelled orientation from the attitude that the camera calculated. The heading of the camera at the first frame
/// is the view direction, as Insta360 Studio. Samples of the previous recording can be at the start of the record.
fn levelled_attitude(trailer: &Trailer, samples: &[Attitude]) -> Levelled {
    // The axes of the attitude: the world z is up, where the sequence has -z as up, and the camera axes differ.
    const CAMERA: Quat = [
        std::f64::consts::FRAC_1_SQRT_2,
        std::f64::consts::FRAC_1_SQRT_2,
        0.0,
        0.0,
    ];
    const WORLD: Quat = [1.0, 0.0, 0.0, 0.0];
    let base: Vec<Quat> = samples
        .iter()
        .map(|s| {
            let [w, x, y, z] = s.quat;
            qmul(&qmul(&CAMERA, &qnormalize(&[x, y, z, w])), &WORLD)
        })
        .collect();
    let start_us = frame_times_us(trailer, 1, 0.0)[0];
    let first = (0..samples.len())
        .min_by(|&a, &b| {
            let distance = |i: usize| (samples[i].time_us - start_us).abs();
            distance(a).total_cmp(&distance(b))
        })
        .unwrap_or(0);
    // The level first frame is the minimal rotation, as for the IMU stream.
    let up = qrotate(&base[first], &[0.0, 0.0, -1.0]);
    let level = qconj(&level_step(&[0.0, 0.0, 0.0, 1.0], &up));
    // Insta360 Studio keeps the heading of the camera y axis: the minimal rotation turns it when the camera is not
    // upright (2 degrees at a tilt of 33 degrees), thus turn it back about the vertical axis.
    let y = qrotate(&level, &[0.0, 1.0, 0.0]);
    let turn = 0.5 * (std::f64::consts::FRAC_PI_2 - y[1].atan2(y[0]));
    let level = qmul(&level, &[0.0, 0.0, -turn.sin(), turn.cos()]);
    let heading = qmul(&qconj(&base[first]), &level);
    let quats: Vec<Quat> = base.iter().map(|q| qmul(q, &heading)).collect();
    Levelled {
        usable: quats.len(),
        first_sample: mul(&mul(&SPHERE_IN, &qmatrix(&quats[first])), &SPHERE_OUT),
        sequence: Some(GravityQuats {
            times: samples.iter().map(|s| s.time_us / 1e6).collect(),
            quats,
        }),
    }
}

/// Insta360 `InertialStatistic(501, 50)`: the mean gyroscope rate (rad/s) of the last still period.
/// A period is still when, on each axis, the mean of the last 501 samples is less than 0.03 rad/s and the mean
/// square difference of two sliding 50-sample sums (divided by 51) over the last 401 positions is less than 5e-6.
/// The counts are samples of the sensor rate (1 kHz on the X5), thus it must get all samples.
pub(crate) struct StillBias {
    sums: VecDeque<Vec3>,
    square_sums: VecDeque<Vec3>,
    mean: Vec3,
}

impl StillBias {
    const N: usize = 501;
    const M: usize = 50;
    const MAX_MEAN: f64 = 0.03;
    const MAX_VARIANCE: f64 = 5e-6;
    /// Insta360 gives the first samples to the statistic before the integration.
    pub(crate) const WARM_UP: usize = 2000;

    pub(crate) fn new() -> Self {
        StillBias {
            sums: VecDeque::with_capacity(Self::N + 2),
            square_sums: VecDeque::with_capacity(Self::N - 2 * Self::M + 2),
            mean: [0.0; 3],
        }
    }

    /// The bias: the mean rate of the last still period, 0 before the first.
    pub(crate) fn bias(&self) -> Vec3 {
        self.mean
    }

    /// As `InertialStatistic::Process`.
    pub(crate) fn process(&mut self, rate: &Vec3) {
        let (n, m) = (Self::N, Self::M);
        let sum = self
            .sums
            .back()
            .map_or(*rate, |last| std::array::from_fn(|i| last[i] + rate[i]));
        self.sums.push_back(sum);
        if self.sums.len() > 2 * m {
            let a = &self.sums;
            let k = a.len() - 1;
            let d: Vec3 = std::array::from_fn(|i| {
                (a[k][i] + a[k - 2 * m][i] - 2.0 * a[k - m][i]) / (m + 1) as f64
            });
            let square = self.square_sums.back().map_or([0.0; 3], |last| *last);
            self.square_sums
                .push_back(std::array::from_fn(|i| square[i] + d[i] * d[i]));
        }
        let mut variance = [f64::INFINITY; 3];
        if self.square_sums.len() > n - 2 * m {
            let (first, last, count) = (
                self.square_sums[0],
                self.square_sums[self.square_sums.len() - 1],
                self.square_sums.len(),
            );
            variance = std::array::from_fn(|i| (last[i] - first[i]) / (count - 1) as f64);
            self.square_sums.pop_front();
        }
        let mut mean = [f64::INFINITY; 3];
        if self.sums.len() > n {
            let (first, last, count) = (
                self.sums[0],
                self.sums[self.sums.len() - 1],
                self.sums.len(),
            );
            mean = std::array::from_fn(|i| (last[i] - first[i]) / (count - 1) as f64);
            self.sums.pop_front();
        }
        if mean.iter().all(|v| v.abs() < Self::MAX_MEAN)
            && variance.iter().all(|v| v.abs() < Self::MAX_VARIANCE)
        {
            self.mean = mean;
        }
    }
}

/// Removes the gyroscope bias as Insta360 (`inputGyroDataBatchWithBoxGravityFilter`). The statistic first gets
/// the first 2000 samples. Then each sample after the first gets the bias of the statistic after that sample.
/// The bias is 0 until the statistic finds a still period, thus a hand-held clip does not change.
fn remove_still_bias(rates: &[Vec3]) -> Vec<Vec3> {
    let mut still = StillBias::new();
    for rate in rates.iter().take(StillBias::WARM_UP) {
        still.process(rate);
    }
    let mut out = Vec::with_capacity(rates.len());
    out.extend(rates.first());
    for rate in rates.iter().skip(1) {
        still.process(rate);
        out.push(std::array::from_fn(|i| rate[i] - still.mean[i]));
    }
    out
}

/// Samples the levelled orientation at `t_us` (IMU clock) as an output direction -> camera rotation.
/// A time before the first or after the last orientation uses the nearest orientation.
fn level_at(sequence: &GravityQuats, t_us: f64) -> Result<Mat3> {
    let GravityQuats { times, quats } = sequence;
    let t = t_us / 1e6;
    let last = times.len() - 2;
    let k = match times.partition_point(|&time| time <= t) {
        0 => 0,
        i => (i - 1).min(last),
    };
    let f = ((t - times[k]) / (times[k + 1] - times[k])).clamp(0.0, 1.0);
    let (q0, q1) = (quats[k], quats[k + 1]);
    let sign = if q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3] < 0.0 {
        -1.0
    } else {
        1.0
    };
    let q = qnormalize(&std::array::from_fn(|i| {
        (1.0 - f) * q0[i] + f * sign * q1[i]
    }));
    finite(mul(&mul(&SPHERE_IN, &qmatrix(&q)), &SPHERE_OUT))
}

/// Gives the output direction -> camera rotation that levels the photo, or the first frame of a video.
pub fn orientation(trailer: &Trailer) -> Result<Mat3> {
    let empty = Imu::default();
    let imu = trailer.imu.as_ref().unwrap_or(&empty);
    let levelled = levelled(trailer, imu, trailer.first_frame_us.is_some())?;
    match (&levelled.sequence, trailer.first_frame_us) {
        (Some(sequence), Some(first_frame_us)) => level_at(sequence, first_frame_us),
        _ => finite(levelled.first_sample),
    }
}

/// How a video turns with the camera.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stabilization {
    /// The orientation of the first frame for all the frames. The video turns and tilts with the camera.
    Off,
    /// A level horizon and a fixed view direction in each frame, as the default export of Insta360 Studio.
    Lock,
    /// A level horizon in each frame, and the view direction follows the smoothed heading of lens 1, as Insta360
    /// Studio with "Direction Lock" on (`kZDirectional`).
    Follow,
}

/// A lens axis nearer than 30 degrees to the vertical has no usable heading (`ZDirectionalPathPlan`).
const VERTICAL_COS: f64 = 0.866_025_403_784_438_7;

/// Gives the output direction -> camera rotation for each frame time (µs, IMU clock), see [`Stabilization`].
/// Use the full IMU stream from [`crate::read_imu`] for `Lock` and `Follow`.
/// A stream shorter than the 10 s gravity window uses the mean gravity of all its samples. `Lock` and `Follow`
/// give [`crate::Error::Unsupported`] when the stream gives no orientations: it has fewer than 2 usable samples,
/// or its gravity is not finite. Then use `Off`.
pub fn frame_orientations(
    trailer: &Trailer,
    imu: &Imu,
    times_us: &[f64],
    mode: Stabilization,
) -> Result<Vec<Mat3>> {
    if mode == Stabilization::Off {
        return Ok(vec![orientation(trailer)?; times_us.len()]);
    }
    let levelled = levelled(trailer, imu, true)?;
    let Some(sequence) = &levelled.sequence else {
        return unsupported(format!(
            "the IMU stream gives no orientations: it is too short, or its gravity is not usable ({} usable samples)",
            levelled.usable
        ));
    };
    let mut frames = times_us
        .iter()
        .map(|&t| level_at(sequence, t))
        .collect::<Result<Vec<_>>>()?;
    if mode == Stabilization::Follow && !frames.is_empty() {
        direction_lock(trailer, sequence, times_us, &mut frames)?;
    }
    Ok(frames)
}

/// The row rotations of each frame for the rolling shutter correction (see [`crate::FrameRotation`]): for each
/// lens, `samples` rotations at evenly spaced times from `t - sweep / 2` (top row) to `t + sweep / 2` (bottom
/// row), with `t` the frame time of that lens. As Insta360 (`R = qB * q(t_row) * qA`), the view correction of
/// the frame stays and the camera attitude changes: `R(t_row) = L(t_row) * L(t)^T * frame`, with `L` the levelled
/// attitude. `frames` are the rotations of [`frame_orientations`] at the lens 0 times. Gives empty rows if the
/// IMU stream gives no attitude.
pub fn rolling_rotations(
    trailer: &Trailer,
    imu: &Imu,
    frames: &[Mat3],
    lens_times_us: &[Vec<f64>; 2],
    sweep_us: f64,
    samples: usize,
) -> Result<Vec<[Vec<Mat3>; 2]>> {
    if lens_times_us.iter().any(|times| times.len() < frames.len()) {
        return invalid("each lens needs a time for each frame");
    }
    let none = || vec![[Vec::new(), Vec::new()]; frames.len()];
    if sweep_us <= 0.0 || samples < 2 || imu.is_empty() {
        return Ok(none());
    }
    let levelled = levelled(trailer, imu, true)?;
    let Some(sequence) = &levelled.sequence else {
        return Ok(none());
    };
    frames
        .iter()
        .enumerate()
        .map(|(i, frame)| {
            let view = mul(&transpose(&level_at(sequence, lens_times_us[0][i])?), frame);
            // A collect of `Result` items does not know the length and reserves 8 for 5. A video keeps these rows
            // for all its frames.
            let lens = |l: usize| -> Result<Vec<Mat3>> {
                let mut rows = Vec::with_capacity(samples);
                for k in 0..samples {
                    let f = k as f64 / (samples - 1) as f64;
                    let t = lens_times_us[l][i] + sweep_us * (f - 0.5);
                    rows.push(mul(&level_at(sequence, t)?, &view));
                }
                Ok(rows)
            };
            Ok([lens(0)?, lens(1)?])
        })
        .collect()
}

/// Turns each locked frame about the vertical axis by the smoothed heading change of the camera.
/// The output y axis is up. The heading is the direction of a horizontal camera axis in the output.
/// As Insta360 Studio with "Direction Lock" on (`OptOrientWithZDirectional`): the view turns about the vertical with
/// the heading of lens 1 (the ray to the centre of its image, `getQuaternionToRenderCenter`), plus 180 degrees. The
/// heading of each frame goes through a path plan for a vertical lens axis, a centred box filter of 3 s
/// (`QuaternionBoxFilter`: for turns about the vertical, the circular mean) and 300 passes of a 3-tap mean
/// (`QuaternionIteratorWindowFilterNoBoundry`). With one sample for each frame, the output agrees with the Studio
/// export within 0.2 degree (a 0.05 s sample grid gave errors of up to 3.7 degrees).
fn direction_lock(
    trailer: &Trailer,
    sequence: &GravityQuats,
    times_us: &[f64],
    frames: &mut [Mat3],
) -> Result<()> {
    let times: Vec<f64> = times_us.iter().map(|t| t / 1e6).collect();
    // The ray to the centre of the image of lens 1, and the camera up axis at right angles to it.
    // The lens projection only: the blend masks do not change the ray.
    let model = crate::lens::LensModel::without_blend(trailer, 1000, IDENTITY)?;
    let start = apply(&transpose(&model.lenses[1].rotation), &[0.0, 0.0, 1.0]);
    let axis = model
        .pixel_ray(1, 999.0 / 2.0, 999.0 / 2.0, &start)
        .unwrap_or(start);
    let up = normalize(&cross(
        &[-axis[0], -axis[1], -axis[2]],
        &normalize(&cross(&[0.0, 1.0, 0.0], &[-axis[0], -axis[1], -axis[2]])),
    ));
    let world: Vec<(Vec3, Vec3)> = times
        .iter()
        .map(|&t| {
            let to_world = transpose(&level_at(sequence, t * 1e6)?);
            Ok((apply(&to_world, &axis), apply(&to_world, &up)))
        })
        .collect::<Result<_>>()?;
    let headings = path_plan(&world);
    let smooth = smooth_headings(&headings, &times);
    // Each frame turns about the vertical by the smoothed heading at its time (clamped to the samples).
    for (frame, &t_us) in frames.iter_mut().zip(times_us) {
        let t = t_us / 1e6;
        let k = times
            .partition_point(|&s| s <= t)
            .saturating_sub(1)
            .min(times.len() - 1);
        let a = if k + 1 < times.len() {
            let f = ((t - times[k]) / (times[k + 1] - times[k])).clamp(0.0, 1.0);
            smooth[k] + f * wrap(smooth[k + 1] - smooth[k])
        } else {
            smooth[k]
        };
        let (sa, ca) = (a + std::f64::consts::PI).sin_cos();
        let turn: Mat3 = [[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]];
        *frame = mul(frame, &turn);
    }
    Ok(())
}

/// An angle in (-pi, pi], with one step of 2 pi (as Insta360).
fn wrap(a: f64) -> f64 {
    use std::f64::consts::{PI, TAU};
    if a > PI {
        a - TAU
    } else if a < -PI {
        a + TAU
    } else {
        a
    }
}

/// The heading (about the vertical, radians) of a world direction.
fn heading(v: &Vec3) -> f64 {
    v[0].atan2(v[2])
}

/// `ZDirectionalPathPlan`: the heading of the lens axis for each sample. Where the lens axis is near the vertical,
/// the heading of the camera up axis bridges the gap, and the offset of the bridge decays to 0 after the run
/// (3 pi / 2 per box window).
fn path_plan(world: &[(Vec3, Vec3)]) -> Vec<f64> {
    let n = world.len();
    let step = 4.712_388_980_384_69 / box_size(n, None) as f64;
    // `Some(angle)`: a sample that the plan has already set to a turn about the vertical.
    let mut set: Vec<Option<f64>> = vec![None; n];
    let vertical = |v: &Vec3| v[1].abs() >= VERTICAL_COS;
    let axis_mostly_vertical =
        world.iter().filter(|(a, _)| vertical(a)).count() as f64 >= 0.7 * n as f64;
    let flag: Vec<bool> = world
        .iter()
        .map(|(a, b)| vertical(if axis_mostly_vertical { b } else { a }))
        .collect();
    // The primary and the secondary heading. A turn about the vertical has the heading of its angle for the lens
    // axis, and 0 (atan2 of 0, 0) for the up axis.
    let lens = |i: usize, set: &[Option<f64>]| set[i].unwrap_or_else(|| heading(&world[i].0));
    let upward =
        |i: usize, set: &[Option<f64>]| set[i].map_or_else(|| heading(&world[i].1), |_| 0.0);
    let primary = |i: usize, set: &[Option<f64>]| {
        if axis_mostly_vertical {
            upward(i, set)
        } else {
            lens(i, set)
        }
    };
    let secondary = |i: usize, set: &[Option<f64>]| {
        if axis_mostly_vertical {
            lens(i, set)
        } else {
            upward(i, set)
        }
    };
    let mut prev = 0.0;
    let mut start = 0;
    if flag[0] {
        let Some(k) = (1..n).find(|&i| !flag[i]) else {
            // All samples are near the vertical: the secondary heading (Insta360 reads past the end here).
            return (0..n).map(|i| secondary(i, &set)).collect();
        };
        let off = wrap(primary(k, &set) - secondary(k - 1, &set));
        for j in (0..k).rev() {
            set[j] = Some(wrap(off + secondary(j, &set)));
        }
        prev = primary(k, &set);
        if !axis_mostly_vertical {
            start = k;
        }
    }
    let (mut off, mut in_run) = (0.0, false);
    for i in start..n {
        let out = if !flag[i] {
            let p = primary(i, &set);
            if in_run {
                off = wrap(prev - p);
            } else {
                off = if off > step {
                    off - step
                } else if off < -step {
                    off + step
                } else {
                    0.0
                };
            }
            in_run = false;
            wrap(p + off)
        } else {
            let s = secondary(i, &set);
            if !in_run {
                off = wrap(prev - s);
            }
            in_run = true;
            wrap(s + off)
        };
        set[i] = Some(out);
        prev = out;
    }
    set.into_iter().map(|v| v.unwrap_or(0.0)).collect()
}

/// The box window of Insta360 for the sample times: max(35, int(3 / mean step)) samples.
fn box_size(n: usize, times: Option<&[f64]>) -> usize {
    let dt = match times {
        Some(t) if n > 1 => (t[n - 1] - t[0]) / (n - 1) as f64,
        _ => 0.033,
    };
    let size = (3.0 / dt) as usize;
    if size < 36 {
        35
    } else {
        size
    }
}

/// The centred box filter (circular mean, the window shrinks at the ends) and 300 passes of the 3-tap mean (the
/// first and the last sample stay), on the headings of the plan.
fn smooth_headings(headings: &[f64], times: &[f64]) -> Vec<f64> {
    let n = headings.len();
    let mut out = headings.to_vec();
    let h = (box_size(n, Some(times)) / 2).min((n / 2).saturating_sub(1));
    if h > 1 && 2 * h + 2 < n {
        out = (0..n)
            .map(|i| {
                let r = h.min(i).min(n - 1 - i);
                let (s, c) = headings[i - r..=i + r]
                    .iter()
                    .fold((0.0, 0.0), |(s, c), a| (s + a.sin(), c + a.cos()));
                s.atan2(c)
            })
            .collect();
    }
    // Unwrap, then the passes of the 3-tap mean (Jacobi).
    const TURN: f64 = std::f64::consts::TAU;
    for i in 1..n {
        // Not `wrap`: it takes off one turn at most, and `out[i - 1]` can be many turns away.
        let step = out[i] - out[i - 1];
        out[i] = out[i - 1] + step - TURN * (step / TURN).round();
    }
    if n >= 3 {
        for _ in 0..300 {
            let previous = out.clone();
            for i in 1..n - 1 {
                out[i] = (previous[i - 1] + previous[i] + previous[i + 1]) / 3.0;
            }
        }
    }
    out
}

#[cfg(test)]
mod still_bias_tests {
    use super::*;

    fn tripod(n: usize, rate: impl Fn(usize) -> Vec3) -> Vec<Vec3> {
        (0..n).map(rate).collect()
    }

    #[test]
    fn a_still_camera_loses_its_gyroscope_bias() {
        let bias = [0.01, -0.005, 0.002];
        let out = remove_still_bias(&tripod(3000, |_| bias));
        // As Insta360, the first sample keeps its rate.
        assert_eq!(out[0], bias);
        for rate in &out[1..] {
            assert!(rate.iter().all(|v| v.abs() < 1e-12), "{rate:?}");
        }
    }

    #[test]
    fn a_turning_or_shaking_camera_keeps_its_rates() {
        // A mean of 0.05 rad/s is not still.
        let turning = tripod(3000, |_| [0.05, 0.0, 0.0]);
        assert_eq!(remove_still_bias(&turning), turning);
        // A small mean, but the 50-sample sums change too much (variance more than 5e-6).
        let shaking = tripod(3000, |i| {
            [if (i / 50) % 2 == 0 { 0.02 } else { -0.02 }, 0.0, 0.0]
        });
        assert_eq!(remove_still_bias(&shaking), shaking);
    }

    #[test]
    fn the_bias_starts_when_the_statistic_finds_the_still_period() {
        // 3000 samples of shaking, then a tripod with a bias from sample 3000. The 501-sample mean is the bias
        // from sample 3500.
        let bias = [0.004, 0.0, -0.003];
        let rates = tripod(5000, |i| match i {
            0..3000 if (i / 50) % 2 == 0 => [0.3, -0.2, 0.1],
            0..3000 => [-0.3, 0.2, -0.1],
            _ => bias,
        });
        let out = remove_still_bias(&rates);
        // The onset and the first mean come from an independent implementation of the decoded statistic.
        assert_eq!(out[3000], bias);
        assert_eq!(out[3493], bias);
        let first_mean = [0.00035928, 0.00239521, -0.00416168];
        for i in 0..3 {
            assert!(
                (out[3494][i] - (bias[i] - first_mean[i])).abs() < 1e-8,
                "{:?}",
                out[3494]
            );
        }
        for rate in &out[3500..] {
            assert!(rate.iter().all(|v| v.abs() < 1e-12), "{rate:?}");
        }
    }
}

#[cfg(test)]
mod attitude_tests {
    use super::*;
    use crate::trailer::Attitude;

    fn bare_trailer(attitude: Option<Vec<Attitude>>) -> Trailer {
        Trailer {
            offset: [0.0; 16],
            offset_v6: None,
            window_crop: None,
            offset_state: crate::OffsetState::Common,
            sub_media_type: Some(crate::SubMediaType::VideoTimelapse),
            iso: None,
            hdr_mode: None,
            hdr_process_type: None,
            mctf_process_type: None,
            local_time: None,
            first_frame_us: Some(1_000_000.0),
            acc_range: 8.0,
            gyro_range: 2000.0,
            imu: None,
            exposures: None,
            exposures_lens1: None,
            frame_times: None,
            attitude,
            rolling_shutter_ms: 0.0,
            gyro_delay_ms: 0.0,
            flicker: None,
            gps: None,
            gps_start_ms: None,
            trim_ms: [0, 0],
            preview: None,
            imu_location: None,
        }
    }

    #[test]
    fn inputs_that_do_not_agree_give_an_error_not_a_panic() {
        let one = Attitude {
            time_us: 1_000_000.0,
            quat: [1.0, 0.0, 0.0, 0.0],
        };
        for attitude in [vec![], vec![one]] {
            assert!(orientation(&bare_trailer(Some(attitude))).is_err());
        }
        let ts = [0.0, 0.001, 0.002];
        assert!(box_gravity_quats(&ts, &[[0.0, 0.0, 1.0]; 2], &[[0.0; 3]; 3]).is_none());
        let trailer = bare_trailer(None);
        let rows = rolling_rotations(
            &trailer,
            &Imu::default(),
            &[IDENTITY; 3],
            &[vec![0.0; 3], vec![0.0; 2]],
            1.0,
            2,
        );
        assert!(rows.is_err());
    }

    #[test]
    fn the_level_of_a_tilted_first_frame_keeps_the_heading_of_the_camera_y_axis() {
        // A camera tilted 33 degrees about one horizontal axis and 10 degrees about the other (as timelapse 027).
        let half = |degrees: f64| (degrees.to_radians() / 2.0).sin_cos();
        let ((s1, c1), (s2, c2)) = (half(33.0), half(10.0));
        let tilt = qmul(&[s1, 0.0, 0.0, c1], &[0.0, s2, 0.0, c2]);
        let quat = [tilt[3], tilt[0], tilt[1], tilt[2]];
        let trailer = Trailer {
            offset: [0.0; 16],
            offset_v6: None,
            window_crop: None,
            offset_state: crate::OffsetState::Common,
            sub_media_type: Some(crate::SubMediaType::VideoTimelapse),
            iso: None,
            hdr_mode: None,
            hdr_process_type: None,
            mctf_process_type: None,
            local_time: None,
            first_frame_us: Some(1_000_000.0),
            acc_range: 8.0,
            gyro_range: 2000.0,
            imu: None,
            exposures: None,
            exposures_lens1: None,
            frame_times: None,
            attitude: None,
            rolling_shutter_ms: 0.0,
            gyro_delay_ms: 0.0,
            flicker: None,
            gps: None,
            gps_start_ms: None,
            trim_ms: [0, 0],
            preview: None,
            imu_location: None,
        };
        let samples = [Attitude {
            time_us: 1_000_000.0,
            quat,
        }];
        let levelled = levelled_attitude(&trailer, &samples);
        let first = levelled.sequence.unwrap().quats[0];
        // The heading of the camera y axis does not change (Insta360 Studio). The minimal rotation alone turns it by
        // 3 degrees here.
        let y = qrotate(&qconj(&first), &[0.0, 1.0, 0.0]);
        let heading = y[1].atan2(y[0]).to_degrees();
        assert!((heading - 90.0).abs() < 1e-6, "{heading}");
    }
}
