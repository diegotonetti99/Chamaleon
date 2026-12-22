//! The GPS track of a recording (trailer record 0x700) as a GPX file, as the "Export GPX file" option of Insta360
//! Studio.

use std::fmt::Write;

use crate::trailer::GpsFix;

/// The track points of a GPX file, as Insta360 Studio. An entry before `start_ms` (UTC, ms; see
/// [`crate::Trailer::gps_start_ms`]) or not later than the entry before it (time and ms) is not used. With `smooth`, a
/// Kalman filter smooths the positions as Studio. The GPX file has the first point of each second: the camera writes
/// approximately 10 entries each second.
pub fn gps_track(fixes: &[GpsFix], start_ms: Option<u64>, smooth: bool) -> Vec<GpsFix> {
    let key = |f: &GpsFix| f.time_s * 1000 + u64::from(f.ms);
    let mut track: Vec<GpsFix> = Vec::new();
    // The camera repeats an old fix at the start of a recording. Studio does not use a fix before the start time.
    for f in fixes
        .iter()
        .filter(|f| start_ms.is_none_or(|start| key(f) >= start))
    {
        if track.last().is_none_or(|t| key(f) > key(t)) {
            track.push(*f);
        }
    }
    if smooth && !track.is_empty() {
        let mut filters =
            [track[0].latitude, track[0].longitude, track[0].altitude_m].map(Kalman::new);
        for t in &mut track[1..] {
            for (f, v) in
                filters
                    .iter_mut()
                    .zip([&mut t.latitude, &mut t.longitude, &mut t.altitude_m])
            {
                *v = f.next(*v);
            }
        }
    }
    track.dedup_by_key(|t| t.time_s);
    track
}

/// The GPS filter of Insta360 Studio (`DashboardMetaDataGroup`): a constant-velocity Kalman filter for each value
/// (latitude, longitude and altitude). Studio uses a time step of 0.1 s, but the points are 1 s apart; thus the
/// filter smooths the track. The operations are in the order of Studio, so that the values are the same.
struct Kalman {
    x: [f64; 2],
    p: [[f64; 2]; 2],
}

const KALMAN_DT: f64 = 0.1;
/// The acceleration noise (approximately 4 m in degrees).
const KALMAN_Q: f64 = 3.596313778377164e-05;
/// The measurement noise (approximately 1 m in degrees).
const KALMAN_R: f64 = 8.99078444594291e-06;

impl Kalman {
    /// `G G^T` of the acceleration input `G = [dt^2 / 2, dt]`.
    const GG: [[f64; 2]; 2] = {
        let dt2 = KALMAN_DT * KALMAN_DT;
        let g01 = dt2 * KALMAN_DT * 0.5;
        [[dt2 * dt2 * 0.25, g01], [g01, dt2]]
    };

    fn new(first: f64) -> Self {
        let r2 = KALMAN_R * KALMAN_R;
        let gg = Self::GG;
        Self {
            x: [first, 0.0],
            p: [
                [r2 * gg[0][0], r2 * gg[0][1]],
                [r2 * gg[1][0], r2 * gg[1][1]],
            ],
        }
    }

    /// Update with the measurement `z`, then predict one step. Gives the predicted value.
    fn next(&mut self, z: f64) -> f64 {
        let (x, p) = (&mut self.x, &mut self.p);
        // Update.
        let (p00, p01) = (p[0][0], p[0][1]);
        let y = z - x[0];
        let inv = 1.0 / (KALMAN_R * KALMAN_R + p00);
        let (k0, k1) = (p00 * inv, p[1][0] * inv);
        x[1] += k1 * y;
        x[0] += k0 * y;
        p[0][0] = p00 - p00 * k0;
        p[1][0] -= p00 * k1;
        p[0][1] = p01 - p01 * k0;
        p[1][1] -= p01 * k1;
        // Predict, with no control input.
        let q2 = KALMAN_Q * KALMAN_Q;
        let gg = Self::GG;
        let (x1, p11, p10) = (x[1], p[1][1], p[1][0]);
        let d4 = p11 * KALMAN_DT;
        let d3 = d4 + p[0][1];
        x[0] += KALMAN_DT * x1;
        p[1][1] = p11 + gg[1][1] * q2;
        p[0][1] = d3 + gg[0][1] * q2;
        p[1][0] = p10 + d4 + gg[1][0] * q2;
        p[0][0] = (p10 + d3) * KALMAN_DT + p[0][0] + gg[0][0] * q2;
        x[0]
    }
}

/// A GPX 1.1 file with one track segment of the points. The file has no creation time, thus the same points give
/// the same file.
pub fn gpx(track: &[GpsFix]) -> String {
    let mut s = String::from(concat!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
        "<gpx creator=\"insta360-stitch\" version=\"1.1\" xmlns=\"http://www.topografix.com/GPX/1/1\">\n",
    ));
    if !track.is_empty() {
        let lat = || track.iter().map(|t| t.latitude);
        let lon = || track.iter().map(|t| t.longitude);
        let _ = writeln!(
            s,
            "  <metadata>\n    <bounds maxlat=\"{}\" maxlon=\"{}\" minlat=\"{}\" minlon=\"{}\"/>\n  </metadata>",
            g17(lat().fold(f64::MIN, f64::max)),
            g17(lon().fold(f64::MIN, f64::max)),
            g17(lat().fold(f64::MAX, f64::min)),
            g17(lon().fold(f64::MAX, f64::min)),
        );
    }
    s.push_str("  <trk>\n    <name>GPS track</name>\n    <trkseg>\n");
    for t in track {
        let _ = writeln!(
            s,
            "      <trkpt lat=\"{}\" lon=\"{}\">\n        <ele>{}</ele>\n        <time>{}</time>\n      </trkpt>",
            g17(t.latitude),
            g17(t.longitude),
            // 3 decimals without the zeros at the end, as Studio
            format!("{:.3}", t.altitude_m).trim_end_matches('0').trim_end_matches('.'),
            utc(t.time_s)
        );
    }
    s.push_str("    </trkseg>\n  </trk>\n</gpx>\n");
    s
}

/// The value with 17 significant digits and without the zeros at the end (C `%.17g`), as Studio writes the degrees.
/// Only for values from 1e-4 to 1e17: the degrees of a position.
fn g17(v: f64) -> String {
    let e = format!("{:.16e}", v.abs());
    let (mantissa, exp) = e.split_once('e').expect("exponent format");
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    // The number of digits before the decimal point.
    let point = exp.parse::<i32>().expect("exponent") + 1;
    let mut s = if point <= 0 {
        format!("0.{}{digits}", "0".repeat(point.unsigned_abs() as usize))
    } else {
        let (int, frac) = digits.split_at(point as usize);
        format!("{int}.{frac}")
    };
    s = s.trim_end_matches('0').trim_end_matches('.').to_string();
    if v.is_sign_negative() && v != 0.0 {
        s.insert(0, '-');
    }
    s
}

/// The UTC time `YYYY-MM-DDTHH:MM:SSZ` of a Unix time (H. Hinnant, `civil_from_days`).
fn utc(time_s: u64) -> String {
    let (days, s) = ((time_s / 86_400) as i64, time_s % 86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        s / 3600,
        s / 60 % 60,
        s % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fix(time_s: u64, ms: u16, latitude: f64, longitude: f64, altitude_m: f64) -> GpsFix {
        GpsFix {
            time_s,
            ms,
            latitude,
            longitude,
            altitude_m,
        }
    }

    #[test]
    fn the_raw_track_has_the_first_fix_of_each_second() {
        // The camera writes approximately 10 entries each second, mostly with the same time. An entry that is not
        // later than the entry before it is not used. The GPX file has the first point of each second.
        let fixes = [
            fix(100, 0, 1.0, 2.0, 3.0),
            fix(100, 0, 1.5, 2.5, 3.5),
            fix(100, 999, 1.7, 2.7, 3.7),
            fix(99, 999, 9.0, 9.0, 9.0),
            fix(101, 999, 4.0, 5.0, 6.0),
            fix(103, 0, 7.0, 8.0, 9.0),
        ];
        let track = gps_track(&fixes, None, false);
        assert_eq!(track, vec![fixes[0], fixes[4], fixes[5]]);
    }

    #[test]
    fn a_fix_before_the_start_of_the_recording_is_not_used() {
        // As Studio: the old fix at 100.500 s is before the start (100.600 s), thus the track starts at 101.
        let fixes = [
            fix(100, 500, 1.0, 2.0, 3.0),
            fix(100, 500, 1.0, 2.0, 3.0),
            fix(101, 0, 4.0, 5.0, 6.0),
        ];
        assert_eq!(gps_track(&fixes, Some(100_600), false), vec![fixes[2]]);
        // A recording without a later fix has no track point.
        assert!(gps_track(&fixes[..2], Some(100_600), true).is_empty());
        // A fix at or after the start is used.
        assert_eq!(
            gps_track(&fixes, Some(100_500), false),
            vec![fixes[0], fixes[2]]
        );
    }

    #[test]
    fn the_smoothed_track_has_the_kalman_filter_of_studio() {
        // The values come from an independent model of the Studio filter (numpy), with made-up positions.
        let fixes = [
            fix(100, 999, 10.0, 20.0, 100.0),
            fix(101, 999, 10.00002, 20.00001, 101.0),
            fix(102, 999, 10.00005, 19.99998, 103.5),
            fix(103, 999, 10.00004, 19.99995, 102.0),
        ];
        let want = [
            fixes[0],
            fix(
                101,
                999,
                10.000000001499963,
                20.00000000074998,
                100.00007499812504,
            ),
            fix(
                102,
                999,
                10.000000081197921,
                19.99999996976865,
                100.00563390290677,
            ),
            fix(
                103,
                999,
                10.00000045036897,
                19.999999549829383,
                100.0250292128708,
            ),
        ];
        assert_eq!(gps_track(&fixes, None, true), want);
    }

    #[test]
    fn the_gpx_file_has_a_track_point_for_each_fix() {
        let track = [
            fix(1_764_578_483, 0, 12.5, -3.25, 101.5),
            fix(951_782_400, 0, 0.1, 45.0, -2.0004),
        ];
        let want = r#"<?xml version="1.0" encoding="UTF-8"?>
<gpx creator="insta360-stitch" version="1.1" xmlns="http://www.topografix.com/GPX/1/1">
  <metadata>
    <bounds maxlat="12.5" maxlon="45" minlat="0.10000000000000001" minlon="-3.25"/>
  </metadata>
  <trk>
    <name>GPS track</name>
    <trkseg>
      <trkpt lat="12.5" lon="-3.25">
        <ele>101.5</ele>
        <time>2025-12-01T08:41:23Z</time>
      </trkpt>
      <trkpt lat="0.10000000000000001" lon="45">
        <ele>-2</ele>
        <time>2000-02-29T00:00:00Z</time>
      </trkpt>
    </trkseg>
  </trk>
</gpx>
"#;
        assert_eq!(gpx(&track), want);
    }
}
