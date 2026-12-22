//! The camera during the video: keys at some frames, and a smooth movement between them.

use crate::reframe::{View, wrap};

/// Views at frames of the source. Before the first key and after the last one, the camera does not move.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CameraPath {
    /// In the order of the frames, one for each frame.
    keys: Vec<(usize, View)>,
}

/// A camera that does not move.
impl From<View> for CameraPath {
    fn from(view: View) -> Self {
        CameraPath { keys: vec![(0, view)] }
    }
}

impl CameraPath {
    pub fn keys(&self) -> &[(usize, View)] {
        &self.keys
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub fn has(&self, frame: usize) -> bool {
        self.find(frame).is_ok()
    }

    fn find(&self, frame: usize) -> Result<usize, usize> {
        self.keys.binary_search_by_key(&frame, |k| k.0)
    }

    /// Adds a key, or replaces the one at this frame.
    pub fn set(&mut self, frame: usize, view: View) {
        match self.find(frame) {
            Ok(i) => self.keys[i].1 = view,
            Err(i) => self.keys.insert(i, (frame, view)),
        }
    }

    pub fn remove(&mut self, frame: usize) {
        if let Ok(i) = self.find(frame) {
            self.keys.remove(i);
        }
    }

    /// The same projection for all keys: a change of it during the video would bend the picture.
    pub fn set_natural(&mut self, natural: f32) {
        self.keys.iter_mut().for_each(|k| k.1.natural = natural);
    }

    pub fn before(&self, frame: usize) -> Option<usize> {
        self.keys.iter().rev().map(|k| k.0).find(|&f| f < frame)
    }

    pub fn after(&self, frame: usize) -> Option<usize> {
        self.keys.iter().map(|k| k.0).find(|&f| f > frame)
    }

    /// The view at a frame. Exactly the view of a key at its frame.
    pub fn at(&self, frame: usize) -> View {
        let i = match self.find(frame) {
            Ok(i) => return self.keys[i].1,
            Err(i) => i,
        };
        if i == 0 || i == self.keys.len() {
            return self.keys.get(i.saturating_sub(1)).map_or_else(View::default, |k| k.1);
        }
        // Four keys around the frame. At the ends of the path, there is no outer key.
        let near = [i.checked_sub(2), Some(i - 1), Some(i), Some(i + 1)].map(|i| self.keys.get(i?).copied());
        let channel = |get: fn(&View) -> f32, turns: bool| {
            curve(near.map(|k| k.map(|(f, v)| (f as f64, get(&v) as f64))), frame as f64, turns) as f32
        };
        View {
            yaw: channel(|v| v.yaw, true),
            pitch: channel(|v| v.pitch, false),
            roll: channel(|v| v.roll, true),
            // The size of an object changes with the tangent. Its logarithm gives an even zoom.
            fov: 2.0 * channel(|v| (v.fov.to_radians() / 2.0).tan().ln(), false).exp().atan().to_degrees(),
            natural: channel(|v| v.natural, false),
        }
        .normalized()
    }
}

/// A monotone cubic curve between the two middle points: it goes smoothly through each point, never moves past one,
/// and stops at the ends, at turning points and between equal points. An angle that `turns` takes the short way.
fn curve(points: [Option<(f64, f64)>; 4], x: f64, turns: bool) -> f64 {
    let [before, Some(a), Some(b), after] = points else { return 0.0 };
    let step = |a: (f64, f64), b: (f64, f64)| {
        let change = b.1 - a.1;
        (b.0 - a.0, if turns { wrap(change) } else { change })
    };
    let (width, change) = step(a, b);
    // The slope at a point between two steps: the weighted harmonic mean (Fritsch and Butland).
    let slope = |first: Option<(f64, f64)>, second: Option<(f64, f64)>| {
        let (Some((w0, c0)), Some((w1, c1))) = (first, second) else { return 0.0 };
        if c0 * c1 <= 0.0 {
            return 0.0;
        }
        let (p, q) = (2.0 * w1 + w0, w1 + 2.0 * w0);
        (p + q) / (p * w0 / c0 + q * w1 / c1)
    };
    let here = Some((width, change));
    let start = slope(before.map(|p| step(p, a)), here);
    let end = slope(here, after.map(|p| step(b, p)));
    let t = (x - a.0) / width;
    a.1 + change * t * t * (3.0 - 2.0 * t)
        + width * t * (1.0 - t) * (start * (1.0 - t) - end * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn yaw(yaw: f32) -> View {
        View { yaw, ..View::default() }
    }

    fn path(keys: &[(usize, View)]) -> CameraPath {
        let mut path = CameraPath::default();
        keys.iter().for_each(|&(f, v)| path.set(f, v));
        path
    }

    #[test]
    fn goes_through_the_keys_and_holds_at_the_ends() {
        let path = path(&[(200, yaw(50.0)), (100, yaw(10.0)), (260, yaw(20.0))]);
        assert_eq!([0, 100, 200, 260, 999].map(|f| path.at(f).yaw), [10.0, 10.0, 50.0, 20.0, 20.0]);
        assert!((path.at(150).yaw - 30.0).abs() < 0.01, "the middle of a move that stops at both ends");
        assert_eq!((path.before(200), path.after(200), path.after(260)), (Some(100), Some(260), None));
        assert_eq!(CameraPath::default().at(5), View::default());
        assert_eq!(CameraPath::from(yaw(7.0)).at(500), yaw(7.0));
    }

    #[test]
    fn moves_smoothly_and_never_past_a_key() {
        let path = path(&[(0, yaw(0.0)), (50, yaw(5.0)), (100, yaw(60.0)), (130, yaw(60.0)), (200, yaw(90.0))]);
        let all: Vec<f32> = (0..=200).map(|f| path.at(f).yaw).collect();
        let speeds: Vec<f32> = all.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(speeds.iter().all(|&s| s >= -1e-4), "never back");
        assert!(speeds.windows(2).all(|w| (w[1] - w[0]).abs() < 0.2), "no jump of the speed");
        assert!(speeds[0] < 0.02 && speeds[199] < 0.1, "a gentle start and end");
        assert!(speeds[50] > 0.1, "no stop at a key in the middle of a move");
        assert!(all[100..=130].iter().all(|&y| (y - 60.0).abs() < 1e-4), "holds between equal keys");
    }

    #[test]
    fn turns_the_short_way() {
        let path = path(&[(0, yaw(170.0)), (10, yaw(-170.0))]);
        assert!((path.at(5).yaw.abs() - 180.0).abs() < 0.01);
        assert!(path.at(3).yaw > 170.0 && path.at(7).yaw < -170.0);
    }

    #[test]
    fn zooms_evenly() {
        let path = path(&[(0, View { fov: 30.0, ..View::default() }), (10, View { fov: 120.0, ..View::default() })]);
        let tan = |fov: f32| (fov.to_radians() / 2.0).tan();
        assert!((tan(path.at(5).fov) - (tan(30.0) * tan(120.0)).sqrt()).abs() < 1e-4);
    }
}
