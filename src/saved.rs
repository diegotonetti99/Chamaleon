//! The keys and the settings of a recording, in a small JSON file next to its first file:
//! `VID_..._001.insv` has `VID_..._001.insv.chamaleon.json`.

use crate::camera::CameraPath;
use crate::media::Encoder;
use crate::reframe::View;
use crate::source::Stabilization;
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::fs::File;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

const VERSION: u64 = 1;

/// `None`: the app decides, as for a recording without this file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Saved {
    /// A stitched 360 video, not a flat one.
    pub panorama: bool,
    /// The camera if there are no keys.
    pub view: Option<View>,
    pub path: CameraPath,
    pub flat_size: Option<(usize, usize)>,
    pub panorama_width: Option<usize>,
    /// The first frame and the frame after the last one. `None` is the whole video, also if it gets more files later.
    pub range: Option<(usize, usize)>,
    pub stabilization: Option<Stabilization>,
    pub seam_flow: Option<bool>,
    pub denoise: Option<bool>,
    pub encoder: Option<Encoder>,
    pub quality: Option<u8>,
}

const MODES: [(Stabilization, &str); 3] =
    [(Stabilization::Lock, "lock"), (Stabilization::Follow, "follow"), (Stabilization::Off, "off")];

pub fn file_for(recording: &Path) -> PathBuf {
    let mut name = recording.as_os_str().to_owned();
    name.push(".chamaleon.json");
    name.into()
}

/// `None` if there is no file.
pub fn load(file: &Path) -> Result<Option<Saved>> {
    let text = match std::fs::read_to_string(file) {
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        text => text?,
    };
    Saved::from_json(&serde_json::from_str(&text)?).map(Some)
}

/// Writes a second file and renames it: a crash leaves the old file or the new one, never a half.
pub fn store(file: &Path, saved: &Saved) -> Result<()> {
    let mut part = file.as_os_str().to_owned();
    part.push(format!(".{}.part", std::process::id()));
    let part = PathBuf::from(part);
    let write = || -> Result<()> {
        let mut out = File::create(&part)?;
        writeln!(out, "{:#}", saved.to_json())?;
        out.sync_all()?;
        Ok(std::fs::rename(&part, file)?)
    };
    write().inspect_err(|_| {
        std::fs::remove_file(&part).ok();
    })
}

fn view_json(view: &View) -> Value {
    // The shortest digits that give the same f32, not the long ones of its f64.
    let number = |v: f32| v.to_string().parse::<f64>().unwrap_or(0.0);
    json!({"yaw": number(view.yaw), "pitch": number(view.pitch), "roll": number(view.roll), "fov": number(view.fov),
        "natural_edges": number(view.natural)})
}

fn read_view(json: &Value) -> Result<View> {
    let number = |name: &str| {
        let value = json[name].as_f64().map(|v| v as f32).filter(|v| v.is_finite());
        value.with_context(|| format!("a camera without a correct {name}"))
    };
    // The first files do not have it.
    let natural = if json["natural_edges"].is_null() { 0.0 } else { number("natural_edges")? };
    Ok(View { yaw: number("yaw")?, pitch: number("pitch")?, roll: number("roll")?, fov: number("fov")?, natural }.normalized())
}

fn whole(json: &Value) -> Option<usize> {
    json.as_u64().and_then(|v| v.try_into().ok())
}

fn pair(json: &Value) -> Option<(usize, usize)> {
    Some((whole(&json[0])?, whole(&json[1])?))
}

impl Saved {
    fn to_json(&self) -> Value {
        let keys = self.path.keys().iter().map(|(frame, view)| {
            let mut key = view_json(view);
            key["frame"] = json!(frame);
            key
        });
        json!({
            "version": VERSION,
            "output": if self.panorama { "360" } else { "flat" },
            "camera": self.view.as_ref().map(view_json),
            "keys": keys.collect::<Vec<_>>(),
            "flat_size": self.flat_size.map(|(w, h)| [w, h]),
            "360_width": self.panorama_width,
            "range": self.range.map(|(first, end)| [first, end]),
            "stabilization": self.stabilization.and_then(|m| MODES.iter().find(|x| x.0 == m)).map(|x| x.1),
            "align_seam": self.seam_flow,
            "reduce_noise": self.denoise,
            "encoder": self.encoder.map(Encoder::name),
            "quality": self.quality,
        })
    }

    /// An error for wrong keys, as they are work that a later save would destroy. Other wrong values are ignored.
    fn from_json(json: &Value) -> Result<Self> {
        match json["version"].as_u64() {
            Some(VERSION) => {}
            Some(version) if version > VERSION => bail!("it is from a newer Chamaleon"),
            _ => bail!("it is not a Chamaleon file"),
        }
        let mut path = CameraPath::default();
        for key in json["keys"].as_array().context("it has no list of keys")? {
            path.set(whole(&key["frame"]).context("a key without a frame")?, read_view(key)?);
        }
        let camera = &json["camera"];
        Ok(Saved {
            panorama: json["output"] == "360",
            view: (!camera.is_null()).then(|| read_view(camera)).transpose()?,
            path,
            flat_size: pair(&json["flat_size"]),
            panorama_width: whole(&json["360_width"]),
            range: pair(&json["range"]),
            stabilization: MODES.iter().find(|x| json["stabilization"] == x.1).map(|x| x.0),
            seam_flow: json["align_seam"].as_bool(),
            denoise: json["reduce_noise"].as_bool(),
            encoder: Encoder::ALL.into_iter().find(|e| json["encoder"] == e.name()),
            quality: json["quality"].as_u64().and_then(|v| v.try_into().ok()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_gives_the_same_settings_back() {
        let folder = std::env::temp_dir().join(format!("chamaleon saved {}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let file = file_for(&folder.join("a.insv"));
        assert!(file.ends_with("a.insv.chamaleon.json"));
        assert_eq!(load(&file).unwrap(), None);
        let view = View { yaw: -33.3, pitch: 0.1, roll: 1.0 / 3.0, fov: 75.7, natural: 0.35 };
        let mut path = CameraPath::default();
        path.set(100_000, View { yaw: 12.345_678, ..view });
        path.set(7, view);
        let all = Saved {
            panorama: true,
            view: None,
            path,
            flat_size: Some((1080, 1920)),
            panorama_width: Some(3840),
            range: Some((5, 9)),
            stabilization: Some(Stabilization::Off),
            seam_flow: Some(false),
            denoise: Some(true),
            encoder: Some(Encoder::X265),
            quality: Some(18),
        };
        for saved in [all, Saved { view: Some(view), ..Saved::default() }] {
            store(&file, &saved).unwrap();
            assert_eq!(load(&file).unwrap(), Some(saved));
        }
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 1);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn refuses_files_that_a_save_would_damage() {
        let key = json!({"frame": 1, "yaw": 0, "pitch": 0, "roll": 0});
        for wrong in [json!({}), json!({"version": 2, "keys": []}), json!({"version": 1, "keys": [key]})] {
            assert!(Saved::from_json(&wrong).is_err(), "{wrong}");
        }
        let odd = json!({"version": 1, "keys": [], "encoder": "x", "quality": 900, "range": [1]});
        assert_eq!(Saved::from_json(&odd).unwrap(), Saved::default());
    }
}
