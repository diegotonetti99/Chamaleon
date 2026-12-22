//! The window.

use crate::audio::Volume;
use crate::camera::CameraPath;
use crate::export::{Output, Progress, Settings, export};
use crate::media::Encoder;
use crate::preview::Preview;
use crate::reframe::{MAX_FOV, MIN_FOV, View};
use crate::render::{Renderer, Scene};
use crate::saved::{self, Saved};
use crate::source::{Source, Stabilization};
use anyhow::{Context, Result, anyhow};
use eframe::egui::{self, Align2, Color32, FontId, Key, Rect, Sense, Stroke, Vec2};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::time::{Duration, Instant};

const FLAT_SIZES: [(usize, usize); 5] = [(1920, 1080), (2560, 1440), (3840, 2160), (1080, 1920), (1080, 1080)];
const ACCENT: Color32 = Color32::from_rgb(90, 200, 140);
const KEY: Color32 = Color32::from_rgb(245, 190, 70);

pub fn run(file: Option<PathBuf>) -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Chamaleon")
            .with_app_id("chamaleon")
            .with_inner_size([1280.0, 760.0])
            .with_min_inner_size([860.0, 560.0]),
        ..Default::default()
    };
    eframe::run_native(
        "chamaleon",
        options,
        Box::new(|cc| {
            cc.egui_ctx.set_theme(egui::Theme::Dark);
            let gl = cc.gl.as_ref().context("no OpenGL")?;
            let mut app = App::new(&cc.egui_ctx, Renderer::new(gl)?);
            if let Some(file) = file {
                app.open(file);
            }
            Ok(Box::new(app))
        }),
    )
    .map_err(|e| anyhow!("cannot open the window: {e}"))
}

/// Work on a different thread. The window gets a repaint when it is complete.
struct Task<T>(Receiver<T>);

impl<T: Send + 'static> Task<T> {
    fn start(ctx: &egui::Context, work: impl FnOnce() -> T + Send + 'static) -> Self {
        let (tx, rx) = channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            tx.send(work()).ok();
            ctx.request_repaint();
        });
        Task(rx)
    }
}

/// Takes the result out of `task` when there is one. `Some(None)`: the thread stopped without a result.
fn finished<T>(task: &mut Option<Task<T>>) -> Option<Option<T>> {
    let result = match task.as_ref()?.0.try_recv() {
        Ok(value) => Some(value),
        Err(TryRecvError::Empty) => return None,
        Err(TryRecvError::Disconnected) => None,
    };
    *task = None;
    Some(result)
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Flat,
    Panorama,
}

struct Project {
    source: Arc<Source>,
    preview: Preview,
    mode: Stabilization,
    playhead: usize,
    /// The first frame and the frame after the last one.
    range: (usize, usize),
    /// The file with the keys and the settings. `None` if it exists but cannot be read: then it stays as it is.
    file: Option<PathBuf>,
    /// The settings in the file, or the ones at the start if there is no file.
    stored: Saved,
    /// The newest settings, and the time of their last change.
    current: (Saved, Instant),
    storing: Option<Task<Result<()>>>,
}

/// The settings are saved when they did not change for this time.
const SAVE_AFTER: Duration = Duration::from_secs(1);

struct Export {
    task: Option<Task<Result<bool>>>,
    progress: Arc<Progress>,
    output: PathBuf,
    count: usize,
    started: Instant,
}

struct App {
    ctx: egui::Context,
    project: Option<Project>,
    loading: Option<Task<Result<(Source, Stabilization)>>>,
    picking: Option<Task<Option<PathBuf>>>,
    saving: Option<Task<Option<PathBuf>>>,
    export: Option<Export>,
    encoders: Vec<Encoder>,
    testing: Option<Task<Vec<Encoder>>>,
    message: Option<(bool, String)>,
    kind: Kind,
    /// The camera at the playhead.
    view: View,
    /// Empty: the camera does not move, and `view` is for the whole video.
    path: CameraPath,
    flat_size: (usize, usize),
    panorama_width: usize,
    encoder: Encoder,
    /// The encoder that the user chose. It can be missing on this computer.
    chosen_encoder: Option<Encoder>,
    quality: u8,
    denoise: bool,
    seam_flow: bool,
    renderer: Arc<Mutex<Renderer>>,
    volume: f32,
    muted: bool,
    /// The volume that the sound thread reads: 0 when muted.
    output_volume: Volume,
}

impl App {
    fn new(ctx: &egui::Context, renderer: Renderer) -> Self {
        App {
            ctx: ctx.clone(),
            project: None,
            loading: None,
            picking: None,
            saving: None,
            export: None,
            encoders: Vec::new(),
            testing: Some(Task::start(ctx, Encoder::available)),
            message: None,
            kind: Kind::Flat,
            view: View::default(),
            path: CameraPath::default(),
            flat_size: FLAT_SIZES[0],
            panorama_width: 0,
            encoder: Encoder::X264,
            chosen_encoder: None,
            quality: 22,
            denoise: false,
            seam_flow: true,
            renderer: Arc::new(Mutex::new(renderer)),
            volume: 0.8,
            muted: false,
            output_volume: Volume::new(0.8),
        }
    }

    fn open(&mut self, path: PathBuf) {
        self.message = None;
        self.loading = Some(Task::start(&self.ctx, move || {
            let source = Source::open(&path, true)?;
            let mode = match &source.insv {
                // Without usable motion data, only `Off` works.
                Some(insv) if insv.rotations(&source.probe, insv.default_mode).is_ok() => insv.default_mode,
                _ => Stabilization::Off,
            };
            Ok((source, mode))
        }));
    }

    fn output_size(&self) -> (usize, usize) {
        match self.kind {
            Kind::Flat => self.flat_size,
            Kind::Panorama => (self.panorama_width, self.panorama_width / 2),
        }
    }

    fn poll(&mut self) {
        if let Some(encoders) = finished(&mut self.testing) {
            self.encoders = encoders.unwrap_or_default();
            self.select_encoder();
            if self.encoders.is_empty() {
                self.message = Some((true, "ffmpeg has no usable encoder. Install a full build of ffmpeg.".into()));
            }
        }
        if let Some(Some(Some(path))) = finished(&mut self.picking) {
            self.open(path);
        }
        match finished(&mut self.loading) {
            Some(Some(Ok((source, mode)))) => {
                // Before the load: it can be the same recording.
                self.save_now();
                let source = Arc::new(source);
                let ctx = self.ctx.clone();
                self.panorama_width = source.native_width();
                if source.insv.is_none() {
                    self.kind = Kind::Flat;
                }
                self.view = View { fov: self.view.fov, natural: self.view.natural, ..View::default() };
                self.path = CameraPath::default();
                let chosen = source.chosen;
                self.message = source.note.clone().map(|note| (false, note));
                let file = saved::file_for(&source.parts[0].path);
                let (file, loaded) = match saved::load(&file) {
                    Ok(loaded) => (Some(file), loaded),
                    Err(error) => {
                        let name = file.file_name().unwrap_or_default().to_string_lossy();
                        let text = format!(
                            "The saved keys and settings cannot be read, and changes will not be saved. \
                             Move {name} away to start again: {error:#}"
                        );
                        self.message = Some((true, text));
                        (None, None)
                    }
                };
                let mut range = (0, source.probe.frames);
                let mut mode = mode;
                if let Some(loaded) = loaded {
                    self.apply(&loaded, &source);
                    if let Some((first, end)) = loaded.range {
                        let end = end.min(source.probe.frames);
                        if first < end {
                            range = (first, end);
                        }
                    }
                    // `Off` here: the recording has no usable motion data.
                    if mode != Stabilization::Off {
                        mode = loaded.stabilization.unwrap_or(mode);
                    }
                }
                let mut project = Project {
                    preview: Preview::start(source.clone(), mode, self.output_volume.clone(), move || ctx.request_repaint()),
                    mode,
                    playhead: 0,
                    range,
                    source,
                    file,
                    stored: Saved::default(),
                    current: (Saved::default(), Instant::now()),
                    storing: None,
                };
                if chosen > 0 {
                    project.seek(chosen);
                }
                self.project = Some(project);
                if let (Some(now), Some(project)) = (self.to_save(), &mut self.project) {
                    project.stored = now.clone();
                    project.current.0 = now;
                }
            }
            Some(Some(Err(error))) => self.message = Some((true, format!("{error:#}"))),
            Some(None) => self.message = Some((true, "The file could not be opened.".into())),
            None => {}
        }
        if let Some(Some(Some(path))) = finished(&mut self.saving) {
            self.start_export(path);
        }
        if let Some(job) = &mut self.export
            && let Some(result) = finished(&mut job.task)
        {
            self.message = Some(match result {
                Some(Ok(true)) => (false, format!("Saved {}", job.output.display())),
                Some(Ok(false)) => (false, "Export cancelled".into()),
                Some(Err(error)) => (true, format!("Export failed: {error:#}")),
                None => (true, "Export failed: the export thread stopped".into()),
            });
            self.export = None;
        }
        if let Some(project) = &mut self.project {
            if let Some(error) = project.preview.take_error() {
                self.message = Some((true, format!("Preview: {error}")));
            }
            if project.preview.is_playing()
                && let Some(frame) = project.preview.frame()
            {
                project.playhead = frame.index;
            }
        }
    }

    /// Uses the encoder that the user chose, or the first one if it does not work here.
    fn select_encoder(&mut self) {
        let chosen = self.chosen_encoder.filter(|e| self.encoders.contains(e));
        if let Some(encoder) = chosen.or(self.encoders.first().copied()) {
            self.encoder = encoder;
        }
    }

    /// Takes the saved settings over, without the ones of the `Project`.
    fn apply(&mut self, saved: &Saved, source: &Source) {
        self.kind = if saved.panorama && source.insv.is_some() { Kind::Panorama } else { Kind::Flat };
        self.path = saved.path.clone();
        self.view = saved.view.unwrap_or(self.view);
        if let Some(size) = saved.flat_size.filter(|s| FLAT_SIZES.contains(s)) {
            self.flat_size = size;
        }
        if let Some(width) = saved.panorama_width.filter(|w| *w >= 128) {
            self.panorama_width = source.fit_width(width);
        }
        self.seam_flow = saved.seam_flow.unwrap_or(self.seam_flow);
        self.denoise = saved.denoise.unwrap_or(self.denoise);
        self.quality = saved.quality.map_or(self.quality, |q| q.clamp(14, 34));
        self.chosen_encoder = saved.encoder;
        self.select_encoder();
    }

    fn to_save(&self) -> Option<Saved> {
        let project = self.project.as_ref()?;
        let source = &project.source;
        Some(Saved {
            panorama: self.kind == Kind::Panorama,
            // With keys, the view only follows the playhead.
            view: self.path.is_empty().then_some(self.view),
            path: self.path.clone(),
            flat_size: Some(self.flat_size),
            panorama_width: Some(self.panorama_width).filter(|w| *w != source.native_width()),
            range: Some(project.range).filter(|r| *r != (0, source.probe.frames)),
            stabilization: Some(project.mode),
            seam_flow: Some(self.seam_flow),
            denoise: Some(self.denoise),
            encoder: self.chosen_encoder,
            quality: Some(self.quality),
        })
    }

    /// Saves the settings on a different thread when the user made a change and then stopped.
    fn autosave(&mut self) {
        let Some(now) = self.to_save() else { return };
        let Some(project) = &mut self.project else { return };
        if let Some(result) = finished(&mut project.storing)
            && let Err(error) = result.unwrap_or_else(|| Err(anyhow!("the thread stopped")))
        {
            // The next change tries again.
            self.message = Some((true, format!("The keys and settings could not be saved: {error:#}")));
        }
        if now != project.current.0 {
            project.current = (now, Instant::now());
        }
        let Some(file) = project.file.clone().filter(|_| project.current.0 != project.stored) else { return };
        let age = project.current.1.elapsed();
        if age < SAVE_AFTER {
            self.ctx.request_repaint_after(SAVE_AFTER - age);
        } else if project.storing.is_none() {
            let settings = project.current.0.clone();
            project.stored = settings.clone();
            project.storing = Some(Task::start(&self.ctx, move || saved::store(&file, &settings)));
        }
    }

    /// Saves changes that are not in the file yet, and waits for it.
    fn save_now(&mut self) {
        let Some(now) = self.to_save() else { return };
        let Some(project) = &mut self.project else { return };
        let failed = project.storing.take().is_some_and(|task| !matches!(task.0.recv(), Ok(Ok(()))));
        if let Some(file) = &project.file
            && (failed || now != project.stored)
        {
            if let Err(error) = saved::store(file, &now) {
                eprintln!("chamaleon: the keys and settings could not be saved: {error:#}");
            }
            project.stored = now;
        }
    }

    fn pick_input(&mut self) {
        let ctx = self.ctx.clone();
        self.picking = Some(Task::start(&ctx, || {
            rfd::FileDialog::new()
                .add_filter("360 video", &["insv", "INSV", "mp4", "MP4", "mov", "MOV", "mkv"])
                .pick_file()
        }));
    }

    fn pick_output(&mut self) {
        let Some(project) = &self.project else { return };
        let path = &project.source.parts[0].path;
        let suffix = if self.kind == Kind::Flat { "flat" } else { "360" };
        let name = format!("{}_{suffix}.mp4", path.file_stem().unwrap_or_default().to_string_lossy());
        let folder = path.parent().unwrap_or(Path::new("/")).to_path_buf();
        let ctx = self.ctx.clone();
        self.saving = Some(Task::start(&ctx, move || {
            rfd::FileDialog::new().add_filter("MP4", &["mp4"]).set_directory(folder).set_file_name(name).save_file()
        }));
    }

    fn start_export(&mut self, output: PathBuf) {
        let Some(project) = &self.project else { return };
        // The dialog does not always add the extension. A name that changes here was not confirmed for a replace.
        let named = output.extension().is_some();
        let output = if named { output } else { output.with_extension("mp4") };
        if !named && output.exists() {
            self.message = Some((true, format!("{} exists. Choose a different name.", output.display())));
            return;
        }
        // Playback and export would compete for the decoder.
        if project.preview.is_playing() {
            project.preview.seek(project.playhead);
        }
        let settings = Settings {
            output: match self.kind {
                Kind::Flat => {
                    let (width, height) = self.flat_size;
                    let camera = if self.path.is_empty() { self.view.into() } else { self.path.clone() };
                    Output::Flat { width, height, camera }
                }
                Kind::Panorama => Output::Panorama { width: self.panorama_width },
            },
            first: project.range.0,
            count: project.range.1 - project.range.0,
            stabilization: project.mode,
            seam_flow: self.seam_flow,
            denoise: self.denoise,
            encoder: self.encoder,
            quality: self.quality,
        };
        let progress = Arc::new(Progress::default());
        let (source, shared, path) = (project.source.clone(), progress.clone(), output.clone());
        self.message = None;
        self.export = Some(Export {
            count: settings.count,
            task: Some(Task::start(&self.ctx, move || export(&source, &settings, &path, &shared))),
            progress,
            output,
            started: Instant::now(),
        });
    }

    /// Moves the camera to its place on the path.
    fn follow_path(&mut self) {
        if let Some(project) = &self.project
            && !self.path.is_empty()
        {
            self.view = self.path.at(project.playhead);
        }
    }

    /// Call it after a change of the view by the user. With keys, the change is a key at the playhead.
    fn view_changed(&mut self) {
        let Some(project) = &mut self.project else { return };
        if !self.path.is_empty() {
            // Or each frame that goes by would get a key.
            if project.preview.is_playing() {
                project.preview.seek(project.playhead);
            }
            self.path.set(project.playhead, self.view);
        }
    }

    fn toggle_key(&mut self) {
        let Some(project) = &self.project else { return };
        if self.path.has(project.playhead) {
            self.path.remove(project.playhead);
        } else {
            self.path.set(project.playhead, self.view);
        }
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        if self.kind == Kind::Flat && ctx.input(|i| i.key_pressed(Key::K)) {
            self.toggle_key();
        }
        let Some(project) = &mut self.project else { return };
        if ctx.input(|i| i.key_pressed(Key::M)) {
            self.muted ^= true;
            self.output_volume.set(if self.muted { 0.0 } else { self.volume });
        }
        let (space, left, right, start, end, shift) = ctx.input(|i| {
            (
                i.key_pressed(Key::Space),
                i.key_pressed(Key::ArrowLeft),
                i.key_pressed(Key::ArrowRight),
                i.key_pressed(Key::I),
                i.key_pressed(Key::O),
                i.modifiers.shift,
            )
        });
        if space {
            project.toggle_play();
        }
        let step = if shift { project.source.probe.fps.round() as usize } else { 1 };
        if left {
            project.seek(project.playhead.saturating_sub(step));
        }
        if right {
            project.seek(project.playhead + step);
        }
        if start {
            project.set_start();
        }
        if end {
            project.set_end();
        }
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let busy = self.loading.is_some() || self.picking.is_some() || self.export.is_some();
            if ui.add_enabled(!busy, egui::Button::new("Open…")).clicked() {
                self.pick_input();
            }
            if self.loading.is_some() {
                ui.spinner();
                ui.label("Reading the recording…");
            } else if let Some(project) = &self.project {
                let probe = &project.source.probe;
                let parts = &project.source.parts;
                let name = |i: usize| parts[i].path.file_name().unwrap_or_default().to_string_lossy();
                let label = ui.strong(name(0));
                if parts.len() > 1 {
                    let names: Vec<_> = (0..parts.len()).map(name).collect();
                    label.on_hover_text(names.join("\n"));
                    let more = parts.len() - 1;
                    ui.strong(format!("+ {more} more file{}", if more == 1 { "" } else { "s" }))
                        .on_hover_text(names.join("\n"));
                }
                let kind = if project.source.insv.is_some() { "dual fisheye" } else { "equirectangular" };
                let decoder = if project.source.hardware_decode { "GPU" } else { "CPU" };
                ui.weak(format!(
                    "{} x {} {kind}, {:.2} fps, {}, {decoder} decoding",
                    probe.width,
                    probe.height,
                    probe.fps,
                    clock(probe.seconds(probe.frames))
                ));
            }
        });
    }

    fn settings(&mut self, ui: &mut egui::Ui) {
        let Some(project) = &mut self.project else { return };
        let is_insv = project.source.insv.is_some();
        ui.add_space(6.0);
        ui.heading("Output");
        if is_insv {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.kind, Kind::Flat, "Flat video");
                ui.selectable_value(&mut self.kind, Kind::Panorama, "360 video");
            });
        }
        ui.add_space(4.0);
        egui::Grid::new("output").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label("Size");
            match self.kind {
                Kind::Flat => {
                    let name = |(w, h): (usize, usize)| format!("{w} x {h}");
                    egui::ComboBox::from_id_salt("size").selected_text(name(self.flat_size)).show_ui(ui, |ui| {
                        for size in FLAT_SIZES {
                            ui.selectable_value(&mut self.flat_size, size, name(size));
                        }
                    });
                }
                Kind::Panorama => {
                    let name = |w: usize| format!("{w} x {}", w / 2);
                    let native = project.source.native_width();
                    egui::ComboBox::from_id_salt("size").selected_text(name(self.panorama_width)).show_ui(
                        ui,
                        |ui| {
                            ui.selectable_value(&mut self.panorama_width, native, format!("{} (full)", name(native)));
                            for width in [5760, 3840, 1920].into_iter().filter(|w| *w < native) {
                                ui.selectable_value(&mut self.panorama_width, width, name(width));
                            }
                        },
                    );
                }
            }
            ui.end_row();
        });

        if self.kind == Kind::Flat {
            ui.add_space(10.0);
            ui.heading("Camera");
            let before = self.view;
            let view = &mut self.view;
            egui::Grid::new("camera").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                let mut row = |name: &str, value: &mut f32, range: std::ops::RangeInclusive<f32>| {
                    ui.label(name);
                    // The slider writes a rounded value back, also when nobody moves it. That is not a change.
                    let shown = (*value * 10.0).round() / 10.0;
                    let mut moved = shown;
                    ui.add(egui::Slider::new(&mut moved, range).suffix("°").fixed_decimals(1));
                    if moved != shown {
                        *value = moved;
                    }
                    ui.end_row();
                };
                row("FOV", &mut view.fov, MIN_FOV..=MAX_FOV);
                row("Yaw", &mut view.yaw, -180.0..=180.0);
                row("Pitch", &mut view.pitch, -90.0..=90.0);
                row("Roll", &mut view.roll, -180.0..=180.0);
            });
            ui.horizontal(|ui| {
                if ui.button("Reset").clicked() {
                    *view = View { natural: view.natural, ..View::default() };
                }
                let aspect = self.flat_size.0 as f32 / self.flat_size.1 as f32;
                ui.weak(format!("vertical FOV {:.0}°", view.vertical_fov(aspect)));
            });
            ui.weak("Drag the picture to look around, scroll to zoom.");
            if self.view != before {
                self.view_changed();
            }
            ui.horizontal(|ui| {
                ui.label("Natural edges");
                let shown = (self.view.natural * 100.0).round();
                let mut moved = shown;
                ui.add(egui::Slider::new(&mut moved, 0.0..=100.0).suffix("%").fixed_decimals(0)).on_hover_text(
                    "For a wide FOV: people at the sides keep their shape and more detail. Level lines above and \
                     below the middle become curves, and the picture shows less at the top and the bottom. \
                     For the whole video, also with keys",
                );
                if moved != shown {
                    self.view.natural = moved / 100.0;
                    self.path.set_natural(self.view.natural);
                }
            });
            self.keys(ui);
        }
        let Some(project) = &mut self.project else { return };

        if is_insv {
            ui.add_space(10.0);
            ui.heading("Stitching");
            let before = project.mode;
            for (mode, name, hint) in [
                (Stabilization::Lock, "Locked direction", "Level horizon, the view keeps its direction in the world"),
                (Stabilization::Follow, "Follow the camera", "Level horizon, the view turns with the camera"),
                (Stabilization::Off, "Fixed camera", "No motion correction. For a tripod: the view cannot drift"),
            ] {
                ui.radio_value(&mut project.mode, mode, name).on_hover_text(hint);
            }
            if project.mode != before {
                project.preview.set_stabilization(project.mode);
            }
            ui.checkbox(&mut self.seam_flow, "Align the seam")
                .on_hover_text("Removes double edges of near objects where the two lenses meet. Slower");
            ui.checkbox(&mut self.denoise, "Reduce noise")
                .on_hover_text("For dark scenes. Only in the export, not in the preview. Slower for a 360 video");
        }

        ui.add_space(10.0);
        ui.heading("Encoder");
        let before = self.encoder;
        egui::ComboBox::from_id_salt("encoder").selected_text(self.encoder.label()).show_ui(ui, |ui| {
            for encoder in &self.encoders {
                ui.selectable_value(&mut self.encoder, *encoder, encoder.label());
            }
        });
        if self.encoder != before {
            self.chosen_encoder = Some(self.encoder);
        }
        ui.add(egui::Slider::new(&mut self.quality, 14..=34).text("Quality"))
            .on_hover_text("Lower is better, with a larger file");

        ui.add_space(14.0);
        self.export_controls(ui);
        if let Some((is_error, text)) = &self.message {
            ui.add_space(8.0);
            let colour = if *is_error { ui.visuals().error_fg_color } else { ACCENT };
            ui.add(egui::Label::new(egui::RichText::new(text).color(colour)).wrap());
        }
    }

    fn keys(&mut self, ui: &mut egui::Ui) {
        let Some(project) = &mut self.project else { return };
        ui.add_space(8.0);
        let at = project.playhead;
        let mut toggle = false;
        ui.horizontal(|ui| {
            let name = if self.path.has(at) { "Remove key" } else { "Add key" };
            toggle = ui.button(name).on_hover_text("K. The camera moves from key to key").clicked();
            for (name, frame) in [("Previous", self.path.before(at)), ("Next", self.path.after(at))] {
                if ui.add_enabled(frame.is_some(), egui::Button::new(name)).clicked()
                    && let Some(frame) = frame
                {
                    project.seek(frame);
                }
            }
        });
        if self.path.is_empty() {
            ui.weak("No keys: the camera does not move.");
        } else {
            ui.horizontal(|ui| {
                let count = self.path.keys().len();
                ui.weak(if count == 1 { "1 key".to_string() } else { format!("{count} keys") });
                if ui.button("Remove all").clicked() {
                    self.path = CameraPath::default();
                }
            });
            ui.weak("A change of the camera sets a key at this frame.");
        }
        if toggle {
            self.toggle_key();
        }
    }

    fn export_controls(&mut self, ui: &mut egui::Ui) {
        if let Some(job) = &self.export {
            let done = job.progress.done.load(Ordering::Relaxed);
            let fraction = done as f32 / job.count as f32;
            ui.add(egui::ProgressBar::new(fraction).show_percentage());
            let speed = done as f64 / job.started.elapsed().as_secs_f64();
            if done > 0 {
                ui.weak(format!("{speed:.1} fps, {} left", clock((job.count - done.min(job.count)) as f64 / speed)));
            } else {
                ui.weak("Starting…");
            }
            if job.progress.cancel.load(Ordering::Relaxed) {
                ui.weak("Cancelling…");
            } else if ui.button("Cancel").clicked() {
                job.progress.cancel.store(true, Ordering::Relaxed);
            }
            self.ctx.request_repaint_after(Duration::from_millis(250));
            return;
        }
        let (w, h) = self.output_size();
        let fits = self.encoder.fits(w, h);
        let ready = fits && !self.encoders.is_empty() && self.saving.is_none() && self.loading.is_none();
        let button = egui::Button::new(egui::RichText::new("Export…").strong().size(16.0))
            .min_size(Vec2::new(ui.available_width(), 34.0));
        if ui.add_enabled(ready, button).clicked() {
            self.pick_output();
        }
        if self.testing.is_some() {
            ui.weak("Testing the encoders…");
        } else if !fits {
            ui.colored_label(ui.visuals().warn_fg_color, "This encoder stops at 4096 pixels. Use H.265.");
        }
    }

    fn timeline(&mut self, ui: &mut egui::Ui) {
        let Some(project) = &mut self.project else { return };
        let probe = project.source.probe.clone();
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let name = if project.preview.is_playing() { "Pause" } else { "Play" };
            if ui.add(egui::Button::new(name).min_size(Vec2::new(56.0, 0.0))).on_hover_text("Space").clicked() {
                project.toggle_play();
            }
            ui.monospace(format!(
                "{} / {}",
                clock(probe.seconds(project.playhead)),
                clock(probe.seconds(probe.frames))
            ));
            ui.separator();
            if ui.button("Set start").on_hover_text("I").clicked() {
                project.set_start();
            }
            if ui.button("Set end").on_hover_text("O").clicked() {
                project.set_end();
            }
            let (first, end) = project.range;
            if (first, end) != (0, probe.frames) && ui.button("Whole video").clicked() {
                project.range = (0, probe.frames);
            }
            ui.separator();
            if probe.audio_codec.is_some() {
                let name = if self.muted { "Unmute" } else { "Mute" };
                let mut changed = ui.button(name).on_hover_text("M").clicked();
                self.muted ^= changed;
                ui.spacing_mut().slider_width = 70.0;
                let slider = egui::Slider::new(&mut self.volume, 0.0..=1.0).show_value(false);
                if ui.add(slider).on_hover_text("Volume of the preview").changed() {
                    (self.muted, changed) = (false, true);
                }
                if changed {
                    self.output_volume.set(if self.muted { 0.0 } else { self.volume });
                }
            } else {
                ui.weak("No sound");
            }
            ui.weak(format!(
                "Export {} to {} ({})",
                clock(probe.seconds(first)),
                clock(probe.seconds(end)),
                clock(probe.seconds(end - first))
            ));
        });
        let (rect, response) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), 26.0), Sense::click_and_drag());
        let last = (probe.frames - 1).max(1) as f32;
        if (response.dragged() || response.clicked())
            && let Some(at) = response.interact_pointer_pos()
        {
            let place = |x: f32| ((x - rect.left()) / rect.width()).clamp(0.0, 1.0) * last;
            let mut frame = place(at.x) as usize;
            // A click on a key goes exactly to it.
            if response.clicked() && self.kind == Kind::Flat {
                let reach = 6.0 / rect.width() * last;
                let distance = |key: usize| (key as f32 - place(at.x)).abs();
                let near = self.path.keys().iter().map(|k| k.0).filter(|&k| distance(k) <= reach);
                frame = near.min_by(|&a, &b| distance(a).total_cmp(&distance(b))).unwrap_or(frame);
            }
            if frame != project.playhead {
                project.seek(frame);
            }
        }
        let x = |frame: usize| rect.left() + rect.width() * (frame as f32 / last).min(1.0);
        let bar = rect.shrink2(Vec2::new(0.0, 8.0));
        let painter = ui.painter();
        painter.rect_filled(bar, 3.0, ui.visuals().extreme_bg_color);
        let (first, end) = project.range;
        painter.rect_filled(
            Rect::from_x_y_ranges(x(first)..=x(end), bar.y_range()),
            3.0,
            ACCENT.gamma_multiply(0.45),
        );
        for part in &project.source.parts[1..] {
            // A new file starts here.
            painter.vline(x(part.first), bar.y_range(), Stroke::new(1.0, Color32::from_gray(200)));
        }
        painter.vline(x(project.playhead), rect.y_range(), Stroke::new(2.0, ui.visuals().strong_text_color()));
        if self.kind == Kind::Flat {
            for &(frame, _) in self.path.keys() {
                let at = egui::pos2(x(frame), rect.center().y);
                let corners = [(0.0, -6.0), (5.0, 0.0), (0.0, 6.0), (-5.0, 0.0)].map(|(x, y)| at + Vec2::new(x, y));
                let fill = if frame == project.playhead { Color32::WHITE } else { KEY };
                let edge = Stroke::new(1.0, Color32::BLACK);
                painter.add(egui::Shape::convex_polygon(corners.to_vec(), fill, edge));
            }
        }
        ui.add_space(2.0);
    }

    fn picture(&mut self, ui: &mut egui::Ui) {
        // The timeline can have moved the playhead.
        self.follow_path();
        let area = ui.available_rect_before_wrap();
        if self.project.is_none() {
            let text = if self.loading.is_some() { "Opening…" } else { "Open a .insv recording, or drop it here" };
            ui.painter().text(area.center(), Align2::CENTER_CENTER, text, FontId::proportional(20.0), Color32::GRAY);
            if let Some((true, text)) = &self.message {
                let below = Rect::from_min_max(area.center() + Vec2::new(-area.width() / 2.0 + 20.0, 30.0), area.max);
                let label = egui::Label::new(egui::RichText::new(text).color(ui.visuals().error_fg_color)).wrap();
                ui.put(below, label);
            }
            return;
        }
        let aspect = match self.kind {
            Kind::Flat => self.flat_size.0 as f32 / self.flat_size.1 as f32,
            Kind::Panorama => 2.0,
        };
        let width = area.width().min(area.height() * aspect);
        let rect = Rect::from_center_size(area.center(), Vec2::new(width, width / aspect));
        let response = ui.allocate_rect(rect, Sense::drag());

        if self.kind == Kind::Flat {
            let mut changed = false;
            let view = &mut self.view;
            let turn = response.drag_delta() * (view.fov / rect.width());
            if turn != Vec2::ZERO {
                // The picture turns with the roll, thus the drag does too.
                let (sin, cos) = view.roll.to_radians().sin_cos();
                // Near the poles, a turn about the vertical moves the picture less.
                let stretch = view.pitch.to_radians().cos().max(0.2);
                view.yaw -= (turn.x * cos + turn.y * -sin) / stretch;
                view.pitch += turn.y * cos + turn.x * sin;
                changed = true;
            }
            if response.hovered() {
                let scroll = ui.input(|i| i.smooth_scroll_delta().y);
                if scroll != 0.0 {
                    view.fov *= (-scroll * 0.002).exp();
                    changed = true;
                }
            }
            if changed {
                *view = view.normalized();
                self.view_changed();
            }
        }

        let Some(project) = &self.project else { return };
        let Some(frame) = project.preview.frame() else {
            ui.painter().rect_filled(rect, 0.0, Color32::BLACK);
            ui.put(rect, egui::Spinner::new());
            return;
        };
        let scene = Scene {
            frame,
            lens_map: project.source.insv.as_ref().map(|insv| insv.lens_map.clone()),
            full_range: project.source.probe.full_range,
            view: (self.kind == Kind::Flat).then_some((self.view, aspect)),
        };
        let renderer = self.renderer.clone();
        ui.painter().add(egui::PaintCallback {
            rect,
            callback: Arc::new(eframe::egui_glow::CallbackFn::new(move |_, painter| {
                renderer.lock().unwrap_or_else(PoisonError::into_inner).paint(painter.gl(), &scene);
            })),
        });
    }
}

impl Project {
    fn seek(&mut self, frame: usize) {
        self.playhead = frame.min(self.source.probe.frames - 1);
        self.preview.seek(self.playhead);
    }

    fn toggle_play(&mut self) {
        if self.preview.is_playing() {
            self.preview.seek(self.playhead);
        } else {
            self.preview.play(self.playhead);
        }
    }

    fn set_start(&mut self) {
        self.range.0 = self.playhead;
        if self.range.1 <= self.playhead {
            self.range.1 = self.source.probe.frames;
        }
    }

    /// The frame at the playhead is the last one of the export.
    fn set_end(&mut self) {
        self.range.1 = self.playhead + 1;
        if self.range.0 > self.playhead {
            self.range.0 = 0;
        }
    }
}

impl eframe::App for App {
    fn on_exit(&mut self, gl: Option<&eframe::glow::Context>) {
        if let Some(gl) = gl {
            self.renderer.lock().unwrap_or_else(PoisonError::into_inner).destroy(gl);
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll();
        self.follow_path();
        let ctx = ui.ctx().clone();
        self.shortcuts(&ctx);
        let dropped = ctx.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_path_buf()));
        if let Some(path) = dropped
            && self.export.is_none()
        {
            self.open(path);
        }
        egui::Panel::top("top").show(ui, |ui| {
            ui.add_space(4.0);
            self.top_bar(ui);
            ui.add_space(4.0);
        });
        if self.project.is_some() {
            egui::Panel::right("settings").exact_size(300.0).resizable(false).show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.settings(ui));
            });
            egui::Panel::bottom("timeline").show(ui, |ui| self.timeline(ui));
        }
        egui::CentralPanel::default().show(ui, |ui| self.picture(ui));
        self.autosave();
    }
}

impl Drop for App {
    /// Saves the last changes. Stops an export when the window closes, and waits until its ffmpeg and its unfinished file are gone.
    fn drop(&mut self) {
        self.save_now();
        if let Some(Export { task: Some(task), progress, .. }) = &self.export {
            progress.cancel.store(true, Ordering::Relaxed);
            task.0.recv_timeout(Duration::from_secs(5)).ok();
        }
    }
}

/// Hours, minutes and seconds.
fn clock(seconds: f64) -> String {
    let tenths = (seconds.max(0.0) * 10.0) as u64;
    let (h, m, s) = (tenths / 36000, tenths / 600 % 60, tenths / 10 % 60);
    if h > 0 { format!("{h}:{m:02}:{s:02}") } else { format!("{m}:{s:02}.{}", tenths % 10) }
}
