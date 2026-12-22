//! The preview: a thread that decodes and stitches the frame at the playhead.
//!
//! During the playback, it gives the lens pictures as the decoder made them: the GPU stitches them when the window
//! draws (see render.rs). A still frame then comes in full resolution with the seam of the export. The view is not part
//! of a frame, thus a change of the camera needs no new one. A new command replaces the work in progress.

use crate::audio::{Playback, Volume};
use crate::media::Layout;
use crate::source::{Source, Stabilization};
use anyhow::Result;
use crossbeam_channel::{Receiver, Sender, unbounded};
use insta360_stitch::FrameRotation;
use insta360_stitch::math::{IDENTITY, Mat3};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// The equirectangular width during playback and scrubbing.
const FAST_WIDTH: usize = 2880;
/// After this time without a new command, a still frame gets the full resolution.
const SETTLE: Duration = Duration::from_millis(150);

enum Command {
    Seek(usize),
    Play(usize),
    Stabilization(Stabilization),
}

pub struct Frame {
    pub index: usize,
    /// The size of the luma plane.
    pub size: (usize, usize),
    /// The luma, then pairs of chroma samples.
    pub nv12: Vec<u8>,
    /// World to camera, column by column, for the two lens pictures (lens 0 on top). `None`: the frame is
    /// equirectangular.
    pub rotation: Option<[f32; 9]>,
}

#[derive(Default)]
struct Shared {
    frame: Option<Arc<Frame>>,
    playing: bool,
    error: Option<String>,
}

pub struct Preview {
    commands: Sender<Command>,
    shared: Arc<Mutex<Shared>>,
}

fn lock(shared: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    shared.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Preview {
    /// Shows the first frame. `wake` tells the window that there is something new.
    pub fn start(source: Arc<Source>, mode: Stabilization, volume: Volume, wake: impl Fn() + Send + 'static) -> Self {
        let (commands, receiver) = unbounded();
        let shared = Arc::new(Mutex::new(Shared::default()));
        let worker = Worker {
            source,
            commands: receiver,
            shared: shared.clone(),
            volume,
            wake: Box::new(wake),
            rotations: Vec::new(),
            old: VecDeque::new(),
        };
        commands.send(Command::Stabilization(mode)).ok();
        std::thread::spawn(move || worker.run());
        Preview { commands, shared }
    }

    pub fn seek(&self, frame: usize) {
        lock(&self.shared).playing = false;
        self.commands.send(Command::Seek(frame)).ok();
    }

    pub fn play(&self, frame: usize) {
        lock(&self.shared).playing = true;
        self.commands.send(Command::Play(frame)).ok();
    }

    /// Also stops the playback.
    pub fn set_stabilization(&self, mode: Stabilization) {
        lock(&self.shared).playing = false;
        self.commands.send(Command::Stabilization(mode)).ok();
    }

    pub fn frame(&self) -> Option<Arc<Frame>> {
        lock(&self.shared).frame.clone()
    }

    pub fn is_playing(&self) -> bool {
        lock(&self.shared).playing
    }

    pub fn take_error(&self) -> Option<String> {
        lock(&self.shared).error.take()
    }
}

struct Worker {
    source: Arc<Source>,
    commands: Receiver<Command>,
    shared: Arc<Mutex<Shared>>,
    volume: Volume,
    wake: Box<dyn Fn() + Send>,
    rotations: Vec<Mat3>,
    /// The last frames. When the window does not need them, their memory is used again.
    old: VecDeque<Arc<Frame>>,
}

impl Worker {
    fn run(mut self) {
        let mut at = 0;
        // Ends when the `Preview` is dropped.
        while let Ok(mut command) = self.commands.recv() {
            // A later command replaces a seek that did not start.
            while matches!(command, Command::Seek(_)) {
                match self.commands.try_recv() {
                    Ok(later) => command = later,
                    Err(_) => break,
                }
            }
            let result = match command {
                Command::Stabilization(mode) => self.set_mode(mode).and_then(|()| self.still(at)),
                Command::Seek(frame) => {
                    at = frame;
                    self.still(at)
                }
                Command::Play(frame) => self.play(frame, &mut at),
            };
            if let Err(error) = result {
                let mut shared = lock(&self.shared);
                shared.error = Some(format!("{error:#}"));
                shared.playing = false;
                drop(shared);
                (self.wake)();
            }
        }
    }

    fn set_mode(&mut self, mode: Stabilization) -> Result<()> {
        if let Some(insv) = &self.source.insv {
            self.rotations = insv.rotations(&self.source.probe, mode)?;
        }
        Ok(())
    }

    /// Shows a frame, first small and then in full resolution if no command comes.
    fn still(&mut self, index: usize) -> Result<()> {
        let source = self.source.clone();
        let index = index.min(source.probe.frames - 1);
        let fast = source.fit_width(FAST_WIDTH);
        let mut raw = self.buffer(fast);
        if !source.decoder(fast, index, 1, Layout::Pairs)?.read(&mut raw)? {
            return Ok(());
        }
        self.publish(index, fast, raw);
        let deadline = Instant::now() + SETTLE;
        while Instant::now() < deadline {
            if !self.commands.is_empty() {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let full = source.native_width();
        let mut raw = vec![0; source.frame_bytes(full)];
        let Some(insv) = &source.insv else {
            if full > fast && source.decoder(full, index, 1, Layout::Pairs)?.read(&mut raw)? {
                self.publish(index, full, raw);
            }
            return Ok(());
        };
        if !source.decoder(full, index, 1, Layout::Planar)?.read(&mut raw)? {
            return Ok(());
        }
        let stitcher = insv.frame_stitcher(full)?;
        let flow = stitcher.frame_flow(&raw)?;
        let fusion = source.probe.full_range.then(|| stitcher.frame_fusion(&raw)).transpose()?;
        let mut out = vec![0; stitcher.output_frame_bytes()];
        let rotation = FrameRotation::fixed(self.rotation(index));
        stitcher.stitch_yuv420_full(&rotation, flow.as_ref(), fusion.as_ref(), &raw, &mut out)?;
        self.show(Frame { index, size: (full, full / 2), nv12: pairs(out, full * full / 2), rotation: None });
        Ok(())
    }

    fn play(&mut self, first: usize, at: &mut usize) -> Result<()> {
        let source = self.source.clone();
        let (frames, fps) = (source.probe.frames, source.probe.fps);
        let first = if first + 1 >= frames { 0 } else { first };
        let width = source.fit_width(FAST_WIDTH);
        let playback = Playback::prepare(&source, source.probe.seconds(first), self.volume.clone());
        let mut decoder = source.decoder(width, first, frames - first, Layout::Pairs)?;
        for index in first..frames {
            let mut raw = self.buffer(width);
            if !self.commands.is_empty() || !decoder.read(&mut raw)? {
                break;
            }
            if index == first {
                // The sound waits for the first picture.
                playback.go();
            }
            *at = index;
            let due = source.probe.seconds(index - first);
            // A late frame is not shown, thus the picture catches up with the sound. Some are, or it would stop.
            if playback.position() - due > 1.5 / fps && index % 8 != 0 {
                continue;
            }
            // The clock can stop for a moment when the sound server does, thus it is read again.
            while self.commands.is_empty() {
                let early = due - playback.position();
                if early <= 0.0 {
                    break;
                }
                std::thread::sleep(Duration::from_secs_f64(early.min(0.02)));
            }
            self.publish(index, width, raw);
        }
        if self.commands.is_empty() {
            lock(&self.shared).playing = false;
            (self.wake)();
        }
        Ok(())
    }

    fn rotation(&self, index: usize) -> Mat3 {
        self.rotations.get(index).copied().unwrap_or(IDENTITY)
    }

    /// A buffer for a decoded frame.
    fn buffer(&mut self, width: usize) -> Vec<u8> {
        let mut buffer = match self.old.front() {
            Some(frame) if Arc::strong_count(frame) == 1 => {
                self.old.pop_front().and_then(Arc::into_inner).map(|f| f.nv12).unwrap_or_default()
            }
            _ => Vec::new(),
        };
        buffer.resize(self.source.frame_bytes(width), 0);
        buffer
    }

    /// Shows a frame as the decoder gave it.
    fn publish(&mut self, index: usize, width: usize, nv12: Vec<u8>) {
        let (w, h) = self.source.stream_size(width);
        let (size, rotation) = if self.source.insv.is_some() {
            let m = self.rotation(index);
            ((w, 2 * h), Some(std::array::from_fn(|i| m[i % 3][i / 3] as f32)))
        } else {
            ((w, h), None)
        };
        let frame = self.show(Frame { index, size, nv12, rotation });
        self.old.push_back(frame);
        if self.old.len() > 4 {
            self.old.pop_front();
        }
    }

    fn show(&self, frame: Frame) -> Arc<Frame> {
        let frame = Arc::new(frame);
        lock(&self.shared).frame = Some(frame.clone());
        (self.wake)();
        frame
    }
}

/// Changes the two chroma planes after `luma` bytes to pairs.
fn pairs(mut planar: Vec<u8>, luma: usize) -> Vec<u8> {
    let chroma = planar.split_off(luma);
    let (cb, cr) = chroma.split_at(chroma.len() / 2);
    planar.par_extend(cb.par_iter().zip(cr).flat_map_iter(|(b, r)| [*b, *r]));
    planar
}

#[cfg(test)]
mod tests {
    #[test]
    fn chroma_planes_become_pairs() {
        assert_eq!(super::pairs(vec![9, 9, 1, 2, 3, 4], 2), [9, 9, 1, 3, 2, 4]);
    }
}
