//! The sound of the preview.
//!
//! The sound card is the clock of the playback: the picture follows the samples that were heard, thus the two do not
//! drift apart. Without sound (no track, no sound server, or after its end), the clock of the computer continues.
//!
//! The output is the simple API of libpulse, which PipeWire also serves. It is loaded when it is needed: the build needs
//! no headers, and the program works without it.

use crate::media::{AUDIO_CHANNELS, AUDIO_RATE, AudioDecoder};
use crate::source::Source;
use anyhow::{Context, Result, bail};
use libloading::Library;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// 20 ms.
const CHUNK: usize = AUDIO_RATE / 50 * AUDIO_CHANNELS;
/// The sound that waits in the server.
const BUFFERED_BYTES: u32 = (CHUNK * 4 * 4) as u32;

/// The volume, 0 to 1. The window changes it during the playback.
#[derive(Clone)]
pub struct Volume(Arc<AtomicU32>);

impl Volume {
    pub fn new(value: f32) -> Self {
        Volume(Arc::new(AtomicU32::new(value.to_bits())))
    }

    pub fn set(&self, value: f32) {
        self.0.store(value.to_bits(), Ordering::Relaxed);
    }

    fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }
}

/// The time of the playback, in seconds from its start.
#[derive(Clone, Copy)]
struct Clock {
    position: f64,
    at: Instant,
    /// The sound card gives the time. Then the clock stops when no news comes.
    sound: bool,
}

/// The news come every 20 ms.
const MAX_SILENCE: Duration = Duration::from_millis(200);

impl Clock {
    fn now(&self) -> f64 {
        let since = self.at.elapsed();
        self.position + if self.sound { since.min(MAX_SILENCE) } else { since }.as_secs_f64()
    }
}

/// The sound of one playback. It stops when the value is dropped.
pub struct Playback {
    clock: Arc<Mutex<Clock>>,
    stop: Arc<AtomicBool>,
    go: Sender<()>,
}

impl Playback {
    /// Prepares the sound from `seconds`. Nothing plays before [`Playback::go`].
    pub fn prepare(source: &Source, seconds: f64, volume: Volume) -> Self {
        let clock = Arc::new(Mutex::new(Clock { position: 0.0, at: Instant::now(), sound: false }));
        let stop = Arc::new(AtomicBool::new(false));
        let (go, wait) = channel();
        let input = source.probe.audio_codec.is_some().then(|| source.input.clone());
        let (thread_clock, thread_stop) = (clock.clone(), stop.clone());
        std::thread::spawn(move || {
            let ready = input.context("the video has no sound").and_then(|input| {
                Ok((AudioDecoder::start(&input, seconds)?, Pulse::open()?))
            });
            if wait.recv().is_err() {
                return;
            }
            let set = |position: f64, sound: bool| {
                *thread_clock.lock().unwrap_or_else(PoisonError::into_inner) =
                    Clock { position, at: Instant::now(), sound };
            };
            if let Ok((decoder, pulse)) = ready {
                // The sound can start later than this moment: the clock waits for it.
                set(0.0, true);
                if let Err(error) = play(decoder, &pulse, &volume, &thread_stop, &|position| set(position, true)) {
                    eprintln!("chamaleon: sound: {error:#}");
                }
            }
            // The computer continues from the last time.
            let mut clock = thread_clock.lock().unwrap_or_else(PoisonError::into_inner);
            *clock = Clock { position: clock.now(), at: Instant::now(), sound: false };
        });
        Playback { clock, stop, go }
    }

    pub fn go(&self) {
        *self.clock.lock().unwrap_or_else(PoisonError::into_inner) =
            Clock { position: 0.0, at: Instant::now(), sound: false };
        self.go.send(()).ok();
    }

    /// The seconds from the start that were heard.
    pub fn position(&self) -> f64 {
        self.clock.lock().unwrap_or_else(PoisonError::into_inner).now()
    }
}

impl Drop for Playback {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn play(
    mut decoder: AudioDecoder,
    pulse: &Pulse,
    volume: &Volume,
    stop: &AtomicBool,
    heard: &dyn Fn(f64),
) -> Result<()> {
    let mut bytes = vec![0; CHUNK * 4];
    let mut written = 0.0;
    let mut last = 0.0f64;
    let mut gain = volume.get();
    while decoder.read(&mut bytes)? {
        if stop.load(Ordering::Relaxed) {
            pulse.flush();
            return Ok(());
        }
        // The volume changes along the chunk: a step would click.
        let step = (volume.get() - gain) / CHUNK as f32;
        for sample in bytes.as_chunks_mut::<4>().0 {
            gain += step;
            *sample = (f32::from_le_bytes(*sample) * gain).to_le_bytes();
        }
        pulse.write(&bytes)?;
        written += 0.02;
        last = last.max(written - pulse.latency()?);
        heard(last);
    }
    // The end of the track is still in the server.
    while last + 0.005 < written && !stop.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(10));
        last += 0.01;
        heard(last);
    }
    Ok(())
}

#[repr(C)]
struct SampleSpec {
    format: c_int,
    rate: u32,
    channels: u8,
}

#[repr(C)]
struct BufferAttr {
    maxlength: u32,
    tlength: u32,
    prebuf: u32,
    minreq: u32,
    fragsize: u32,
}

const PLAYBACK: c_int = 1;
const FLOAT32LE: c_int = 5;
const SERVER_DEFAULT: u32 = u32::MAX;

type New = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    c_int,
    *const c_char,
    *const c_char,
    *const SampleSpec,
    *const c_void,
    *const BufferAttr,
    *mut c_int,
) -> *mut c_void;
type Write = unsafe extern "C" fn(*mut c_void, *const c_void, usize, *mut c_int) -> c_int;
type Latency = unsafe extern "C" fn(*mut c_void, *mut c_int) -> u64;
type Flush = unsafe extern "C" fn(*mut c_void, *mut c_int) -> c_int;
type Free = unsafe extern "C" fn(*mut c_void);

/// A playback stream of libpulse-simple.
struct Pulse {
    stream: *mut c_void,
    write: Write,
    latency: Latency,
    flush: Flush,
    free: Free,
    /// Keeps the functions valid.
    _library: Library,
}

impl Pulse {
    fn open() -> Result<Self> {
        let spec = SampleSpec { format: FLOAT32LE, rate: AUDIO_RATE as u32, channels: AUDIO_CHANNELS as u8 };
        let attr = BufferAttr {
            maxlength: SERVER_DEFAULT,
            tlength: BUFFERED_BYTES,
            prebuf: SERVER_DEFAULT,
            minreq: SERVER_DEFAULT,
            fragsize: SERVER_DEFAULT,
        };
        let name: &CStr = c"Chamaleon";
        // SAFETY: the types are those of pulse/simple.h, and the pointers are valid during the calls.
        unsafe {
            let library = Library::new("libpulse-simple.so.0").context("libpulse is not installed")?;
            let new: New = *library.get(b"pa_simple_new\0")?;
            let mut error = 0;
            let stream = new(
                null(),
                name.as_ptr(),
                PLAYBACK,
                null(),
                c"Preview".as_ptr(),
                &spec,
                null(),
                &attr,
                &mut error,
            );
            if stream == null_mut() {
                bail!("the sound server refused the stream (error {error})");
            }
            Ok(Pulse {
                stream,
                write: *library.get(b"pa_simple_write\0")?,
                latency: *library.get(b"pa_simple_get_latency\0")?,
                flush: *library.get(b"pa_simple_flush\0")?,
                free: *library.get(b"pa_simple_free\0")?,
                _library: library,
            })
        }
    }

    /// Waits until the server has room.
    fn write(&self, bytes: &[u8]) -> Result<()> {
        let mut error = 0;
        // SAFETY: the stream is open until the drop, and the slice is valid during the call.
        if unsafe { (self.write)(self.stream, bytes.as_ptr().cast(), bytes.len(), &mut error) } < 0 {
            bail!("the sound server stopped (error {error})");
        }
        Ok(())
    }

    /// The seconds from the last written sample to the speaker.
    fn latency(&self) -> Result<f64> {
        let mut error = 0;
        // SAFETY: as in `write`.
        let micros = unsafe { (self.latency)(self.stream, &mut error) };
        if error != 0 {
            bail!("the sound server gives no time (error {error})");
        }
        Ok(micros as f64 / 1e6)
    }

    /// Drops the sound that waits in the server.
    fn flush(&self) {
        // SAFETY: as in `write`.
        unsafe { (self.flush)(self.stream, null_mut()) };
    }
}

impl Drop for Pulse {
    fn drop(&mut self) {
        // SAFETY: the stream is valid, and nothing uses it after this.
        unsafe { (self.free)(self.stream) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sound_clock_stops_without_news_and_the_other_continues() {
        let at = Instant::now() - Duration::from_secs(5);
        assert!((Clock { position: 1.0, at, sound: true }.now() - 1.2).abs() < 1e-6);
        assert!(Clock { position: 1.0, at, sound: false }.now() >= 6.0);
    }
}
