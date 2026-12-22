//! The wind filter: the public DeepFilterNet3 model filters the wind noise of stereo audio at 48 kHz. The result is
//! not the same as the wind filter of Insta360 Studio.

mod df;
mod tract;

use std::io::{Read, Write};

use tract_core::ndarray::Array2;
use tract_core::prelude::TractError;

use self::tract::{DfParams, DfTract, RuntimeParams};
use crate::error::{invalid, unsupported};
use crate::{Error, Result};

/// The most that the filter attenuates the noise, in dB (the filter mixes the input back in at this level), and the
/// frequency from which the filter keeps the input. Studio's filter changes the audio mostly below 100 Hz, and the
/// public model removes the noise at all frequencies. These two values gave the band levels nearest to the Studio
/// exports of 8 clips (5 bands from 20 Hz to 16 kHz).
const ATTEN_LIM_DB: f32 = 7.0;
const KEEP_FROM_HZ: usize = 200;
const MODEL: &[u8] = include_bytes!("../../models/DeepFilterNet3_onnx.tar.gz");
/// The number of channels of the samples of [`filter_audio`].
pub const CHANNELS: usize = 2;
/// The sample rate of the samples of [`filter_audio`], in Hz. The model must have the same rate.
pub const SAMPLE_RATE: usize = 48000;

/// Filters the wind noise of audio. `read` gives interleaved stereo samples ([`CHANNELS`] channels) at
/// [`SAMPLE_RATE`] Hz, as 32-bit floats in little-endian byte order. The function writes the filtered samples to
/// `write` in the same format. The output has the same number of samples as the input, at the same times. Returns
/// the number of samples of each channel.
///
/// Each call loads the model again. The input must stop at the end of a sample, else the function gives
/// [`Error::InvalidArgument`]. An error of the model gives [`Error::Unsupported`].
pub fn filter_audio(read: impl Read, write: impl Write) -> Result<u64> {
    let mut model = model(ATTEN_LIM_DB)?;
    let delay = delay(&model);
    filter_stream(&mut model, delay, read, write)
}

/// The model is part of the library, thus a retry will not help.
fn model_error(error: TractError) -> Error {
    Error::Unsupported(format!("wind filter: {error:#}"))
}

fn model(atten_lim_db: f32) -> Result<DfTract> {
    let params = RuntimeParams::default_with_ch(CHANNELS).with_atten_lim(atten_lim_db);
    let mut model = DfTract::new(DfParams::from_bytes(MODEL).map_err(model_error)?, &params)
        .map_err(model_error)?;
    model.keep_from_bin = KEEP_FROM_HZ * model.fft_size / model.sr;
    if model.sr != SAMPLE_RATE {
        return unsupported(format!(
            "the wind filter model is for {} Hz, not {SAMPLE_RATE} Hz",
            model.sr
        ));
    }
    Ok(model)
}

/// The samples for each channel that the output of the model comes after its input: the STFT and the lookahead.
fn delay(model: &DfTract) -> usize {
    (model.fft_size - model.hop_size) + model.lookahead * model.hop_size
}

/// Filters interleaved stereo f32le samples from `read` to `write`, one hop of the model at a time. The output has
/// the same number of samples as the input: the first `delay` output samples of each channel are dropped, and zero
/// frames after the input give the last samples. Returns the number of samples of each channel.
fn filter_stream(
    model: &mut DfTract,
    delay: usize,
    mut read: impl Read,
    mut write: impl Write,
) -> Result<u64> {
    let hop = model.hop_size;
    let sample_bytes = CHANNELS * 4;
    let mut bytes = Vec::with_capacity(hop * sample_bytes);
    let mut out = Vec::with_capacity(hop * sample_bytes);
    // process() needs each channel as one contiguous row.
    let mut noisy = Array2::<f32>::zeros((CHANNELS, hop));
    let mut enhanced = Array2::<f32>::zeros((CHANNELS, hop));
    let (mut read_samples, mut written, mut skip) = (0u64, 0u64, delay);
    loop {
        // A pipe can give fewer bytes than asked for: read until the hop is full or the input ends.
        bytes.clear();
        (&mut read)
            .take((hop * sample_bytes) as u64)
            .read_to_end(&mut bytes)?;
        if bytes.len() % sample_bytes != 0 {
            return invalid("the audio stops in the middle of a sample");
        }
        let samples = bytes.len() / sample_bytes;
        read_samples += samples as u64;
        if written == read_samples {
            break;
        }
        noisy.fill(0.0);
        for (i, &sample) in bytes.as_chunks().0.iter().enumerate() {
            noisy[[i % CHANNELS, i / CHANNELS]] = f32::from_le_bytes(sample);
        }
        model
            .process(noisy.view(), enhanced.view_mut())
            .map_err(model_error)?;
        let first = skip.min(hop);
        skip -= first;
        let last = hop.min(first + (read_samples - written) as usize);
        out.clear();
        for i in first..last {
            for channel in 0..CHANNELS {
                out.extend_from_slice(&enhanced[[channel, i]].to_le_bytes());
            }
        }
        write.write_all(&out)?;
        written += (last - first) as u64;
    }
    write.flush()?;
    Ok(read_samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// Deterministic noise from -0.1 to 0.1 (xorshift).
    fn noise(samples: usize, seed: u64) -> Vec<f32> {
        let mut x = seed;
        (0..samples)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.2
            })
            .collect()
    }

    fn bytes(samples: &[f32]) -> Vec<u8> {
        samples.iter().flat_map(|s| s.to_le_bytes()).collect()
    }

    /// Filters interleaved stereo `input` with the attenuation limit `limit` and the delay of the model, or `delay`.
    fn run(limit: f32, delay: Option<usize>, input: impl Read) -> Vec<f32> {
        let mut model = model(limit).unwrap();
        let delay = delay.unwrap_or_else(|| super::delay(&model));
        let mut out = Vec::new();
        filter_stream(&mut model, delay, input, &mut out).unwrap();
        out.as_chunks()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()
    }

    fn energy(samples: &[f32]) -> f64 {
        samples.iter().map(|&s| f64::from(s).powi(2)).sum()
    }

    #[test]
    fn the_filter_output_is_the_input_at_the_same_time_when_it_attenuates_almost_nothing() {
        // 1.3 s and 7 samples: not a multiple of the hop.
        let input = noise(2 * 62_407, 1);
        // 0.02 dB runs the STFT and the model: the output is 99.77 % of the delayed input.
        let out = run(0.02, None, Cursor::new(bytes(&input)));
        assert_eq!(out.len(), input.len());
        let error = input
            .iter()
            .zip(&out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(error < 5e-3, "{error}");
    }

    #[test]
    fn the_filter_without_a_model_and_a_delay_gives_the_input() {
        let input = noise(2 * 62_407, 2);
        assert_eq!(run(0.0, Some(0), Cursor::new(bytes(&input))), input);
    }

    #[test]
    fn the_filter_attenuates_white_noise_at_most_to_the_limit() {
        let input = noise(2 * 48_000, 3);
        let out = run(ATTEN_LIM_DB, None, Cursor::new(bytes(&input)));
        assert_eq!(out.len(), input.len());
        assert!(out.iter().all(|s| s.is_finite()));
        // The model can remove all of the noise. Then only the mix of the input at the limit stays.
        let (before, after) = (energy(&input), energy(&out));
        let floor = before * 10f64.powf(-f64::from(ATTEN_LIM_DB) / 10.0) * 0.8;
        assert!(after < before && after >= floor, "{after} {before} {floor}");
        // The filter keeps the input from KEEP_FROM_HZ: white noise has less than 1% of its energy below 200 Hz.
        assert!(after > before * 0.95, "{after} {before}");
    }

    #[test]
    fn the_filter_continues_after_silence() {
        let mut input = noise(2 * 24_000, 4);
        input.extend(std::iter::repeat_n(0.0, 2 * 24_000));
        input.extend(noise(2 * 24_000, 5));
        let out = run(ATTEN_LIM_DB, None, Cursor::new(bytes(&input)));
        assert_eq!(out.len(), input.len());
        assert!(out.iter().all(|s| s.is_finite()));
    }

    /// Gives 1 to 7 bytes for each read, as a pipe can.
    struct SlowReader<'a>(&'a [u8], usize);

    impl Read for SlowReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.1 = self.1 % 7 + 1;
            let n = self.1.min(buf.len()).min(self.0.len());
            buf[..n].copy_from_slice(&self.0[..n]);
            self.0 = &self.0[n..];
            Ok(n)
        }
    }

    #[test]
    fn the_filter_gives_the_same_output_for_all_read_sizes_and_refuses_a_part_of_a_sample() {
        let input = bytes(&noise(2 * 5_000, 6));
        assert_eq!(
            run(0.0, Some(1440), SlowReader(&input, 0)),
            run(0.0, Some(1440), Cursor::new(&input))
        );
        let mut model = model(0.0).unwrap();
        let cut = Cursor::new(&input[..input.len() - 3]);
        assert!(filter_stream(&mut model, 0, cut, Vec::new()).is_err());
    }
}
