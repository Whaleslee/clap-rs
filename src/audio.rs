//! Audio file decoding and resampling.
//!
//! Uses `symphonia` for decoding (WAV, MP3, FLAC, OGG, AAC) and `rubato`
//! for high-quality resampling to 48kHz.

use std::path::Path;

use symphonia::core::audio::{AudioBufferRef, Signal};
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::error::{ClapError, Result};
use crate::mel::SAMPLING_RATE;

/// Decode an audio file to mono f32 PCM samples.
///
/// Supports WAV, MP3, FLAC, OGG/Vorbis, AAC, ALAC, AIFF.
/// Multi-channel audio is mixed down to mono by averaging channels.
///
/// Returns `(samples, sample_rate)`.
pub fn decode_audio_file(path: &Path) -> Result<(Vec<f32>, u32)> {
    let file = std::fs::File::open(path).map_err(|e| ClapError::Io {
        path: path.to_path_buf(),
        source: e,
    })?;

    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| ClapError::AudioDecode(format!("probe failed: {e}")))?;

    let mut format = probed.format;

    let track = format
        .default_track()
        .ok_or_else(|| ClapError::AudioDecode("no audio track found".into()))?;

    let sample_rate = track
        .codec_params
        .sample_rate
        .ok_or_else(|| ClapError::AudioDecode("unknown sample rate".into()))?;

    let num_channels = track
        .codec_params
        .channels
        .map(|c| c.count())
        .unwrap_or(1);

    let track_id = track.id;

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| ClapError::AudioDecode(format!("codec init failed: {e}")))?;

    let mut all_samples: Vec<f32> = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(symphonia::core::errors::Error::IoError(ref e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break; // End of stream
            }
            Err(e) => {
                return Err(ClapError::AudioDecode(format!("packet read error: {e}")));
            }
        };

        // Skip packets from other tracks
        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(symphonia::core::errors::Error::DecodeError(_)) => continue, // Skip corrupt frames
            Err(e) => {
                return Err(ClapError::AudioDecode(format!("decode error: {e}")));
            }
        };

        // Convert to f32 mono
        append_audio_buffer(&decoded, num_channels, &mut all_samples);
    }

    Ok((all_samples, sample_rate))
}

/// Append decoded audio buffer to output, converting to mono f32.
fn append_audio_buffer(buffer: &AudioBufferRef, num_channels: usize, output: &mut Vec<f32>) {
    match buffer {
        AudioBufferRef::F32(buf) => {
            let frames = buf.frames();
            for frame in 0..frames {
                let mut sum = 0.0f32;
                for ch in 0..num_channels {
                    sum += buf.chan(ch)[frame];
                }
                output.push(sum / num_channels as f32);
            }
        }
        AudioBufferRef::S16(buf) => {
            let frames = buf.frames();
            for frame in 0..frames {
                let mut sum = 0.0f32;
                for ch in 0..num_channels {
                    sum += buf.chan(ch)[frame] as f32 / 32768.0;
                }
                output.push(sum / num_channels as f32);
            }
        }
        AudioBufferRef::S32(buf) => {
            let frames = buf.frames();
            for frame in 0..frames {
                let mut sum = 0.0f32;
                for ch in 0..num_channels {
                    sum += buf.chan(ch)[frame] as f32 / 2_147_483_648.0;
                }
                output.push(sum / num_channels as f32);
            }
        }
        AudioBufferRef::U8(buf) => {
            let frames = buf.frames();
            for frame in 0..frames {
                let mut sum = 0.0f32;
                for ch in 0..num_channels {
                    sum += (buf.chan(ch)[frame] as f32 - 128.0) / 128.0;
                }
                output.push(sum / num_channels as f32);
            }
        }
        AudioBufferRef::F64(buf) => {
            let frames = buf.frames();
            for frame in 0..frames {
                let mut sum = 0.0f32;
                for ch in 0..num_channels {
                    sum += buf.chan(ch)[frame] as f32;
                }
                output.push(sum / num_channels as f32);
            }
        }
        AudioBufferRef::S24(buf) => {
            let frames = buf.frames();
            for frame in 0..frames {
                let mut sum = 0.0f32;
                for ch in 0..num_channels {
                    sum += buf.chan(ch)[frame].0 as f32 / 8_388_608.0;
                }
                output.push(sum / num_channels as f32);
            }
        }
        AudioBufferRef::U16(buf) => {
            let frames = buf.frames();
            for frame in 0..frames {
                let mut sum = 0.0f32;
                for ch in 0..num_channels {
                    sum += (buf.chan(ch)[frame] as f32 - 32768.0) / 32768.0;
                }
                output.push(sum / num_channels as f32);
            }
        }
        AudioBufferRef::U24(buf) => {
            let frames = buf.frames();
            for frame in 0..frames {
                let mut sum = 0.0f32;
                for ch in 0..num_channels {
                    sum += (buf.chan(ch)[frame].0 as f32 - 8_388_608.0) / 8_388_608.0;
                }
                output.push(sum / num_channels as f32);
            }
        }
        AudioBufferRef::U32(buf) => {
            let frames = buf.frames();
            for frame in 0..frames {
                let mut sum = 0.0f32;
                for ch in 0..num_channels {
                    sum += (buf.chan(ch)[frame] as f32 - 2_147_483_648.0) / 2_147_483_648.0;
                }
                output.push(sum / num_channels as f32);
            }
        }
        AudioBufferRef::S8(buf) => {
            let frames = buf.frames();
            for frame in 0..frames {
                let mut sum = 0.0f32;
                for ch in 0..num_channels {
                    sum += buf.chan(ch)[frame] as f32 / 128.0;
                }
                output.push(sum / num_channels as f32);
            }
        }
    }
}

/// Resample audio from `source_rate` to 48kHz using high-quality FFT-based resampling.
///
/// Uses `rubato::Fft` for FFT-based resampling.
/// If `source_rate` is already 48000, returns the input unchanged.
pub fn resample_to_48khz(samples: &[f32], source_rate: u32) -> Result<Vec<f32>> {
    if source_rate == SAMPLING_RATE {
        return Ok(samples.to_vec());
    }

    use rubato::{Fft, FixedSync, Resampler};

    let chunk_size = 1024;
    let mut resampler = Fft::<f32>::new(
        source_rate as usize,
        SAMPLING_RATE as usize,
        chunk_size,
        1, // sub_chunks
        1, // channels (mono)
        FixedSync::Input,
    )
    .map_err(|e| ClapError::Resample(format!("resampler init: {e}")))?;

    let input_len = samples.len();
    let output_len = resampler.process_all_needed_output_len(input_len);

    // Use interleaved buffers (mono = interleaved is the same as sequential)
    use audioadapter_buffers::owned::InterleavedOwned;

    let input_buf = InterleavedOwned::new_from(samples.to_vec(), 1, input_len)
        .map_err(|e| ClapError::Resample(format!("input buffer: {e}")))?;
    let mut output_buf = InterleavedOwned::<f32>::new(0.0f32, 1, output_len);

    let (_in_len, out_len) = resampler
        .process_all_into_buffer(&input_buf, &mut output_buf, input_len, None)
        .map_err(|e| ClapError::Resample(format!("resample: {e}")))?;

    // Extract the resampled data from the interleaved buffer
    let buf_data = output_buf.take_data();
    Ok(buf_data[..out_len].to_vec())
}

/// Load an audio file, decode to mono, and resample to 48kHz.
///
/// This is the main entry point for audio loading.
pub fn load_audio(path: &Path) -> Result<Vec<f32>> {
    let (samples, sample_rate) = decode_audio_file(path)?;
    resample_to_48khz(&samples, sample_rate)
}
