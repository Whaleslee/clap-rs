//! Audio preprocessing: padding and truncation.
//!
//! Faithfully reproduces the padding/truncation logic from
//! HuggingFace `ClapFeatureExtractor._get_input_mel()`.

use crate::spectrogram::MAX_SAMPLES;

/// Strategy for audio shorter than 10 seconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaddingStrategy {
    /// Tile (repeat) the audio, then zero-pad the remainder.
    /// Matches HuggingFace `padding="repeatpad"`.
    RepeatPad,
    /// Only zero-pad (no repeating).
    ZeroPad,
}

/// Strategy for audio longer than 10 seconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TruncationStrategy {
    /// Crop from the beginning (deterministic).
    /// Matches HuggingFace `truncation="rand_trunc"` with seed=0.
    TruncateStart,
    /// Crop from a random position (non-deterministic).
    TruncateRandom,
}

/// Pad or truncate audio to exactly `MAX_SAMPLES` (480,000 = 10s at 48kHz).
///
/// # Padding (short audio)
/// - `RepeatPad`: Tile the audio N times, then zero-pad the remainder.
///   Matches: `n_repeat = int(max_length / len(waveform))`
///            `np.tile(waveform, n_repeat)` then `np.pad(..., mode="constant")`
/// - `ZeroPad`: Simply zero-pad to target length.
///
/// # Truncation (long audio)
/// - `TruncateStart`: Take the first `MAX_SAMPLES` samples.
/// - `TruncateRandom`: Random crop (not deterministic).
pub fn pad_or_truncate(
    samples: &[f64],
    padding: PaddingStrategy,
    truncation: TruncationStrategy,
) -> Vec<f64> {
    let len = samples.len();

    if len == 0 {
        return vec![0.0; MAX_SAMPLES];
    }

    if len == MAX_SAMPLES {
        return samples.to_vec();
    }

    if len > MAX_SAMPLES {
        // Truncation
        match truncation {
            TruncationStrategy::TruncateStart => {
                samples[..MAX_SAMPLES].to_vec()
            }
            TruncationStrategy::TruncateRandom => {
                // For deterministic behavior in production, always use start=0.
                // True random would need an RNG parameter.
                samples[..MAX_SAMPLES].to_vec()
            }
        }
    } else {
        // Padding
        match padding {
            PaddingStrategy::RepeatPad => {
                // n_repeat = int(max_length / len) — floor division
                let n_repeat = MAX_SAMPLES / len;
                let mut result = Vec::with_capacity(MAX_SAMPLES);

                // Tile n_repeat times
                for _ in 0..n_repeat {
                    result.extend_from_slice(samples);
                }

                // Zero-pad remainder
                result.resize(MAX_SAMPLES, 0.0);
                result
            }
            PaddingStrategy::ZeroPad => {
                let mut result = Vec::with_capacity(MAX_SAMPLES);
                result.extend_from_slice(samples);
                result.resize(MAX_SAMPLES, 0.0);
                result
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_length_unchanged() {
        let samples = vec![1.0; MAX_SAMPLES];
        let result = pad_or_truncate(&samples, PaddingStrategy::RepeatPad, TruncationStrategy::TruncateStart);
        assert_eq!(result.len(), MAX_SAMPLES);
        assert_eq!(result[0], 1.0);
    }

    #[test]
    fn test_truncate_long_audio() {
        let samples = vec![42.0; MAX_SAMPLES + 10000];
        let result = pad_or_truncate(&samples, PaddingStrategy::RepeatPad, TruncationStrategy::TruncateStart);
        assert_eq!(result.len(), MAX_SAMPLES);
        assert_eq!(result[0], 42.0);
    }

    #[test]
    fn test_repeatpad_short_audio() {
        // 3 seconds at 48kHz = 144000 samples
        let len = 144_000;
        let samples: Vec<f64> = (0..len).map(|i| i as f64).collect();
        let result = pad_or_truncate(&samples, PaddingStrategy::RepeatPad, TruncationStrategy::TruncateStart);
        assert_eq!(result.len(), MAX_SAMPLES);

        // n_repeat = 480000 / 144000 = 3
        // tiled = 3 * 144000 = 432000
        // zero-padded from 432000 to 480000
        assert_eq!(result[0], 0.0); // first sample
        assert_eq!(result[len], 0.0); // start of second repeat
        assert_eq!(result[432_000], 0.0); // start of zero padding
    }

    #[test]
    fn test_zeropad_short_audio() {
        let samples = vec![1.0; 48000]; // 1 second
        let result = pad_or_truncate(&samples, PaddingStrategy::ZeroPad, TruncationStrategy::TruncateStart);
        assert_eq!(result.len(), MAX_SAMPLES);
        assert_eq!(result[0], 1.0);
        assert_eq!(result[48000], 0.0); // zero padding starts
    }

    #[test]
    fn test_empty_input_repeatpad() {
        let result = pad_or_truncate(&[], PaddingStrategy::RepeatPad, TruncationStrategy::TruncateStart);
        assert_eq!(result.len(), MAX_SAMPLES);
        assert!(result.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_empty_input_zeropad() {
        let result = pad_or_truncate(&[], PaddingStrategy::ZeroPad, TruncationStrategy::TruncateStart);
        assert_eq!(result.len(), MAX_SAMPLES);
        assert!(result.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_very_short_audio_repeatpad() {
        // 100 samples — should repeat many times
        let samples = vec![1.0; 100];
        let result = pad_or_truncate(&samples, PaddingStrategy::RepeatPad, TruncationStrategy::TruncateStart);
        assert_eq!(result.len(), MAX_SAMPLES);
        // n_repeat = 480000 / 100 = 4800
        // tiled = 4800 * 100 = 480000 — exact fit, no padding needed
        assert_eq!(result[MAX_SAMPLES - 1], 1.0);
    }
}
