//! STFT and log-mel spectrogram computation.
//!
//! Faithfully reproduces the HuggingFace `audio_utils.spectrogram()` function
//! with `center=True`, `pad_mode="reflect"`, `power=2.0`, `log_mel="dB"`.
//! All intermediate computation is in f64 for numerical accuracy.

use ndarray::Array2;
use rustfft::{num_complex::Complex, FftPlanner};

use crate::mel;

/// CLAP STFT / spectrogram parameters.
pub const FFT_SIZE: usize = 1024;
pub const HOP_LENGTH: usize = 480;
pub const MAX_SAMPLES: usize = 480_000; // 10 seconds at 48kHz
pub const NUM_FRAMES: usize = 1001; // 1 + (480000 / 480)

/// Build a periodic Hann window of length `n`.
///
/// Periodic Hann: compute N+1 points, drop the last one.
/// Matches `np.hanning` / `window_function("hann", periodic=True)`.
pub fn hann_window(n: usize) -> Vec<f64> {
    let full_len = n + 1;
    (0..n)
        .map(|i| {
            0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / full_len as f64).cos())
        })
        .collect()
}

/// Reflect-pad a signal.
///
/// Mirrors the signal at boundaries, matching `np.pad(x, (left, right), mode="reflect")`.
pub fn reflect_pad(signal: &[f64], pad_left: usize, pad_right: usize) -> Vec<f64> {
    let n = signal.len();
    assert!(n > 1, "Signal must have at least 2 samples for reflect padding");
    assert!(
        pad_left < n && pad_right < n,
        "Pad size must be less than signal length for reflect mode"
    );

    let mut padded = Vec::with_capacity(pad_left + n + pad_right);

    // Left padding: reflect from signal[1..=pad_left]
    for i in (1..=pad_left).rev() {
        padded.push(signal[i]);
    }

    // Original signal
    padded.extend_from_slice(signal);

    // Right padding: reflect from signal[n-2..] backwards
    for i in 1..=pad_right {
        padded.push(signal[n - 1 - i]);
    }

    padded
}

/// Compute the Short-Time Fourier Transform.
///
/// Returns the power spectrogram of shape `(num_frames, num_frequency_bins)`.
/// All computation is in f64 for numerical accuracy.
///
/// # Parameters
/// - `waveform`: Audio samples in f64 (should be exactly `MAX_SAMPLES = 480000`).
/// - `window`: Hann window of length `FFT_SIZE`.
///
/// # Returns
/// Power spectrogram `(num_frames, 513)` in f64.
pub fn stft_power(waveform: &[f64], window: &[f64]) -> Array2<f64> {
    assert_eq!(window.len(), FFT_SIZE);

    // Step 1: Center padding with reflect mode
    let pad_size = FFT_SIZE / 2; // 512
    let padded = reflect_pad(waveform, pad_size, pad_size);
    let padded_len = padded.len();

    // Step 2: Compute number of frames
    let num_frames = 1 + (padded_len - FFT_SIZE) / HOP_LENGTH;

    // Step 3: Set up FFT
    let num_freq_bins = FFT_SIZE / 2 + 1; // 513
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(FFT_SIZE);

    let mut power_spec = Array2::<f64>::zeros((num_frames, num_freq_bins));

    // Step 4: Process each frame
    let mut buffer = vec![Complex::new(0.0, 0.0); FFT_SIZE];

    for frame_idx in 0..num_frames {
        let start = frame_idx * HOP_LENGTH;

        // Fill buffer with windowed samples
        for i in 0..FFT_SIZE {
            buffer[i] = Complex::new(padded[start + i] * window[i], 0.0);
        }

        // In-place FFT
        fft.process(&mut buffer);

        // Power spectrum: |X[k]|^2 for k = 0..num_freq_bins
        for k in 0..num_freq_bins {
            power_spec[[frame_idx, k]] = buffer[k].norm_sqr(); // re^2 + im^2
        }
    }

    power_spec
}

/// Compute log-mel spectrogram from a waveform.
///
/// This is the complete preprocessing pipeline for CLAP audio input:
/// 1. STFT with Hann window, reflect padding
/// 2. Power spectrum (|X|^2)
/// 3. Mel filtering with Slaney filterbank
/// 4. Power-to-dB conversion (10 * log10)
/// 5. Transpose to (num_frames, num_mel_bins)
/// 6. Cast to f32
///
/// # Parameters
/// - `waveform`: Audio samples in f64 (exactly 480000 samples).
/// - `mel_filterbank`: Precomputed Slaney mel filterbank of shape `(513, 64)`.
///
/// # Returns
/// Log-mel spectrogram of shape `(1001, 64)` in f32.
pub fn log_mel_spectrogram(waveform: &[f64], mel_filterbank: &Array2<f64>) -> Vec<f32> {
    let window = hann_window(FFT_SIZE);

    // STFT -> power spectrogram: (num_frames, 513)
    let power_spec = stft_power(waveform, &window);
    let num_frames = power_spec.nrows();

    // Mel filtering: mel_filters.T @ power_spec.T
    // mel_filterbank: (513, 64), transposed to (64, 513)
    // power_spec: (num_frames, 513), transposed to (513, num_frames)
    // Result: (64, num_frames)
    let mel_filterbank_t = mel_filterbank.t(); // (64, 513)
    let power_spec_t = power_spec.t(); // (513, num_frames)
    let mel_spec = mel_filterbank_t.dot(&power_spec_t); // (64, num_frames)

    // Clamp to minimum value and convert to dB
    let mel_floor: f64 = 1e-10;
    let num_mel = mel::NUM_MEL_FILTERS;

    // Output shape: (num_frames, 64) — transposed from (64, num_frames)
    let mut output = Vec::with_capacity(num_frames * num_mel);
    for frame in 0..num_frames {
        for mel_idx in 0..num_mel {
            let val = mel_spec[[mel_idx, frame]].max(mel_floor);
            let db = 10.0 * val.log10();
            output.push(db as f32);
        }
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hann_window_length() {
        let w = hann_window(1024);
        assert_eq!(w.len(), 1024);
    }

    #[test]
    fn test_hann_window_endpoints() {
        // Periodic Hann: first element should be ~0 (not exactly 0)
        let w = hann_window(1024);
        assert!(w[0].abs() < 1e-6, "First sample should be near zero");
        // Middle should be ~1
        assert!((w[512] - 1.0).abs() < 0.01, "Middle should be near 1.0");
    }

    #[test]
    fn test_reflect_pad_basic() {
        let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let padded = reflect_pad(&signal, 2, 2);
        // Left: [3, 2] + signal + Right: [4, 3]
        assert_eq!(padded, vec![3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0]);
    }

    #[test]
    fn test_stft_power_shape() {
        // 480000 samples -> 1001 frames after center padding
        let waveform = vec![0.0f64; MAX_SAMPLES];
        let window = hann_window(FFT_SIZE);
        let power = stft_power(&waveform, &window);
        assert_eq!(power.shape(), &[NUM_FRAMES, 513]);
    }

    #[test]
    fn test_stft_power_silence_is_zero() {
        let waveform = vec![0.0f64; MAX_SAMPLES];
        let window = hann_window(FFT_SIZE);
        let power = stft_power(&waveform, &window);
        for &val in power.iter() {
            assert!(val.abs() < 1e-20, "Power of silence should be ~0");
        }
    }

    #[test]
    fn test_log_mel_spectrogram_shape() {
        let waveform = vec![0.0f64; MAX_SAMPLES];
        let mel_fb = mel::clap_mel_filterbank();
        let log_mel = log_mel_spectrogram(&waveform, &mel_fb);
        assert_eq!(log_mel.len(), NUM_FRAMES * mel::NUM_MEL_FILTERS);
    }

    #[test]
    fn test_log_mel_sine_wave_has_energy() {
        // A 440 Hz sine wave should produce non-trivial spectrogram
        let waveform: Vec<f64> = (0..MAX_SAMPLES)
            .map(|i| {
                let t = i as f64 / mel::SAMPLING_RATE as f64;
                (2.0 * std::f64::consts::PI * 440.0 * t).sin()
            })
            .collect();
        let mel_fb = mel::clap_mel_filterbank();
        let log_mel = log_mel_spectrogram(&waveform, &mel_fb);

        // Should have some non-floor values
        let max_val = log_mel.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        assert!(max_val > -100.0, "Sine wave should produce energy, got max={max_val}");
    }
}
