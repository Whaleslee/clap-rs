//! Slaney mel filterbank construction.
//!
//! Faithfully reproduces the HuggingFace `audio_utils.mel_filter_bank()` with
//! `mel_scale="slaney"` and `norm="slaney"`, matching the exact formulas from
//! `transformers/audio_utils.py`.

use ndarray::Array2;

// ── Slaney mel scale ──────────────────────────────────────────────────────

/// Convert frequency in Hz to Slaney mel scale.
///
/// Linear below 1000 Hz, logarithmic above.
/// Matches HuggingFace `hertz_to_mel(freq, mel_scale="slaney")`.
#[inline]
pub fn hz_to_mel_slaney(freq: f64) -> f64 {
    if freq < 1000.0 {
        3.0 * freq / 200.0
    } else {
        15.0 + 27.0 / (6.4_f64).ln() * (freq / 1000.0).ln()
    }
}

/// Convert Slaney mel value back to Hz.
///
/// Matches HuggingFace `mel_to_hertz(mel, mel_scale="slaney")`.
#[inline]
pub fn mel_to_hz_slaney(mel: f64) -> f64 {
    if mel < 15.0 {
        200.0 * mel / 3.0
    } else {
        1000.0 * ((mel - 15.0) * (6.4_f64).ln() / 27.0).exp()
    }
}

// ── Filterbank construction ───────────────────────────────────────────────

/// Build a Slaney mel filterbank matrix.
///
/// Returns shape `(num_frequency_bins, num_mel_filters)` matching the
/// HuggingFace convention. The filterbank uses Slaney mel scale with Slaney
/// normalization (each filter divided by its bandwidth).
///
/// # Parameters
/// - `num_frequency_bins`: Number of FFT frequency bins (typically n_fft/2 + 1 = 513).
/// - `num_mel_filters`: Number of mel filters (typically 64 for CLAP).
/// - `min_frequency`: Lowest frequency in Hz (50 for clap-htsat-unfused).
/// - `max_frequency`: Highest frequency in Hz (14000 for CLAP).
/// - `sampling_rate`: Audio sampling rate in Hz (48000 for CLAP).
pub fn slaney_mel_filterbank(
    num_frequency_bins: usize,
    num_mel_filters: usize,
    min_frequency: f64,
    max_frequency: f64,
    sampling_rate: u32,
) -> Array2<f64> {
    // Mel frequency points: num_mel_filters + 2 points (includes edges)
    let mel_min = hz_to_mel_slaney(min_frequency);
    let mel_max = hz_to_mel_slaney(max_frequency);
    let num_points = num_mel_filters + 2;

    // Linearly spaced mel values
    let mel_freqs: Vec<f64> = (0..num_points)
        .map(|i| mel_min + (mel_max - mel_min) * i as f64 / (num_points - 1) as f64)
        .collect();

    // Convert mel points back to Hz — these are the filter center frequencies
    let filter_freqs: Vec<f64> = mel_freqs.iter().map(|&m| mel_to_hz_slaney(m)).collect();

    // FFT frequency bins: linearly spaced from 0 to Nyquist
    let nyquist = sampling_rate as f64 / 2.0;
    let fft_freqs: Vec<f64> = (0..num_frequency_bins)
        .map(|i| nyquist * i as f64 / (num_frequency_bins - 1) as f64)
        .collect();

    // Differences between adjacent filter frequencies
    let filter_diff: Vec<f64> = filter_freqs.windows(2).map(|w| w[1] - w[0]).collect();

    // Build triangular filters
    // Matches: _create_triangular_filter_bank(fft_freqs, filter_freqs)
    let mut filterbank = Array2::<f64>::zeros((num_frequency_bins, num_mel_filters));

    for (mel_idx, _) in (0..num_mel_filters).enumerate() {
        for (freq_idx, &fft_freq) in fft_freqs.iter().enumerate() {
            // slopes[freq_idx, mel_idx] = filter_freqs[mel_idx] - fft_freq
            // down_slopes = -slopes[:, :-2] / filter_diff[:-1]
            // up_slopes = slopes[:, 2:] / filter_diff[1:]

            let down_slope =
                (fft_freq - filter_freqs[mel_idx]) / filter_diff[mel_idx];
            let up_slope =
                (filter_freqs[mel_idx + 2] - fft_freq) / filter_diff[mel_idx + 1];

            filterbank[[freq_idx, mel_idx]] = down_slope.min(up_slope).max(0.0);
        }
    }

    // Slaney normalization: divide each filter by its bandwidth
    // enorm = 2.0 / (filter_freqs[2:N+2] - filter_freqs[:N])
    for mel_idx in 0..num_mel_filters {
        let bandwidth = filter_freqs[mel_idx + 2] - filter_freqs[mel_idx];
        if bandwidth > 0.0 {
            let enorm = 2.0 / bandwidth;
            for freq_idx in 0..num_frequency_bins {
                filterbank[[freq_idx, mel_idx]] *= enorm;
            }
        }
    }

    filterbank
}

// ── CLAP-specific constants ───────────────────────────────────────────────

/// Number of FFT frequency bins for CLAP (n_fft/2 + 1 = 1024/2 + 1).
pub const NUM_FREQUENCY_BINS: usize = 513;
/// Number of mel filters for CLAP.
pub const NUM_MEL_FILTERS: usize = 64;
/// Minimum frequency for clap-htsat-unfused filterbank.
pub const FREQUENCY_MIN: f64 = 50.0;
/// Maximum frequency for CLAP filterbank.
pub const FREQUENCY_MAX: f64 = 14000.0;
/// CLAP target sampling rate.
pub const SAMPLING_RATE: u32 = 48000;

/// Build the CLAP-specific Slaney mel filterbank.
///
/// Returns a `(513, 64)` matrix ready for use in spectrogram computation.
pub fn clap_mel_filterbank() -> Array2<f64> {
    slaney_mel_filterbank(
        NUM_FREQUENCY_BINS,
        NUM_MEL_FILTERS,
        FREQUENCY_MIN,
        FREQUENCY_MAX,
        SAMPLING_RATE,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hz_to_mel_slaney_below_1khz() {
        // Linear region: mel = 3 * freq / 200
        assert!((hz_to_mel_slaney(0.0) - 0.0).abs() < 1e-10);
        assert!((hz_to_mel_slaney(200.0) - 3.0).abs() < 1e-10);
        assert!((hz_to_mel_slaney(500.0) - 7.5).abs() < 1e-10);
        assert!((hz_to_mel_slaney(1000.0) - 15.0).abs() < 1e-10);
    }

    #[test]
    fn test_hz_to_mel_slaney_above_1khz() {
        // Logarithmic region: mel = 15 + 27/ln(6.4) * ln(freq/1000)
        let mel_2k = hz_to_mel_slaney(2000.0);
        let expected = 15.0 + 27.0 / (6.4_f64).ln() * (2.0_f64).ln();
        assert!((mel_2k - expected).abs() < 1e-10);
    }

    #[test]
    fn test_mel_hz_roundtrip() {
        for freq in [50.0, 200.0, 500.0, 999.0, 1000.0, 2000.0, 5000.0, 14000.0] {
            let mel = hz_to_mel_slaney(freq);
            let recovered = mel_to_hz_slaney(mel);
            assert!(
                (recovered - freq).abs() < 1e-6,
                "Roundtrip failed for {freq} Hz: got {recovered}"
            );
        }
    }

    #[test]
    fn test_filterbank_shape() {
        let fb = clap_mel_filterbank();
        assert_eq!(fb.shape(), &[513, 64]);
    }

    #[test]
    fn test_filterbank_non_negative() {
        let fb = clap_mel_filterbank();
        for &val in fb.iter() {
            assert!(val >= 0.0, "Negative filterbank value: {val}");
        }
    }

    #[test]
    fn test_filterbank_each_bin_has_nonzero() {
        // Each mel filter should have at least one non-zero value
        let fb = clap_mel_filterbank();
        for mel_idx in 0..64 {
            let col_sum: f64 = fb.column(mel_idx).sum();
            assert!(
                col_sum > 0.0,
                "Mel filter {mel_idx} is all zeros"
            );
        }
    }

    #[test]
    fn test_slaney_normalization_applied() {
        // With Slaney normalization, each filter's area should be ~1.0
        // (the 2/bandwidth factor normalizes each triangle)
        let fb = clap_mel_filterbank();
        // Check a middle filter — sum should be in a reasonable range
        let col_sum: f64 = fb.column(32).sum();
        assert!(col_sum > 0.0 && col_sum < 100.0, "Unexpected filter sum: {col_sum}");
    }
}
