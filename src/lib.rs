//! # clap-embed-rs
//!
//! Production-ready CLAP (Contrastive Language-Audio Pretraining) embeddings for Rust.
//!
//! Produces 512-dimensional audio and text embeddings that are numerically equivalent
//! to the Python HuggingFace transformers `ClapModel` (`laion/clap-htsat-unfused`).
//! Audio and text embeddings live in the same vector space, enabling cross-modal
//! similarity search (e.g., find audio clips matching a text query like "dog barking").
//!
//! ## Quick Start
//!
//! ```no_run
//! use clap_embed_rs::ClapEmbed;
//!
//! let mut clap = ClapEmbed::new("Xenova/clap-htsat-unfused").unwrap();
//!
//! // Embed audio
//! let audio_emb = clap.embed_audio_file("dog_bark.wav").unwrap();
//!
//! // Embed text
//! let text_emb = clap.embed_text("the sound of a dog barking").unwrap();
//!
//! // Cross-modal similarity
//! let score = ClapEmbed::similarity(&audio_emb, &text_emb);
//! println!("Similarity: {score:.4}");
//! ```
//!
//! ## Architecture
//!
//! - **Audio preprocessing**: Slaney mel filterbank (64 bins, 50-14000 Hz) → STFT
//!   (1024 FFT, 480 hop, Hann window) → power-to-dB → (1, 1, 1001, 64) tensor
//! - **Audio model**: HTS-AT (Swin Transformer) with projection to 512-dim
//! - **Text model**: RoBERTa-base with projection to 512-dim
//! - **Inference**: ONNX Runtime via the `ort` crate
//!
//! ## Important: L2 Normalization
//!
//! The ONNX models (`audio_model.onnx`, `text_model.onnx`) output **raw** projected
//! embeddings — they do NOT L2-normalize. This crate handles normalization automatically.

pub mod audio;
pub mod error;
pub mod mel;
pub mod model;
pub mod preprocessing;
pub mod spectrogram;

use std::path::Path;

use ort::session::Session;
use ort::value::Value;

use crate::error::{ClapError, Result};
use crate::model::EMBED_DIM;
use crate::preprocessing::{PaddingStrategy, TruncationStrategy};

/// CLAP embedding model.
///
/// Holds ONNX sessions for both audio and text encoders, plus the mel filterbank
/// and tokenizer. Thread-safe for single-threaded use per instance; wrap in
/// `Arc<Mutex<ClapEmbed>>` for concurrent access (required by DirectML on Windows).
pub struct ClapEmbed {
    audio_session: Session,
    text_session: Session,
    tokenizer: tokenizers::Tokenizer,
    mel_filterbank: ndarray::Array2<f64>,
    #[allow(dead_code)]
    hann_window: Vec<f64>,
    /// Padding strategy for short audio.
    pub padding: PaddingStrategy,
    /// Truncation strategy for long audio.
    pub truncation: TruncationStrategy,
}

impl ClapEmbed {
    /// Load CLAP model from a local directory or HuggingFace Hub repository.
    ///
    /// # Arguments
    /// - `model_path`: Either a local directory containing ONNX files,
    ///   or a HuggingFace repo ID like `"Xenova/clap-htsat-unfused"`.
    ///
    /// Downloads ~161 MB (quantized models) on first use when using a repo ID.
    pub fn new(model_path: &str) -> Result<Self> {
        let paths = model::resolve_model_paths(model_path)?;

        let audio_session = model::load_session(&paths.audio_model)?;
        let text_session = model::load_session(&paths.text_model)?;

        let tokenizer = tokenizers::Tokenizer::from_file(&paths.tokenizer)
            .map_err(|e| ClapError::Tokenizer(format!("load tokenizer: {e}")))?;

        let mel_filterbank = mel::clap_mel_filterbank();
        let hann_window = spectrogram::hann_window(spectrogram::FFT_SIZE);

        Ok(Self {
            audio_session,
            text_session,
            tokenizer,
            mel_filterbank,
            hann_window,
            padding: PaddingStrategy::RepeatPad,
            truncation: TruncationStrategy::TruncateStart,
        })
    }

    /// Embed raw audio samples.
    ///
    /// Accepts mono audio at any sample rate. Resamples to 48kHz internally.
    /// Returns a 512-dim L2-normalized embedding.
    pub fn embed_audio(&mut self, samples: &[f32], sample_rate: u32) -> Result<[f32; EMBED_DIM]> {
        // Step 1: Resample to 48kHz
        let resampled = audio::resample_to_48khz(samples, sample_rate)?;

        // Step 2: Convert to f64
        let samples_f64: Vec<f64> = resampled.iter().map(|&s| s as f64).collect();

        // Step 3: Pad or truncate to exactly 480,000 samples
        let padded =
            preprocessing::pad_or_truncate(&samples_f64, self.padding, self.truncation);

        // Step 4: Compute log-mel spectrogram → (1001, 64) f32
        let log_mel = spectrogram::log_mel_spectrogram(&padded, &self.mel_filterbank);

        // Step 5: Reshape to ONNX input: (1, 1, 1001, 64)
        self.run_audio_model(&log_mel)
    }

    /// Embed audio from a file path.
    ///
    /// Decodes WAV, MP3, FLAC, OGG/Vorbis, AAC, ALAC, AIFF.
    /// Returns a 512-dim L2-normalized embedding.
    pub fn embed_audio_file(&mut self, path: impl AsRef<Path>) -> Result<[f32; EMBED_DIM]> {
        let samples = audio::load_audio(path.as_ref())?;
        self.embed_audio(&samples, mel::SAMPLING_RATE)
    }

    /// Embed a text query.
    ///
    /// Returns a 512-dim L2-normalized embedding in the same vector space as audio
    /// embeddings, enabling cross-modal similarity search.
    pub fn embed_text(&mut self, text: &str) -> Result<[f32; EMBED_DIM]> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| ClapError::Tokenizer(format!("encode text: {e}")))?;

        let input_ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
        let attention_mask: Vec<i64> = encoding
            .get_attention_mask()
            .iter()
            .map(|&m| m as i64)
            .collect();

        let seq_len = input_ids.len();

        self.run_text_model(&input_ids, &attention_mask, seq_len)
    }

    /// Embed a batch of text queries.
    ///
    /// Returns a vector of 512-dim L2-normalized embeddings.
    pub fn embed_texts(&mut self, texts: &[&str]) -> Result<Vec<[f32; EMBED_DIM]>> {
        texts.iter().map(|text| self.embed_text(text)).collect()
    }

    /// Compute cosine similarity between two embeddings.
    ///
    /// Both embeddings must be L2-normalized (as returned by `embed_audio` and
    /// `embed_text`), in which case the dot product equals cosine similarity.
    pub fn similarity(a: &[f32; EMBED_DIM], b: &[f32; EMBED_DIM]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    /// Get the embedding dimension (always 512).
    pub fn dim(&self) -> usize {
        EMBED_DIM
    }

    // ── Private helpers ───────────────────────────────────────────────────

    /// Run audio ONNX model on a log-mel spectrogram.
    fn run_audio_model(&mut self, log_mel: &[f32]) -> Result<[f32; EMBED_DIM]> {
        let num_frames = spectrogram::NUM_FRAMES;
        let num_mel = mel::NUM_MEL_FILTERS;

        // Create input tensor: (1, 1, 1001, 64)
        let mel_shape: [usize; 4] = [1, 1, num_frames, num_mel];
        let mel_value = Value::from_array((mel_shape, log_mel.to_vec()))?;

        // is_longer tensor: (1, 1) — always false for unfused model
        // Use i64 zero since bool tensors can be tricky with ONNX
        let is_longer_value = Value::from_array(([1usize, 1], vec![0i64]))?;

        // Run inference
        let inputs = ort::inputs![mel_value, is_longer_value];
        let outputs = self.audio_session.run(inputs)?;

        // Extract embedding from first output
        extract_and_normalize(&outputs)
    }

    /// Run text ONNX model on tokenized input.
    fn run_text_model(
        &mut self,
        input_ids: &[i64],
        attention_mask: &[i64],
        seq_len: usize,
    ) -> Result<[f32; EMBED_DIM]> {
        let ids_value = Value::from_array(([1usize, seq_len], input_ids.to_vec()))?;
        let mask_value = Value::from_array(([1usize, seq_len], attention_mask.to_vec()))?;

        let inputs = ort::inputs![ids_value, mask_value];
        let outputs = self.text_session.run(inputs)?;

        extract_and_normalize(&outputs)
    }

}

/// Extract 512-dim embedding from ONNX output and L2-normalize.
fn extract_and_normalize(
    outputs: &ort::session::SessionOutputs<'_>,
) -> Result<[f32; EMBED_DIM]> {
    // Get the first output tensor
    let output_value = outputs
        .values()
        .next()
        .ok_or_else(|| ClapError::Model("no output tensor".into()))?;

    let (_shape, data): (&ort::tensor::Shape, &[f32]) = output_value
        .try_extract_tensor::<f32>()
        .map_err(|e| ClapError::Model(format!("extract tensor: {e}")))?;

    if data.len() < EMBED_DIM {
        return Err(ClapError::Model(format!(
            "output tensor has {} elements, expected at least {EMBED_DIM}",
            data.len()
        )));
    }

    // Take first EMBED_DIM elements (batch dim already flattened)
    let mut embedding = [0.0f32; EMBED_DIM];
    embedding.copy_from_slice(&data[..EMBED_DIM]);

    // CRITICAL: L2-normalize. The ONNX models do NOT normalize.
    // ClapAudioModelWithProjection and ClapTextModelWithProjection output raw
    // projected embeddings. Normalization is only in ClapModel.get_audio_features()
    // and ClapModel.forward(), which are separate classes not in the ONNX export.
    model::l2_normalize(&mut embedding);

    Ok(embedding)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_similarity_identical() {
        let a = [1.0f32 / (512.0f32).sqrt(); EMBED_DIM];
        let sim = ClapEmbed::similarity(&a, &a);
        assert!((sim - 1.0).abs() < 1e-4, "Self-similarity should be ~1.0, got {sim}");
    }

    #[test]
    fn test_similarity_orthogonal() {
        let mut a = [0.0f32; EMBED_DIM];
        let mut b = [0.0f32; EMBED_DIM];
        a[0] = 1.0;
        b[1] = 1.0;
        let sim = ClapEmbed::similarity(&a, &b);
        assert!(sim.abs() < 1e-6, "Orthogonal vectors should have ~0 similarity, got {sim}");
    }

    #[test]
    fn test_preprocessing_pipeline_shapes() {
        let mel_fb = mel::clap_mel_filterbank();
        assert_eq!(mel_fb.shape(), &[513, 64]);

        let window = spectrogram::hann_window(spectrogram::FFT_SIZE);
        assert_eq!(window.len(), 1024);

        // 1-second sine wave at 48kHz
        let samples: Vec<f64> = (0..48000)
            .map(|i| (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 48000.0).sin())
            .collect();

        let padded = preprocessing::pad_or_truncate(
            &samples,
            PaddingStrategy::RepeatPad,
            TruncationStrategy::TruncateStart,
        );
        assert_eq!(padded.len(), spectrogram::MAX_SAMPLES);

        let log_mel = spectrogram::log_mel_spectrogram(&padded, &mel_fb);
        assert_eq!(log_mel.len(), spectrogram::NUM_FRAMES * mel::NUM_MEL_FILTERS);
    }
}
