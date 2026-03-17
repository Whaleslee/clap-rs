//! Error types for clap-embed.

use std::path::PathBuf;

/// All errors produced by the clap-embed crate.
#[derive(Debug, thiserror::Error)]
pub enum ClapError {
    /// Failed to decode audio file.
    #[error("audio decode error: {0}")]
    AudioDecode(String),

    /// Failed to resample audio.
    #[error("resample error: {0}")]
    Resample(String),

    /// Spectrogram computation failed.
    #[error("spectrogram error: {0}")]
    Spectrogram(String),

    /// ONNX model loading or inference failed.
    #[error("model error: {0}")]
    Model(String),

    /// Tokenizer loading or encoding failed.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// File I/O error.
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },

    /// Model file not found.
    #[error("model file not found: {0}")]
    ModelNotFound(PathBuf),

    /// HuggingFace Hub download failed.
    #[error("download error: {0}")]
    Download(String),
}

impl<R: std::fmt::Debug> From<ort::Error<R>> for ClapError {
    fn from(e: ort::Error<R>) -> Self {
        ClapError::Model(format!("{e}"))
    }
}

/// Alias for `Result<T, ClapError>`.
pub type Result<T> = std::result::Result<T, ClapError>;
