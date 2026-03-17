//! ONNX model session management and HuggingFace Hub downloading.

use std::path::{Path, PathBuf};

use ort::session::Session;

use crate::error::{ClapError, Result};

/// Default HuggingFace model repository for CLAP ONNX models.
pub const DEFAULT_REPO: &str = "Xenova/clap-htsat-unfused";

/// ONNX model filenames within the repository.
pub const AUDIO_MODEL_FILE: &str = "onnx/audio_model_quantized.onnx";
pub const TEXT_MODEL_FILE: &str = "onnx/text_model_quantized.onnx";

/// Embedding dimension produced by CLAP models.
pub const EMBED_DIM: usize = 512;

/// Load an ONNX session from a file path.
pub fn load_session(model_path: &Path) -> Result<Session> {
    if !model_path.exists() {
        return Err(ClapError::ModelNotFound(model_path.to_path_buf()));
    }

    let session = Session::builder()
        .map_err(|e| ClapError::Model(format!("session builder: {e}")))?
        .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
        .map_err(|e| ClapError::Model(format!("optimization level: {e}")))?
        .commit_from_file(model_path)
        .map_err(|e| ClapError::Model(format!("load model {}: {e}", model_path.display())))?;

    Ok(session)
}

/// Resolve model file paths.
///
/// If `model_path` is a directory, looks for ONNX files inside it.
/// If `model_path` is a HuggingFace repo ID (e.g., "Xenova/clap-htsat-unfused"),
/// downloads models from the Hub.
pub fn resolve_model_paths(model_path: &str) -> Result<ModelPaths> {
    let path = Path::new(model_path);

    // Check if it's a local directory with ONNX files
    if path.is_dir() {
        let audio = path.join(AUDIO_MODEL_FILE);
        let text = path.join(TEXT_MODEL_FILE);

        // Also check without the onnx/ prefix
        let audio = if audio.exists() {
            audio
        } else {
            let alt = path.join("audio_model_quantized.onnx");
            if alt.exists() {
                alt
            } else {
                return Err(ClapError::ModelNotFound(audio));
            }
        };

        let text = if text.exists() {
            text
        } else {
            let alt = path.join("text_model_quantized.onnx");
            if alt.exists() {
                alt
            } else {
                return Err(ClapError::ModelNotFound(text));
            }
        };

        let tokenizer = path.join("tokenizer.json");
        if !tokenizer.exists() {
            return Err(ClapError::ModelNotFound(tokenizer));
        }

        return Ok(ModelPaths {
            audio_model: audio,
            text_model: text,
            tokenizer: tokenizer,
        });
    }

    // Check if it's a direct path to an ONNX file
    if path.is_file() {
        return Err(ClapError::Model(
            "Expected a directory or HuggingFace repo ID, not a single file".into(),
        ));
    }

    // Assume it's a HuggingFace repo ID — download models
    #[cfg(feature = "download")]
    {
        download_from_hub(model_path)
    }

    #[cfg(not(feature = "download"))]
    {
        Err(ClapError::Download(format!(
            "Model path '{model_path}' not found locally. Enable the 'download' feature to download from HuggingFace Hub."
        )))
    }
}

/// Download model files from HuggingFace Hub.
#[cfg(feature = "download")]
fn download_from_hub(repo_id: &str) -> Result<ModelPaths> {
    use hf_hub::api::sync::Api;

    let api = Api::new().map_err(|e| ClapError::Download(format!("HF Hub API init: {e}")))?;
    let repo = api.model(repo_id.to_string());

    let audio_model = repo
        .get(AUDIO_MODEL_FILE)
        .map_err(|e| ClapError::Download(format!("download audio model: {e}")))?;

    let text_model = repo
        .get(TEXT_MODEL_FILE)
        .map_err(|e| ClapError::Download(format!("download text model: {e}")))?;

    let tokenizer = repo
        .get("tokenizer.json")
        .map_err(|e| ClapError::Download(format!("download tokenizer: {e}")))?;

    Ok(ModelPaths {
        audio_model,
        text_model,
        tokenizer,
    })
}

/// Paths to the three required model files.
#[derive(Debug, Clone)]
pub struct ModelPaths {
    pub audio_model: PathBuf,
    pub text_model: PathBuf,
    pub tokenizer: PathBuf,
}

/// L2-normalize a vector in place.
///
/// CRITICAL: The ONNX models (ClapAudioModelWithProjection, ClapTextModelWithProjection)
/// do NOT L2-normalize their output. Normalization is only done in ClapModel.get_audio_features()
/// and ClapModel.forward(), which are separate classes not included in the ONNX export.
/// The caller MUST normalize after inference.
#[inline]
pub fn l2_normalize(embedding: &mut [f32]) {
    let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > f32::EPSILON {
        for x in embedding.iter_mut() {
            *x /= norm;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_l2_normalize() {
        let mut v = vec![3.0f32, 4.0];
        l2_normalize(&mut v);
        assert!((v[0] - 0.6).abs() < 1e-6);
        assert!((v[1] - 0.8).abs() < 1e-6);
        // Check unit norm
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_l2_normalize_zero_vector() {
        let mut v = vec![0.0f32; 512];
        l2_normalize(&mut v); // Should not panic
        assert_eq!(v[0], 0.0);
    }

    #[test]
    fn test_l2_normalize_unit_vector() {
        let mut v = vec![1.0f32, 0.0, 0.0];
        l2_normalize(&mut v);
        assert!((v[0] - 1.0).abs() < 1e-6);
    }
}
