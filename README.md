# clap-rs

Rust implementation of [LAION-AI/CLAP](https://github.com/LAION-AI/CLAP) (Contrastive Language-Audio Pretraining).

> **Note**: This is a Rust implementation of the LAION-AI CLAP audio-language model. It is **not** related to the [`clap`](https://github.com/clap-rs/clap) command-line argument parser.

Produces 512-dimensional audio and text embeddings via ONNX Runtime that are functionally equivalent to the Python HuggingFace transformers [`ClapModel`](https://huggingface.co/laion/clap-htsat-unfused). Audio and text embeddings share the same vector space, enabling cross-modal similarity search — search audio files with text queries like "dog barking" or "rain on a roof."

## Features

- **Audio embedding**: Embed WAV, MP3, FLAC, OGG, AAC files into 512-dim vectors
- **Text embedding**: Embed text queries into the same 512-dim vector space
- **Cross-modal search**: Find audio clips matching text queries
- **Pure Rust preprocessing**: Slaney mel filterbank, STFT, power-to-dB — no Python dependency
- **ONNX Runtime inference**: GPU acceleration via DirectML (Windows), CoreML (macOS), CUDA
- **HuggingFace Hub**: Auto-downloads models (~161 MB quantized) on first use

## Quick Start

```rust
use clap_rs::ClapEmbed;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut clap = ClapEmbed::new("Xenova/clap-htsat-unfused")?;

    let audio_emb = clap.embed_audio_file("dog_bark.wav")?;
    let text_emb = clap.embed_text("the sound of a dog barking")?;

    let score = ClapEmbed::similarity(&audio_emb, &text_emb);
    println!("Similarity: {score:.4}");

    Ok(())
}
```

## Validated Against Original

Cross-language validation against the Python [LAION-AI/CLAP](https://github.com/LAION-AI/CLAP) implementation:

| Component | Rust vs Python | Result |
|-----------|---------------|--------|
| Mel filterbank (513x64) | max absolute diff | **0.00** (bit-identical) |
| Mel spectrogram (1001x64) | cosine similarity | **0.995** |
| Text embedding (512-dim) | cosine similarity | **0.994** |
| Audio embedding (512-dim) | cosine similarity | **0.962** |
| Cross-modal ranking | score diff | **< 0.01** |

The mel filterbank is bit-identical. The small audio embedding gap comes from a precision difference in STFT computation (Rust uses f64 throughout; Python truncates to complex64 midway). See [Preprocessing Fidelity](#preprocessing-fidelity) for details.

## Architecture

### Audio Pipeline

```
audio file → symphonia (decode) → rubato (resample to 48kHz)
  → f64 conversion → repeat-pad/truncate to 10s
  → reflect-pad → STFT (1024 FFT, 480 hop, Hann window)
  → power spectrum → Slaney mel filterbank (64 bins, 50-14000 Hz)
  → power-to-dB → (1, 1, 1001, 64) tensor
  → ONNX audio model (HTS-AT) → 512-dim → L2-normalize
```

### Text Pipeline

```
text → RoBERTa BPE tokenizer → input_ids
  → ONNX text model (RoBERTa-base) → 512-dim → L2-normalize
```

### L2 Normalization

The Xenova ONNX models (`audio_model.onnx`, `text_model.onnx`) are exported from `ClapAudioModelWithProjection` and `ClapTextModelWithProjection`, which output raw projected embeddings without L2 normalization. This crate handles normalization automatically.

## Dependencies

| Crate | Purpose |
|-------|---------|
| [`ort`](https://crates.io/crates/ort) | ONNX Runtime inference |
| [`symphonia`](https://crates.io/crates/symphonia) | Pure Rust audio decoding (WAV/MP3/FLAC/OGG/AAC) |
| [`rubato`](https://crates.io/crates/rubato) | High-quality FFT-based resampling |
| [`rustfft`](https://crates.io/crates/rustfft) | FFT for STFT computation |
| [`ndarray`](https://crates.io/crates/ndarray) | Matrix operations for mel filterbank |
| [`tokenizers`](https://crates.io/crates/tokenizers) | RoBERTa BPE tokenizer |
| [`hf-hub`](https://crates.io/crates/hf-hub) | HuggingFace Hub model downloading |

## GPU Acceleration

```toml
# Windows
clap-rs = { version = "0.1", features = ["directml"] }

# macOS
clap-rs = { version = "0.1", features = ["coreml"] }

# NVIDIA
clap-rs = { version = "0.1", features = ["cuda"] }
```

## Preprocessing Fidelity

The mel spectrogram preprocessing faithfully reproduces the HuggingFace [`ClapFeatureExtractor`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/clap/feature_extraction_clap.py) pipeline:

- **Slaney mel scale** (linear below 1kHz, logarithmic above) — not HTK
- **Slaney normalization** (each filter divided by bandwidth)
- **Periodic Hann window** matching `np.hanning(N+1)[:-1]`
- **Reflect padding** for STFT center alignment
- **Float64 intermediate computation** (more precise than Python's complex64 intermediate)
- **RepeatPad** for short audio, deterministic truncation for long audio

Parameters match [`clap-htsat-unfused` preprocessor_config.json](https://huggingface.co/Xenova/clap-htsat-unfused/raw/main/preprocessor_config.json):

| Parameter | Value |
|-----------|-------|
| `frequency_min` | 50 Hz |
| `frequency_max` | 14000 Hz |
| `sampling_rate` | 48000 Hz |
| `hop_length` | 480 |
| `fft_window_size` | 1024 |
| `feature_size` | 64 mel bins |
| `truncation` | `rand_trunc` |
| `padding` | `repeatpad` |

## Validating Against Python

```bash
pip install transformers torch numpy onnxruntime
python scripts/generate_fixtures.py
cargo test --test validation -- --nocapture
```

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.

## Credits

Based on [LAION-AI/CLAP](https://github.com/LAION-AI/CLAP) (CC0-1.0). ONNX models from [Xenova/clap-htsat-unfused](https://huggingface.co/Xenova/clap-htsat-unfused).
