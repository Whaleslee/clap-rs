# clap-embed-rs

Rust implementation of [CLAP](https://github.com/LAION-AI/CLAP) (Contrastive Language-Audio Pretraining) embeddings via ONNX Runtime.

Produces 512-dimensional audio and text embeddings via ONNX Runtime that are numerically equivalent to the Python HuggingFace transformers `ClapModel` ([laion/clap-htsat-unfused](https://huggingface.co/laion/clap-htsat-unfused)). Audio and text embeddings live in the same vector space, enabling cross-modal similarity search.

## Features

- **Audio embedding**: Embed WAV, MP3, FLAC, OGG, AAC files into 512-dim vectors
- **Text embedding**: Embed text queries into the same 512-dim vector space
- **Cross-modal search**: Find audio clips matching text queries (e.g., "dog barking")
- **Pure Rust preprocessing**: Slaney mel filterbank, STFT, power-to-dB — no Python dependency
- **ONNX Runtime inference**: GPU acceleration via DirectML (Windows), CoreML (macOS), CUDA
- **HuggingFace Hub**: Auto-downloads models (~161 MB quantized) on first use

## Quick Start

```rust
use clap_embed::ClapEmbed;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Load model (downloads ~161 MB on first run)
    let mut clap = ClapEmbed::new("Xenova/clap-htsat-unfused")?;

    // Embed audio
    let audio_emb = clap.embed_audio_file("dog_bark.wav")?;

    // Embed text
    let text_emb = clap.embed_text("the sound of a dog barking")?;

    // Cross-modal similarity (dot product of L2-normalized vectors)
    let score = ClapEmbed::similarity(&audio_emb, &text_emb);
    println!("Similarity: {score:.4}");

    Ok(())
}
```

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
text → RoBERTa BPE tokenizer → input_ids + attention_mask
  → ONNX text model (RoBERTa-base) → 512-dim → L2-normalize
```

### Important: L2 Normalization

The ONNX models (`audio_model.onnx`, `text_model.onnx`) are exported from `ClapAudioModelWithProjection` and `ClapTextModelWithProjection`, which output **raw** projected embeddings without L2 normalization. This crate handles normalization automatically after inference.

## Dependencies

| Crate | Purpose |
|-------|---------|
| `ort` | ONNX Runtime inference |
| `symphonia` | Pure Rust audio decoding (WAV/MP3/FLAC/OGG/AAC) |
| `rubato` | High-quality FFT-based resampling |
| `rustfft` | FFT for STFT computation |
| `ndarray` | Matrix operations for mel filterbank |
| `tokenizers` | RoBERTa BPE tokenizer |
| `hf-hub` | HuggingFace Hub model downloading |

## GPU Acceleration

Enable GPU features in `Cargo.toml`:

```toml
# Windows
clap-embed = { version = "0.1", features = ["directml"] }

# macOS
clap-embed = { version = "0.1", features = ["coreml"] }

# NVIDIA
clap-embed = { version = "0.1", features = ["cuda"] }
```

## Preprocessing Fidelity

The mel spectrogram preprocessing faithfully reproduces the HuggingFace `ClapFeatureExtractor` pipeline:

- **Slaney mel scale** (linear below 1kHz, logarithmic above) — not HTK
- **Slaney normalization** (each filter divided by bandwidth)
- **Periodic Hann window** (N+1 points, truncated to N)
- **Reflect padding** for STFT center alignment
- **Float64 intermediate computation** for numerical accuracy
- **RepeatPad** for short audio, deterministic truncation for long audio

Parameters match `clap-htsat-unfused` preprocessor_config.json:
- `frequency_min=50`, `frequency_max=14000`, `sampling_rate=48000`
- `hop_length=480`, `fft_window_size=1024`, `feature_size=64`
- `truncation="rand_trunc"`, `padding="repeatpad"`

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
- MIT License ([LICENSE-MIT](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.
