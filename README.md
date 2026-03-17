# clap-rs

Rust implementation of [LAION-AI/CLAP](https://github.com/LAION-AI/CLAP) (Contrastive Language-Audio Pretraining).

Produces 512-dimensional audio and text embeddings via ONNX Runtime that are functionally equivalent to the Python HuggingFace transformers [`ClapModel`](https://huggingface.co/laion/clap-htsat-unfused). Audio and text embeddings share the same vector space, enabling cross-modal similarity search — search audio files with text queries like "dog barking" or "rain on a roof."

## Quick Start

```rust
use clap_rs::ClapEmbed;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Downloads ~161 MB on first run
    let mut clap = ClapEmbed::new("Xenova/clap-htsat-unfused")?;

    let audio_emb = clap.embed_audio_file("dog_bark.wav")?;
    let text_emb = clap.embed_text("the sound of a dog barking")?;

    let score = ClapEmbed::similarity(&audio_emb, &text_emb);
    println!("Similarity: {score:.4}");

    Ok(())
}
```

## Features

- Embed WAV, MP3, FLAC, OGG, AAC files into 512-dim vectors
- Embed text queries into the same vector space
- Pure Rust audio preprocessing — no Python dependency
- GPU acceleration via DirectML (Windows), CoreML (macOS), CUDA
- Auto-downloads models from HuggingFace Hub on first use

## GPU Acceleration

```toml
# Windows
clap-rs = { version = "0.1", features = ["directml"] }

# macOS
clap-rs = { version = "0.1", features = ["coreml"] }

# NVIDIA
clap-rs = { version = "0.1", features = ["cuda"] }
```

## Validated Against Original

Cross-language validation against the Python [LAION-AI/CLAP](https://github.com/LAION-AI/CLAP) implementation:

| Component | Metric | Result |
|-----------|--------|--------|
| Mel filterbank (513x64) | max absolute diff | **0.00** (bit-identical) |
| Mel spectrogram (1001x64) | cosine similarity | **0.995** |
| Text embedding (512-dim) | cosine similarity | **0.994** |
| Audio embedding (512-dim) | cosine similarity | **0.962** |
| Cross-modal ranking | score diff | **< 0.01** |

To reproduce:

```bash
pip install transformers torch numpy onnxruntime
python scripts/generate_fixtures.py
cargo test --test validation
```

## License

MIT OR Apache-2.0

## Credits

Based on [LAION-AI/CLAP](https://github.com/LAION-AI/CLAP) (CC0-1.0). ONNX models from [Xenova/clap-htsat-unfused](https://huggingface.co/Xenova/clap-htsat-unfused).
