# clap-rs

Rust implementation of [LAION-AI/CLAP](https://github.com/LAION-AI/CLAP) (Contrastive Language-Audio Pretraining).

Embed audio and text into the same 512-dim vector space. Search audio files with text queries like "dog barking" or "rain on a roof."

## Usage

```rust
use clap_rs::ClapEmbed;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Downloads ~161 MB model on first run
    let mut clap = ClapEmbed::new("Xenova/clap-htsat-unfused")?;

    let audio_emb = clap.embed_audio_file("dog_bark.wav")?;
    let text_emb = clap.embed_text("the sound of a dog barking")?;

    let score = ClapEmbed::similarity(&audio_emb, &text_emb);
    println!("Similarity: {score:.4}");

    Ok(())
}
```

## Supported Formats

WAV, MP3, FLAC, OGG/Vorbis, AAC — decoded in pure Rust via [symphonia](https://crates.io/crates/symphonia). Audio is resampled to 48kHz automatically.

## GPU Acceleration

```toml
clap-rs = { version = "0.1", features = ["directml"] }  # Windows
clap-rs = { version = "0.1", features = ["coreml"] }     # macOS
clap-rs = { version = "0.1", features = ["cuda"] }       # NVIDIA
```

## API

```rust
// From raw samples (mono, any sample rate)
let emb = clap.embed_audio(&samples, sample_rate)?;

// From file
let emb = clap.embed_audio_file("audio.mp3")?;

// Text query (same vector space as audio)
let emb = clap.embed_text("thunder")?;

// Cosine similarity (embeddings are L2-normalized)
let score = ClapEmbed::similarity(&a, &b);
```

## Validation

Tested against the original Python [LAION-AI/CLAP](https://github.com/LAION-AI/CLAP):

| Component | Metric | Rust vs Python | Result |
|-----------|--------|---------------|--------|
| Mel filterbank (513x64) | max absolute diff | **0.00** | Bit-identical |
| Mel spectrogram (1001x64) | cosine similarity | **0.995** | Pass |
| Text embedding (512-dim) | cosine similarity | **0.994** | Pass |
| Audio embedding (512-dim) | cosine similarity | **0.962** | Pass |
| Cross-modal ranking | score diff | **< 0.01** | Pass |

```bash
# Reproduce validation
pip install transformers torch numpy onnxruntime
python scripts/generate_fixtures.py
cargo test --test validation -- --nocapture
```

## License

MIT OR Apache-2.0

## Credits

Based on [LAION-AI/CLAP](https://github.com/LAION-AI/CLAP) (CC0-1.0). ONNX models from [Xenova/clap-htsat-unfused](https://huggingface.co/Xenova/clap-htsat-unfused).
