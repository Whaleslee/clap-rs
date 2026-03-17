"""
Generate reference fixtures from the Python CLAP implementation.

Usage:
    pip install transformers torch numpy
    python scripts/generate_fixtures.py

Produces test fixtures in tests/fixtures/ for cross-language validation:
  - mel_filterbank.npy          — (513, 64) Slaney mel filterbank matrix
  - sine_440hz_1s_mel.npy       — (1, 1, 1001, 64) mel spectrogram of 440Hz sine
  - sine_440hz_1s_embed.npy     — (512,) audio embedding of 440Hz sine
  - silence_1s_mel.npy          — (1, 1, 1001, 64) mel spectrogram of silence
  - silence_1s_embed.npy        — (512,) audio embedding of silence
  - text_dog_embed.npy          — (512,) text embedding of "the sound of a dog barking"
  - text_rain_embed.npy         — (512,) text embedding of "rain falling on a roof"
  - cross_modal_scores.json     — cosine similarities between all pairs
"""

import json
import numpy as np
import torch
from pathlib import Path
from transformers import ClapModel, ClapProcessor

FIXTURE_DIR = Path(__file__).parent.parent / "tests" / "fixtures"
FIXTURE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "laion/clap-htsat-unfused"

print(f"Loading model: {MODEL_ID}")
model = ClapModel.from_pretrained(MODEL_ID)
processor = ClapProcessor.from_pretrained(MODEL_ID)
model.eval()

# ── 1. Mel filterbank matrix ──────────────────────────────────────────────

feature_extractor = processor.feature_extractor
mel_fb = feature_extractor.mel_filters_slaney  # (513, 64) — Slaney scale + norm
np.save(FIXTURE_DIR / "mel_filterbank.npy", mel_fb)
print(f"mel_filterbank: shape={mel_fb.shape}, dtype={mel_fb.dtype}")

# ── 2. Sine wave test (440Hz, 1 second at 48kHz) ──────────────────────────

sr = 48000
t = np.linspace(0, 1, sr, dtype=np.float32)
sine_wave = np.sin(2 * np.pi * 440 * t)

# Get mel spectrogram (before model inference)
sine_inputs = processor(audios=sine_wave, return_tensors="pt", sampling_rate=sr)
np.save(FIXTURE_DIR / "sine_440hz_1s_mel.npy", sine_inputs["input_features"].numpy())
print(f"sine_mel: shape={sine_inputs['input_features'].shape}")

# Get audio embedding
with torch.no_grad():
    sine_features = model.get_audio_features(**sine_inputs)
sine_embed = sine_features.numpy().flatten()
np.save(FIXTURE_DIR / "sine_440hz_1s_embed.npy", sine_embed)
print(f"sine_embed: shape={sine_embed.shape}, norm={np.linalg.norm(sine_embed):.6f}")

# ── 3. Silence test (1 second at 48kHz) ───────────────────────────────────

silence = np.zeros(sr, dtype=np.float32)
silence_inputs = processor(audios=silence, return_tensors="pt", sampling_rate=sr)
np.save(FIXTURE_DIR / "silence_1s_mel.npy", silence_inputs["input_features"].numpy())

with torch.no_grad():
    silence_features = model.get_audio_features(**silence_inputs)
silence_embed = silence_features.numpy().flatten()
np.save(FIXTURE_DIR / "silence_1s_embed.npy", silence_embed)
print(f"silence_embed: shape={silence_embed.shape}, norm={np.linalg.norm(silence_embed):.6f}")

# ── 4. Text embeddings ────────────────────────────────────────────────────

texts = [
    "the sound of a dog barking",
    "rain falling on a roof",
]

for text in texts:
    text_inputs = processor(text=[text], return_tensors="pt", padding=True)
    with torch.no_grad():
        text_features = model.get_text_features(**text_inputs)
    text_embed = text_features.numpy().flatten()
    slug = text.replace(" ", "_")[:30]
    np.save(FIXTURE_DIR / f"text_{slug}_embed.npy", text_embed)
    print(f"text '{text[:40]}': norm={np.linalg.norm(text_embed):.6f}")

# ── 5. Cross-modal similarity scores ──────────────────────────────────────

def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

scores = {
    "sine_vs_dog": cosine_sim(sine_embed, np.load(FIXTURE_DIR / "text_the_sound_of_a_dog_barking_embed.npy")),
    "sine_vs_rain": cosine_sim(sine_embed, np.load(FIXTURE_DIR / "text_rain_falling_on_a_roof_embed.npy")),
    "silence_vs_dog": cosine_sim(silence_embed, np.load(FIXTURE_DIR / "text_the_sound_of_a_dog_barking_embed.npy")),
    "sine_embed_norm": float(np.linalg.norm(sine_embed)),
    "silence_embed_norm": float(np.linalg.norm(silence_embed)),
}

with open(FIXTURE_DIR / "cross_modal_scores.json", "w") as f:
    json.dump(scores, f, indent=2)

print(f"\nCross-modal scores: {json.dumps(scores, indent=2)}")
print(f"\nFixtures written to: {FIXTURE_DIR}")
print("Run `cargo test --test validation` in clap-embed-rs to compare against these fixtures.")
