"""Score one audio file with the final model (Wav2Vec2 features -> classifier).

Mirrors the training pipeline: trim silence, repeat/cut to 4 s, run the frozen
facebook/wav2vec2-base, mean-pool one layer over time, then score with the saved
classifier. Kept free of the dataset code in src/ so the app deploys on its own.
"""

import os
import re
from functools import lru_cache
from pathlib import Path

import joblib
import librosa
import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

SAMPLE_RATE = 16000
CLIP_SECONDS = 4
TRIM_TOP_DB = 30
W2V_MODEL = "facebook/wav2vec2-base"

# Default: models/final_model.joblib (written by notebook 07). Override with VISHING_MODEL.
MODEL_PATH = Path(os.environ.get(
    "VISHING_MODEL", Path(__file__).resolve().parent.parent / "models" / "final_model.joblib"))


@lru_cache(maxsize=1)
def _load():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. Get final_model.joblib (made by "
            "notebook 07) and put it in models/, or set VISHING_MODEL.")
    bundle = joblib.load(MODEL_PATH)
    layer = int(re.search(r"layer (\d+)", bundle["feature_set"]).group(1))
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(W2V_MODEL)
    w2v = Wav2Vec2Model.from_pretrained(W2V_MODEL).eval()
    return bundle, layer, extractor, w2v


def load_clip(path):
    """Same preprocessing as src/data.load_clip."""
    y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    y, _ = librosa.effects.trim(y, top_db=TRIM_TOP_DB)
    if len(y) == 0:
        raise ValueError("The audio is silent.")
    return np.resize(y, SAMPLE_RATE * CLIP_SECONDS).astype(np.float32)


@torch.inference_mode()
def predict(path):
    """Return (label, score, threshold, info). Label is "fake" or "real".

    score is the model's fake-probability; score >= threshold means fake.
    """
    bundle, layer, extractor, w2v = _load()
    clip = load_clip(path)
    inputs = extractor([clip], sampling_rate=SAMPLE_RATE, return_tensors="pt")
    hidden = w2v(inputs.input_values, output_hidden_states=True).hidden_states[layer]
    x = hidden.mean(dim=1).numpy()  # 1 x 768
    model = bundle["model"]
    score = float(model.predict_proba(x)[0, 1])
    label = "fake" if int(model.predict(x)[0]) == 1 else "real"
    info = f'{bundle.get("model_name", "model")} on {bundle["feature_set"]}'
    return label, score, float(bundle.get("threshold", 0.5)), info
