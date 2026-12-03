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
def _default_model_path():
    here = Path(__file__).resolve().parent
    # In the Modal container this file sits at /root next to models/; locally it sits in modal_api/.
    for root in (here, here.parent):
        path = root / "models" / "final_model.joblib"
        if path.exists():
            return path
    return here.parent / "models" / "final_model.joblib"


MODEL_PATH = Path(os.environ.get("VISHING_MODEL") or _default_model_path())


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
    """Return (label, fake_share, score, threshold, info). Label is "fake" or "real".

    score is the classifier's raw decision score (higher = more likely fake) and
    score >= threshold means fake. fake_share squashes the distance from the
    threshold into 0-1 for display (0.5 = right at the cut-off); it is not a
    calibrated probability.
    """
    bundle, layer, extractor, w2v = _load()
    clip = load_clip(path)
    inputs = extractor([clip], sampling_rate=SAMPLE_RATE, return_tensors="pt")
    hidden = w2v(inputs.input_values, output_hidden_states=True).hidden_states[layer]
    x = hidden.mean(dim=1).numpy()  # 1 x 768
    model = bundle["model"]
    threshold = float(model.threshold)
    score = float(model.estimator_.decision_function(x)[0])
    label = "fake" if int(model.predict(x)[0]) == 1 else "real"
    fake_share = float(1 / (1 + np.exp(-2 * (score - threshold))))
    info = f'{bundle.get("model_name", "model")} on {bundle["feature_set"]}'
    return label, fake_share, score, threshold, info
