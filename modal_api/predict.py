"""Score one audio file with the final model (Wav2Vec2 features -> classifier).

Mirrors the training pipeline: trim silence, repeat/cut to 4 s, run the frozen
facebook/wav2vec2-base, mean-pool one layer over time, then score with the saved
classifier. Kept free of the dataset code in src/ so the app deploys on its own.
"""

import os
import re
import shutil
import subprocess
import tempfile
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


SILENCE_PEAK = 1e-4  # below this the clip is treated as silent (about -80 dBFS)
# Only ~4 s after the leading silence is used, so don't decode hours of audio into memory.
MAX_DECODE_SECONDS = 60


class SilentAudioError(Exception):
    """The clip has no usable sound. The API reports this as the user's problem (400)."""


def _decode_with_ffmpeg(path):
    """Decode formats libsndfile can't read (m4a/aac/mp4/webm) to a float WAV.

    librosa 1.x only reads through soundfile, so ffmpeg (installed in the Modal image)
    is called directly. The sample rate and channels are left as they are, so librosa
    still does the resampling and mono mix, the same as in training.
    """
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not installed")
    out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    out.close()
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(path),
                        "-t", str(MAX_DECODE_SECONDS), "-vn", "-c:a", "pcm_f32le", out.name],
                       check=True, capture_output=True, timeout=60)
        y, _ = librosa.load(out.name, sr=SAMPLE_RATE, mono=True, duration=MAX_DECODE_SECONDS)
        return y
    finally:
        os.unlink(out.name)


def load_clip(path):
    """Same preprocessing as src/data.load_clip."""
    try:
        y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True, duration=MAX_DECODE_SECONDS)
    except Exception:
        y = _decode_with_ffmpeg(path)
    # trim() measures relative to the loudest frame, so an all-zero clip is never trimmed;
    # check the absolute level first.
    if len(y) == 0 or np.max(np.abs(y)) < SILENCE_PEAK:
        raise SilentAudioError("The audio is silent.")
    y, _ = librosa.effects.trim(y, top_db=TRIM_TOP_DB)
    if len(y) == 0:
        raise SilentAudioError("The audio is silent.")
    return np.resize(y, SAMPLE_RATE * CLIP_SECONDS).astype(np.float32)


def _score(estimator, x):
    """Fake-class score. The MLP has predict_proba; margin models (SVM, LR) have decision_function."""
    if hasattr(estimator, "predict_proba"):
        return float(estimator.predict_proba(x)[0, 1])
    return float(estimator.decision_function(x)[0])


def _gauge(score, threshold):
    """0-1 display value with 0.5 exactly at the cut-off."""
    if 0.0 <= threshold <= 1.0 and 0.0 <= score <= 1.0:  # probability scores
        if score < threshold:
            return score / (2 * threshold)
        return 0.5 + (score - threshold) / (2 * (1 - threshold)) if threshold < 1 else 1.0
    return float(1 / (1 + np.exp(-2 * (score - threshold))))  # unbounded margin scores


@torch.inference_mode()
def predict(path):
    """Return (label, fake_share, score, threshold, info). Label is "fake" or "real".

    score is the classifier's fake-class probability (0-1, higher = more likely
    fake) and score >= threshold means fake. fake_share rescales the score so that
    0.5 is exactly the cut-off (0 -> 0, threshold -> 0.5, 1 -> 1) for display; it
    is not a calibrated probability.
    """
    bundle, layer, extractor, w2v = _load()
    clip = load_clip(path)
    inputs = extractor([clip], sampling_rate=SAMPLE_RATE, return_tensors="pt")
    hidden = w2v(inputs.input_values, output_hidden_states=True).hidden_states[layer]
    x = hidden.mean(dim=1).numpy()  # 1 x 768
    model = bundle["model"]
    threshold = float(model.threshold)
    score = _score(model.estimator_, x)
    label = "fake" if int(model.predict(x)[0]) == 1 else "real"
    fake_share = _gauge(score, threshold)
    info = f'{bundle.get("model_name", "model")} on {bundle["feature_set"]}'
    return label, fake_share, score, threshold, info
