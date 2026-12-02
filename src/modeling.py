"""Shared helpers for training and scoring the models (notebooks 05 onward).

Keeps the feature sets, the EER metric and the saved-model files the same in
every notebook that trains, tunes or scores a model.
"""

import joblib
import numpy as np
from sklearn.metrics import det_curve

from config import CLIP_SECONDS, MODELS_DIR
from data import load_features

REAL, FAKE = 0, 1

# Best Wav2Vec2 layers from notebook 04 (mean pooling over time)
W2V_LAYERS = (5, 9, 10)

# Best tuned pipeline per (model name, feature set), saved by notebook 05
BEST_MODELS_FILE = MODELS_DIR / "best_models.joblib"

# Best models with each chosen cut-off applied (FixedThresholdClassifier), per
# (model name, feature set, cut-off), saved by notebook 06
CUTOFF_MODELS_FILE = MODELS_DIR / "cutoff_models.joblib"

# The single best deployment model (EER cut-off) and its final-test metrics,
# saved by notebook 07
FINAL_MODEL_FILE = MODELS_DIR / "final_model.joblib"


def lfcc_summary(x):
    """Mean and std over time of each LFCC coefficient: (clips, 20, frames) -> (clips, 40)."""
    return np.concatenate([x.mean(axis=2), x.std(axis=2)], axis=1)


def load_feature_sets(split, seconds=CLIP_SECONDS):
    """The feature sets the models use, for one split (train, dev or final test).

    Returns (x, labels): x maps a feature-set name ("lfcc", "w2v layer 5", ...) to a
    clips x numbers array, all in the same clip order as `labels` (0 = real, 1 = fake).
    """
    lfcc, table = load_features("lfcc", split, seconds)
    x = {"lfcc": lfcc_summary(lfcc)}
    for layer in W2V_LAYERS:
        x[f"w2v layer {layer}"], _ = load_features("w2v_base", split, seconds, stat="mean", layer=layer)
    for name, feats in x.items():
        assert np.isfinite(feats).all(), f"{split} {name}: NaN or infinite values"
    return x, table["label"].to_numpy()


def eer_point(y_true, score):
    """Equal Error Rate and the score cut-off where it happens (score >= cut-off = fake).

    Fake is the positive class (higher score = more likely fake). The EER is the error
    rate at the cut-off where the share of real clips called fake (fpr) equals the share
    of fake clips called real (fnr). scikit-learn has no EER metric.
    """
    fpr, fnr, thresholds = det_curve(y_true, score, drop_intermediate=False)
    i = np.nanargmin(np.abs(fnr - fpr))
    return (fpr[i] + fnr[i]) / 2, thresholds[i]


def eer(y_true, score):
    """Equal Error Rate only."""
    return eer_point(y_true, score)[0]


def save_models(models, path=BEST_MODELS_FILE):
    """Save a dict of fitted models (keyed by model name, feature set, ...) to `path`."""
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(models, path)


def load_models(path=BEST_MODELS_FILE):
    """Load a dict of fitted models saved by save_models."""
    return joblib.load(path)


def save_final_model(bundle, path=FINAL_MODEL_FILE):
    """Save the chosen final model and the metadata notebook 07 reports."""
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, path)


def load_final_model(path=FINAL_MODEL_FILE):
    """Load the bundle written by save_final_model."""
    return joblib.load(path)
