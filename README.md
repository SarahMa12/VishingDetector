# VishingDetector

Detecting AI-generated voices and voice phishing (vishing) calls, using the ASVspoof 2019 and 2021 datasets.

Each clip is real ("bonafide") or fake ("spoof"). We train and tune on 2019 LA (Logical Access) and test on 2021 LA and DF (Deepfake). 2019 eval and all 2021 data stay untouched until the final test.

Every decision (features, layers, models, settings) is made on 2019 LA train and dev only. We never use the 2019 eval set for tuning. This is because our test set (2021 LA and DF) are built largely from the 2019 LA eval clips (sent through phone codecs, or compressed), so anything learned from 2019 eval leaks into both 2021 test sets.

## Repo Structure

```
VishingDetector/
  data/                          downloaded audio and labels (ignored by git)
  features/                      saved features (ignored by git)
  models/                        best tuned models and their cut-offs (ignored by git)
  notebooks/
    01_eda.ipynb                 exploring the 2019 LA train and dev data
    02_feature_checks.ipynb      comparing real and fake on the extracted features
    03_feature_extraction.ipynb  ranking handcrafted features
    04_w2v_layers.ipynb          choosing the best Wav2Vec2 layers
    05_models.ipynb              training and tuning the models (LR baseline, RF, SVM, MLP)
    06_cutoffs.ipynb             choosing each model's classification cut-off on dev
    07_final_eval.ipynb          final test on 2019 LA eval, 2021 LA and 2021 DF
  src/
    config.py                    paths and audio settings
    data.py                      reads label files, loads and trims clips
    download_data.py             downloads the datasets from Kaggle into data/
    features.py                  feature functions (MFCC, LFCC, log-mel, CQT, pitch, ...)
    extract.py                   batched, restartable feature extraction into features/
    extract_w2v.py               Wav2Vec2 feature extraction into features/
    modeling.py                  model feature sets, EER, saving and loading models
  data_paths.json                where each dataset was saved (ignored by git)
  requirements.txt               pinned Python dependencies
```

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/download_data.py
```

The download is about 87 GB. Keep at least 100 GB free.

## Feature Extraction

Run from the project root, once for each split. Both scripts save into `features/<seconds>s/<split>/<feature>/` and can be stopped and re-run: batches that are already saved are skipped.

```
# Handcrafted features (MFCC, LFCC, log-mel, CQT, spectral, pitch, jitter/shimmer, noise)
python src/extract.py --split train
python src/extract.py --split dev

# Wav2Vec2 features (mean and std over time for all 13 layers)
python src/extract_w2v.py --split train
python src/extract_w2v.py --split dev

# Final-test features (run only after all tuning is finished)
python src/extract.py --split eval
python src/extract.py --split 2021_la
python src/extract.py --split 2021_df
python src/extract_w2v.py --split eval
python src/extract_w2v.py --split 2021_la
python src/extract_w2v.py --split 2021_df
```

The 2021 LA and DF files are read with `soundfile`, falling back to `miniaudio` for the roughly 43% of FLACs that libsndfile 1.2.2 cannot decode. The fallback produces the same samples as `soundfile` for files it can read. The downloaded 2021 DF dataset only contains parts 00-02, so `2021_df` covers 458,871 of the 611,829 protocol clips.

Useful options:

```
python src/extract.py --split dev --feature mfcc     # one feature only
python src/extract.py --split dev --seconds 3        # different clip length (default: 4)
python src/extract.py --split train --limit 100      # quick test on 100 random clips
python src/extract_w2v.py --split dev --batch-clips 8  # fewer clips at once if memory runs out
```

## Models

Four classifiers, each trained on 2019 LA train and tuned on 2019 LA dev:

| Model | Features |
|---|---|
| Logistic regression (baseline) | LFCC (mean and std over time, 40 numbers) |
| Random forest | Wav2Vec2 layers 5, 9 and 10, each on its own (mean over time, 768 numbers) |
| SVM (RBF kernel) | same |
| MLP | same |

Every model scales its features (fit on train only), balances the classes (train is about 9 fake : 1 real), and is tuned with `GridSearchCV` on a single train → dev split, keeping the setting with the lowest dev EER. Shared code is in `src/modeling.py`.

Run the notebooks in order:

1. `05_models.ipynb` tunes the models (about 25 minutes) and saves the best one per model and feature set to `models/best_models.joblib`.
2. `06_cutoffs.ipynb` chooses each model's classification cut-off on dev (about a minute) and saves the models with their cut-offs applied to `models/cutoff_models.joblib`.
3. `07_final_eval.ipynb` runs the final test and saves the best deployment model to `models/final_model.joblib`.

To use a saved model with its cut-off:

```python
from modeling import CUTOFF_MODELS_FILE, load_feature_sets, load_models

models = load_models(CUTOFF_MODELS_FILE)  # keys: (model, feature set, cut-off)
X, y = load_feature_sets("dev")
pred = models["SVM", "w2v layer 10", "EER"].predict(X["w2v layer 10"])  # 0 = real, 1 = fake
```

Current dev results (best layer; EER, and balanced accuracy at the EER cut-off):

| Model | Feature set | Dev EER | Balanced accuracy |
|---|---|---|---|
| MLP | w2v layer 10 | 1.25% | 98.75% |
| SVM | w2v layer 10 | 1.29% | 98.71% |
| Random forest | w2v layer 10 | 3.02% | 96.98% |
| Logistic regression | LFCC | 10.16% | 89.84% |

These are dev numbers used for tuning, so they are a little optimistic. The final test on 2019 LA eval, 2021 LA and 2021 DF has not been run yet.

## Final Test

After extracting the final-test features, run `07_final_eval.ipynb`. It scores all saved models on 2019 LA eval, 2021 LA and the available 2021 DF clips. For every model and Wav2Vec2 layer it reports EER, balanced accuracy, precision, recall, F1, AUROC, average precision, false positive/negative rates and confusion matrices. It then picks the winner by:

1. lowest equal-weight mean rank over EER, balanced accuracy, recall and F1 (mean over the three sets),
2. lower mean EER,
3. higher mean F1,
4. higher mean balanced accuracy.

Precision, AUROC and average precision are reported as diagnostics but are not weighted, because precision is near 99% for almost every model under the 9:1 class imbalance. The notebook also plots metric heatmaps, per-metric bar charts, confusion matrices, precision-recall curves, threshold sweeps and DET curves (including a detailed reading of the MLP / layer 5 DET curve).

The winner is saved to `models/final_model.joblib` as a bundle containing the thresholded model, model name, feature set, cut-off, threshold, final-test metrics and the selection rule. Load it with:

```python
from modeling import load_final_model, load_feature_sets

bundle = load_final_model()
X, y = load_feature_sets("2021_la")
pred = bundle["model"].predict(X[bundle["feature_set"]])  # 0 = real, 1 = fake
```
