# VishingDetector

Detecting AI-generated voices and voice phishing (vishing) calls, using the ASVspoof 2019 and 2021 datasets.

Each clip is real ("bonafide") or fake ("spoof"). We train and tune on 2019 LA (Logical Access) and test on 2021 LA and DF (Deepfake). 2019 eval and all 2021 data stay untouched until the final test.

Every decision (features, layers, models, settings) is made on 2019 LA train and dev only. We never use the 2019 eval set for tuning. This is because our test set (2021 LA and DF) are built largely from the 2019 LA eval clips (sent through phone codecs, or compressed), so anything learned from 2019 eval leaks into both 2021 test sets.

## Repo Structure

```
VishingDetector/
  data/                          downloaded audio and labels (ignored by git)
  features/                      saved features (ignored by git)
  app/                           Gradio demo app (app.py, predict.py, requirements.txt)
  models/                        tuned models; only final_model.joblib is committed (the rest is ignored)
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

After extracting the final-test features, run `07_final_eval.ipynb`. It scores all saved models on 2019 LA eval, 2021 LA and the available 2021 DF clips, then picks the winner by:

1. lowest mean EER across the three sets,
2. lowest mean rank across the three sets,
3. highest balanced accuracy at the dev EER cut-off.

The winner is saved to `models/final_model.joblib` as a bundle containing the thresholded model, model name, feature set, cut-off, threshold and final-test metrics. Load it with:

```python
from modeling import load_final_model, load_feature_sets

bundle = load_final_model()
X, y = load_feature_sets("2021_la")
pred = bundle["model"].predict(X[bundle["feature_set"]])  # 0 = real, 1 = fake
```

## Run the Demo App

A small web app that takes an audio clip (upload or microphone) and says whether the voice looks real or AI-generated. It uses the committed `models/final_model.joblib` (SVM on Wav2Vec2 layer 10), so you do not need the datasets or any feature extraction.

```
git clone https://github.com/SarahMa12/VishingDetector.git
cd VishingDetector
git checkout feat/ui               # only needed until this branch is merged into main
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r app/requirements.txt
python app/app.py
```

Then open http://127.0.0.1:7860 in your browser.

Notes:
- Tested with Python 3.11. The install is large (PyTorch), so it takes a few minutes.
- The first analysis downloads the pretrained `facebook/wav2vec2-base` model (about 360 MB) from the free Hugging Face model hub and caches it in `~/.cache/huggingface`. You do not need a Hugging Face account. It needs an internet connection once; after that the app works offline.
- The app scores about the first 4 seconds of the clip, after trimming silence.
- `scikit-learn` is pinned to the version the model was saved with. A different version may fail to load it.
- This is a research prototype. Its equal error rate is 11-17% on the 2021 test sets, so it makes mistakes, especially on phone-quality audio, new codecs or text-to-speech voices it was not trained on.
- To use a different model file, set `VISHING_MODEL=/path/to/model.joblib` before running.
