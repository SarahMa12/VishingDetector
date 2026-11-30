# VishingDetector

Detecting AI-generated voices and voice phishing (vishing) calls, using the ASVspoof 2019 and 2021 datasets.

Each clip is real ("bonafide") or fake ("spoof"). We train and tune on 2019 LA (Logical Access) and test on 2021 LA and DF (Deepfake). 2019 eval and all 2021 data stay untouched until the final test.

Every decision (features, layers, models, settings) is made on 2019 LA train and dev only. We never use the 2019 eval set for tuning. This is because our test set (2021 LA and DF) are built largely from the 2019 LA eval clips (sent through phone codecs, or compressed), so anything learned from 2019 eval leaks into both 2021 test sets.

## Repo Structure

```
VishingDetector/
  data/                          downloaded audio and labels (ignored by git)
  features/                      saved features (ignored by git)
  notebooks/
    01_eda.ipynb                 exploring the 2019 LA train and dev data
    02_feature_checks.ipynb      comparing real and fake on the extracted features
    03_feature_extraction.ipynb  ranking handcrafted features
    04_w2v_layers.ipynb          choosing the best Wav2Vec2 layers
    05_models.ipynb              training and tuning the models (LR baseline, RF, SVM, MLP)
  src/
    config.py                    paths and audio settings
    data.py                      reads label files, loads and trims clips
    download_data.py             downloads the datasets from Kaggle into data/
    features.py                  feature functions (MFCC, LFCC, log-mel, CQT, pitch, ...)
    extract.py                   batched, restartable feature extraction into features/
    extract_w2v.py               Wav2Vec2 feature extraction into features/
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
```

Useful options:

```
python src/extract.py --split dev --feature mfcc     # one feature only
python src/extract.py --split dev --seconds 3        # different clip length (default: 4)
python src/extract.py --split train --limit 100      # quick test on 100 random clips
python src/extract_w2v.py --split dev --batch-clips 8  # fewer clips at once if memory runs out
```
