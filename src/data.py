"""Helpers for finding ASVspoof files, reading their labels, and loading clips.

Always load clips from the label files, not from a folder listing:
the 2019 dev and eval folders contain extra clips that have no label.
"""

import json
from functools import lru_cache
from pathlib import Path

import librosa
import miniaudio
import numpy as np
import pandas as pd
import soundfile as sf

from config import CLIP_SECONDS, DATA_PATHS_FILE, FEATURES_DIR, SAMPLE_RATE, TRIM_TOP_DB

REAL, FAKE = 0, 1

# 2019 LA split -> (folder name, label file name)
_LA_2019 = {
    "train": ("ASVspoof2019_LA_train", "ASVspoof2019.LA.cm.train.trn.txt"),
    "dev": ("ASVspoof2019_LA_dev", "ASVspoof2019.LA.cm.dev.trl.txt"),
    "eval": ("ASVspoof2019_LA_eval", "ASVspoof2019.LA.cm.eval.trl.txt"),
}

# Final-test splits. "eval" is 2019 LA eval; the other two are ASVspoof2021.
EVAL_SPLITS = ("eval", "2021_la", "2021_df")
ALL_SPLITS = ("train", "dev") + EVAL_SPLITS

# The 2021 protocol files list only clip names; labels and metadata are in the keys.
_2021_LA_COLUMNS = ["speaker", "file", "codec", "source", "system", "label", "trim", "phase"]
_2021_DF_COLUMNS = [
    "speaker", "file", "codec", "source", "system", "label", "trim", "phase",
    "attack", "team", "subteam", "subset", "split",
]


def dataset_paths():
    """Folders recorded by download_data.py: {"asvspoof2019": ..., "asvspoof2021": ...}."""
    return json.loads(DATA_PATHS_FILE.read_text())


def load_la_2019(split):
    """Read one 2019 LA split into a table.

    split: "train" or "dev". ("eval" works too, but it is kept for the
    final test only.)

    Columns: speaker, file, system (fake-making method, "-" for real),
    label (0 = real, 1 = fake), path (full path to the .flac file).
    """
    root = Path(dataset_paths()["asvspoof2019"]) / "LA" / "LA"
    folder, label_file = _LA_2019[split]

    rows = []
    with open(root / "ASVspoof2019_LA_cm_protocols" / label_file) as f:
        for line in f:
            speaker, name, _, system, label = line.split()
            rows.append((speaker, name, system, 0 if label == "bonafide" else 1))

    df = pd.DataFrame(rows, columns=["speaker", "file", "system", "label"])
    df["path"] = [str(root / folder / "flac" / f"{n}.flac") for n in df["file"]]
    return df


def _read_protocol(path):
    """Read the clip names from an ASVspoof protocol file, in protocol order."""
    return [line.split()[0] for line in path.read_text().splitlines() if line.strip()]


def _read_metadata(path, columns):
    return pd.read_csv(path, sep=r"\s+", header=None, names=columns)


def _join_eval_table(protocol, metadata, audio_paths):
    """Join protocol order, 2021 keys metadata and available audio paths."""
    meta = metadata.set_index("file")
    missing_meta = [f for f in protocol if f not in meta.index]
    assert not missing_meta, f"{len(missing_meta)} protocol clips are missing from the metadata"

    available = [f for f in protocol if f in audio_paths]
    table = meta.loc[available].reset_index()
    table["path"] = [str(audio_paths[f]) for f in available]
    table["label"] = table["label"].map({"bonafide": REAL, "spoof": FAKE}).astype(int)
    table.attrs["protocol_clips"] = len(protocol)
    table.attrs["skipped_audio"] = len(protocol) - len(available)
    return table


def load_la_2021():
    """Read the ASVspoof2021 LA eval set (all 181,566 clips)."""
    version = Path(dataset_paths()["asvspoof2021"])
    root = version / "ASVspoof2021_LA_eval" / "ASVspoof2021_LA_eval"
    protocol = _read_protocol(root / "ASVspoof2021.LA.cm.eval.trl.txt")
    metadata = _read_metadata(
        version / "LA-keys-full" / "keys" / "LA" / "CM" / "trial_metadata.txt",
        _2021_LA_COLUMNS,
    )
    audio = {p.stem: p for p in (root / "flac").glob("*.flac")}
    return _join_eval_table(protocol, metadata, audio)


@lru_cache(maxsize=None)
def _df_audio_map(version):
    """Map clip name -> path for every locally available DF audio part."""
    audio = {}
    for part in sorted(Path(version).glob("ASVspoof2021_DF_eval_part*")):
        flac_dir = part / "ASVspoof2021_DF_eval" / "flac"
        for path in flac_dir.glob("*.flac"):
            audio[path.stem] = path
    return audio


def load_df_2021():
    """Read the locally available ASVspoof2021 DF eval clips.

    Only parts 00-02 are present in the downloaded dataset. The function
    keeps protocol order and sets `attrs["skipped_audio"]` to the number of
    labelled clips whose part03 audio is missing.
    """
    version = Path(dataset_paths()["asvspoof2021"])
    part0 = version / "ASVspoof2021_DF_eval_part00" / "ASVspoof2021_DF_eval"
    protocol = _read_protocol(part0 / "ASVspoof2021.DF.cm.eval.trl.txt")
    metadata = _read_metadata(
        version / "DF-keys-full" / "keys" / "DF" / "CM" / "trial_metadata.txt",
        _2021_DF_COLUMNS,
    )
    return _join_eval_table(protocol, metadata, _df_audio_map(str(version)))


def load_split(split):
    """Load any train, dev or final-test split into a table."""
    if split in _LA_2019:
        return load_la_2019(split)
    if split == "2021_la":
        return load_la_2021()
    if split == "2021_df":
        return load_df_2021()
    raise ValueError(f"unknown split {split!r}; choose from {ALL_SPLITS}")


def read_audio(path):
    """Read a clip to 16 kHz mono float32, with a fallback for bad FLACs.

    libsndfile 1.2.2 fails on roughly 43% of the 2021 FLACs even though the
    files are valid. miniaudio decodes those files to the same samples as
    libsndfile does for the files it can read, so it is used only on failure.
    """
    try:
        y, sr = sf.read(path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SAMPLE_RATE:
            y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
    except Exception:
        decoded = miniaudio.decode_file(
            str(path),
            output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=1,
            sample_rate=SAMPLE_RATE,
        )
        y = np.frombuffer(decoded.samples, dtype=np.float32)
    return y.astype(np.float32, copy=False)


def load_clip(path, seconds=CLIP_SECONDS):
    """Read one clip, trim the silence at both ends, then fit it to `seconds`.

    Clips shorter than `seconds` are repeated, longer ones are cut. Every
    feature, notebook and test set must load clips through this function,
    so the trimming rule is the same everywhere.

    Returns a float32 array of seconds * SAMPLE_RATE samples.
    """
    y = read_audio(path)
    y, _ = librosa.effects.trim(y, top_db=TRIM_TOP_DB)
    return np.resize(y, int(seconds * SAMPLE_RATE))


def load_features(feature, split, seconds=CLIP_SECONDS, stat="mean", layer=None):
    """Join the saved batches of one feature for one split.

    For Wav2Vec2 vectors (feature "w2v_base", from extract_w2v.py), `stat`
    picks "mean" or "std" over time and `layer` picks one layer (0-12).
    With layer=None, every layer is kept: x is clips x 13 x 768.
    Other features ignore `stat` and `layer`.

    Returns (x, labels). `x` has one row per clip (float32), in the same
    order as `labels`, the table from load_split. Stops if the saved clip
    names do not match the split's label file.
    """
    def read(batch):
        if "x" in batch.files:
            return batch["x"]
        x = batch[stat]
        return x if layer is None else x[:, layer]

    folder = FEATURES_DIR / f"{seconds:g}s" / split / feature
    batch_paths = sorted(folder.glob("batch_?????.npz"))
    if not batch_paths:
        raise FileNotFoundError(f"no feature batches found in {folder}")

    total = 0
    shape = None
    for path in batch_paths:
        with np.load(path) as batch:
            arr = read(batch)
            total += arr.shape[0]
            if shape is None:
                shape = arr.shape[1:]

    x = np.empty((total,) + shape, dtype=np.float32)
    files = []
    offset = 0
    for path in batch_paths:
        with np.load(path) as batch:
            arr = np.asarray(read(batch), dtype=np.float32)
            n = arr.shape[0]
            x[offset:offset + n] = arr
            files.append(np.asarray(batch["files"]))
            offset += n

    files = np.concatenate(files)
    labels = load_split(split)
    assert np.array_equal(files, labels["file"].to_numpy()), f"{folder}: clips do not match the label file"
    return x, labels
