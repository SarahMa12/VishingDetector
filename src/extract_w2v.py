"""Extract Wav2Vec2 vectors from ASVspoof clips and save them to ./features.

Usage (from the project root). Run it once for each set:
    python src/extract_w2v.py --split train
    python src/extract_w2v.py --split dev
    python src/extract_w2v.py --split eval       # 2019 LA eval
    python src/extract_w2v.py --split 2021_la
    python src/extract_w2v.py --split 2021_df

Each clip goes through the pretrained facebook/wav2vec2-base model (no training
here). For every layer output (13 layers, 768 numbers each) the script keeps the
average and the spread (standard deviation) over time. Options:
    --seconds N       clip length after trimming (default: CLIP_SECONDS in config.py)
    --batch-clips N   clips sent through the model at once (default: 32 on CUDA,
                      16 otherwise; try 8 if memory runs out)
    --limit N         only use N random clips, as a quick test. These are saved
                      apart from the full set, in a folder named <split>_nN

Example:
    python src/extract_w2v.py --split 2021_la --limit 200

Output: features/<seconds>s/<split>/w2v_base/batch_00000.npz, ...
Each file holds `mean` and `std` (clips x layers x 768, float16) and `files`
(clip names). Rows follow the order of the label file, BATCH_SIZE clips per file.

Safe to stop and re-run: batches that are already saved are skipped.
Uses CUDA when available, then Apple MPS, then CPU. Some 2021 FLACs fail in
libsndfile; data.load_clip falls back to miniaudio.
"""

import argparse
import time

import numpy as np
import torch
from tqdm import tqdm
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from config import CLIP_SECONDS, FEATURES_DIR, SAMPLE_RATE
from data import ALL_SPLITS, load_clip, load_split

BATCH_SIZE = 500  # clips per saved file, same as extract.py
MODEL = "facebook/wav2vec2-base"
FEATURE = "w2v_base"  # folder name under features/<seconds>s/<split>/


@torch.inference_mode()
def embed(clips, extractor, model, device):
    """Run a list of equal-length clips through the model.

    Returns (mean, std) over time, each a float32 array of clips x layers x hidden.
    """
    # The extractor scales each clip to average 0 and spread 1, as in pretraining.
    inputs = extractor(clips, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    out = model(inputs.input_values.to(device), output_hidden_states=True)
    h = torch.stack(out.hidden_states)  # layers x clips x time x hidden
    mean = h.mean(dim=2).permute(1, 0, 2)  # clips x layers x hidden
    std = h.std(dim=2).permute(1, 0, 2)
    return mean.cpu().numpy(), std.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", choices=ALL_SPLITS, required=True)
    parser.add_argument("--seconds", type=float, default=CLIP_SECONDS,
                        help="clip length after trimming (default: CLIP_SECONDS in config.py)")
    parser.add_argument("--batch-clips", type=int,
                        help="clips sent through the model at once (default: 32 on CUDA, 16 otherwise)")
    parser.add_argument("--limit", type=int, help="only use this many random clips (for testing)")
    args = parser.parse_args()

    df = load_split(args.split)
    split_name = args.split
    if args.limit:
        df = df.sample(args.limit, random_state=0).reset_index(drop=True)
        split_name += f"_n{args.limit}"

    out_dir = FEATURES_DIR / f"{args.seconds:g}s" / split_name / FEATURE
    n_batches = (len(df) + BATCH_SIZE - 1) // BATCH_SIZE

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    batch_clips = args.batch_clips or (32 if device == "cuda" else 16)
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL)
    model = Wav2Vec2Model.from_pretrained(MODEL).to(device).eval()  # float32

    print(f"{len(df):,} clips, {n_batches} batches, {batch_clips} clips/step, on {device}")
    print(f"saving to {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    for batch_idx in tqdm(range(n_batches), unit="batch"):
        final = out_dir / f"batch_{batch_idx:05d}.npz"
        if final.exists():
            continue

        chunk = df.iloc[batch_idx * BATCH_SIZE : (batch_idx + 1) * BATCH_SIZE]
        paths = chunk["path"].tolist()
        means, stds = [], []
        for i in range(0, len(paths), batch_clips):
            batch_paths = paths[i : i + batch_clips]
            try:
                clips = [load_clip(p, args.seconds) for p in batch_paths]
            except Exception as exc:
                raise RuntimeError(f"could not decode a clip in batch {batch_idx}") from exc
            mean, std = embed(clips, extractor, model, device)
            means.append(mean)
            stds.append(std)

        # Write to a temporary name first, so an interrupted run never leaves a half-written batch.
        tmp = final.with_name(final.stem + ".tmp.npz")
        np.savez(tmp,
                 mean=np.concatenate(means).astype(np.float16),
                 std=np.concatenate(stds).astype(np.float16),
                 files=np.array(chunk["file"].tolist()))
        tmp.replace(final)
    print(f"done in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
