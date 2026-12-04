"""Vishing detector as an HTTP API on Modal.

Deploy (from the project root):   modal deploy modal_api/modal_app.py
Try it locally without Modal:     python modal_api/modal_app.py   (serves on http://127.0.0.1:8000)

Endpoints:
    GET  /health    -> {"status": "ok"}
    POST /predict   -> multipart form with an audio file in the field "file"
                       returns {"label", "fake_share", "score", "threshold", "signal_strength", "model"}

See modal_api/README.md for details.
"""

import os
import tempfile
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # a few seconds of audio is well under 1 MB

# Browsers allowed to call the API. "*" is fine while developing; once the frontend has a
# fixed address, set ALLOWED_ORIGINS to it (comma separated), e.g. "https://our-ui.vercel.app".
# This module is imported twice: on the deployer's machine and again inside the container,
# where the deployer's environment isn't present. The value is baked into the image with
# .env() below, so the container sees the same setting the deployer gave.
ALLOWED_ORIGINS_RAW = os.environ.get("ALLOWED_ORIGINS", "*")
ALLOWED_ORIGINS = [o.strip() for o in ALLOWED_ORIGINS_RAW.split(",") if o.strip()] or ["*"]


def download_wav2vec2():
    """Runs once while the image is built, so the 360 MB model is baked into the image."""
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

    Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-base")
    Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")


image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libsndfile1", "ffmpeg")  # ffmpeg lets us read browser recordings (webm, mp4, ...)
    .pip_install(
        "torch",
        "transformers",
        "librosa",
        "soundfile",
        "numpy",
        "scikit-learn==1.9.1",  # must match the version the model was saved with
        "joblib",
        "fastapi[standard]",
        extra_index_url="https://download.pytorch.org/whl/cpu",  # small CPU-only PyTorch
    )
    .run_function(download_wav2vec2)
    .env({"ALLOWED_ORIGINS": ALLOWED_ORIGINS_RAW})  # local files below must stay last
    .add_local_file(HERE / "predict.py", "/root/predict.py")
    .add_local_file(ROOT / "models" / "final_model.joblib", "/root/models/final_model.joblib")
)

app = modal.App("vishing-detector", image=image)


def signal_strength(share):
    """Plain-language strength of the signal, from how far the score is from the cut-off."""
    sure = max(share, 1 - share)
    if sure < 0.65:
        return "Borderline"
    if sure < 0.90:
        return "Moderate"
    return "Strong"


def build_web_app():
    from fastapi import FastAPI, File, HTTPException, UploadFile
    from fastapi.middleware.cors import CORSMiddleware

    import predict as detector

    web = FastAPI(title="Vishing Detector API")
    web.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS,
                       allow_methods=["GET", "POST"], allow_headers=["*"])

    @web.get("/health")
    def health():
        return {"status": "ok"}

    @web.post("/predict")
    def predict(file: UploadFile = File(...)):
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if not data:
            raise HTTPException(400, "The uploaded file is empty.")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "The file is too large (limit 15 MB).")
        suffix = Path(file.filename or "").suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
            tmp.write(data)
            tmp.flush()
            try:
                label, share, score, threshold, info = detector.predict(tmp.name)
            except detector.SilentAudioError as exc:  # only the clip's fault; other errors fall through
                raise HTTPException(400, str(exc))
            except Exception as exc:
                raise HTTPException(422, f"Could not read this audio ({type(exc).__name__}). "
                                         "Try a wav, mp3, flac or m4a file.")
        return {
            "label": label,  # "real" or "fake"
            "fake_share": share,  # 0-1, 0.5 = right at the cut-off (not a calibrated probability)
            "score": score,  # classifier fake probability (0-1)
            "threshold": threshold,  # score >= threshold means fake
            "signal_strength": signal_strength(share),
            "model": info,
        }

    return web


# max_containers caps how many copies can run at once, which also caps how fast credits can burn.
@app.cls(cpu=2, memory=4096, max_containers=2, scaledown_window=120, timeout=120)
class Detector:
    @modal.enter()
    def load(self):
        import predict as detector

        detector._load()  # load Wav2Vec2 and the classifier once per container start

    @modal.asgi_app()
    def web(self):
        return build_web_app()


if __name__ == "__main__":
    # Local test server (needs modal_api/requirements.txt). Not used on Modal.
    import sys

    import uvicorn

    sys.path.insert(0, str(HERE))
    uvicorn.run(build_web_app(), host="127.0.0.1", port=8000)
