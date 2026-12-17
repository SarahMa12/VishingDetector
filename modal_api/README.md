# Vishing Detector API (Modal)

The model saved by the final eval (`models/final_model.joblib`) as a web API. A frontend sends an audio clip and gets back JSON saying whether the voice looks real or AI-generated. It runs on [Modal](https://modal.com), which starts a container when a request arrives and shuts it down when idle.

## Deploy

Run from the project root.

```
pip install modal
modal setup                          # opens a browser to log in or sign up (once)
modal deploy modal_api/modal_app.py
```

The deploy prints the API's public URL (something like `https://<workspace>--vishing-detector-detector-web.modal.run`). Give that URL to the frontend.

The first deploy takes several minutes because it builds the container and downloads Wav2Vec2 into it. Later deploys are much faster.

While developing, `modal serve modal_api/modal_app.py` gives a temporary URL that reloads when the file changes.

To try the API without Modal (`pip install -r modal_api/requirements.txt`):

```
python modal_api/modal_app.py        # http://127.0.0.1:8000
```

## API

### `GET /health`
Returns `{"status": "ok"}`. Useful to check that the API is up (and to wake it).

### `POST /predict`
Send a multipart form with the audio file in the field `file`. wav, mp3, flac, ogg and m4a work, and so do browser recordings (webm, mp4). Files up to 15 MB.

```
curl -X POST "$API_URL/predict" -F "file=@clip.wav"
```

Response:

```json
{
  "label": "real",
  "fake_share": 0.02,
  "score": -1.69,
  "threshold": 0.313,
  "signal_strength": "Strong",
  "model": "<model> on <feature set>"
}
```

| Field | Meaning |
|---|---|
| `label` | `"real"` or `"fake"` |
| `fake_share` | 0 to 1, a gauge value for the UI. 0.5 is exactly at the decision cut-off. **Not** a calibrated probability, so don't show it as "98% fake". |
| `score` | the model's raw decision score (higher means more likely fake). `score >= threshold` means fake |
| `threshold` | the cut-off (chosen at the equal-error-rate point on dev) |
| `signal_strength` | `"Borderline"`, `"Moderate"` or `"Strong"`, from how far the score is from the cut-off |
| `model` | the model and feature set in the saved bundle |

Errors come back as `{"detail": "..."}` with status 400 (empty or silent audio), 413 (too large) or 422 (couldn't read the audio).

### Calling it from a web page

```js
const form = new FormData();
form.append("file", audioFileOrBlob, "clip.webm");
const res = await fetch(`${API_URL}/predict`, { method: "POST", body: form });
if (!res.ok) throw new Error((await res.json()).detail);
const result = await res.json();
```

Don't set the `Content-Type` header yourself; the browser adds it with the form boundary.

Only the first ~4 seconds of a clip (after trimming silence) are analyzed.

## Cost and limits

- Modal's free plan includes monthly compute credits (about $30 as of this writing, but check [modal.com/pricing](https://modal.com/pricing) and your dashboard for what your account gets). They don't roll over.
- You are charged for the time containers run. The model runs on 2 CPU cores and needs a few seconds per clip, so each request should be cheap, but idle containers stay up for 2 minutes after the last request.
- `max_containers=2` in `modal_app.py` caps how many containers can run at once, so a burst of requests can't spend credits unbounded. Check the dashboard for a workspace spending limit as well.
- The first request after the API has been idle waits for a container to start and the model to load (expect a slow response, maybe 10-30 seconds). For a demo, open `/health` a minute beforehand.

## Notes

- CORS allows any website by default. To allow only the web app (https://vishing-detector.vercel.app/), set `ALLOWED_ORIGINS` (comma separated) on the deploy command. The value is baked into the image, so redeploy to change it:

  ```
  ALLOWED_ORIGINS=https://vishing-detector.vercel.app modal deploy modal_api/modal_app.py
  ```
- The container uses `modal_api/predict.py` and `models/final_model.joblib` in this repo, so redeploy after changing either.
- Uploaded audio is processed on Modal's servers. It's written to a temporary file for the request and not stored by the API.
- Accuracy caveats from the main README apply: it's a research prototype with an 11-17% equal error rate on the 2021 test sets, and it can be wrong on phone-quality audio, new voice-cloning tools, or microphones unlike its training data.
