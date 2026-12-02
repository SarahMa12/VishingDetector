# Running and deploying the demo

## Locally

```
pip install -r app/requirements.txt
# put final_model.joblib (made by notebook 07) in models/
python app/app.py
```

Use the same scikit-learn version the model was trained with (pinned in `requirements.txt`),
or the joblib file may fail to load.

## Hugging Face Space

1. Create a new Space at huggingface.co/new-space, SDK **Gradio**, hardware **CPU basic**.
2. The Space is its own git repo. Copy these files to its root:
   - `app/app.py` -> `app.py`
   - `app/predict.py` -> `predict.py`
   - `app/requirements.txt` -> `requirements.txt`
   - `models/final_model.joblib` -> `models/final_model.joblib`
     (add it with `git lfs track "*.joblib"` first; it is probably under 100 MB)
3. Add this header at the top of the Space's `README.md`:

   ```
   ---
   title: Vishing Detector
   sdk: gradio
   app_file: app.py
   ---
   ```
4. Push. The Space installs the requirements and downloads `facebook/wav2vec2-base`
   from the Hub on first start.

Free Spaces sleep when idle, so the first visit can take a minute or two.

## If the Gradio SDK is not available (Docker SDK instead)

Create the Space with the **Docker** SDK (Blank template, CPU basic), also copy
`app/Dockerfile` -> `Dockerfile`, and use this header in the Space's `README.md`:

```
---
title: Vishing Detector
sdk: docker
app_port: 7860
---
```
