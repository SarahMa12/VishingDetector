"""Gradio demo: upload or record a call clip and see whether the voice looks real or AI-generated.

Run locally from the project root:  python app/app.py
"""

import gradio as gr

from predict import predict

DISCLAIMER = (
    "Research prototype trained on ASVspoof 2019/2021. It is not perfectly accurate "
    "(about 12% equal error rate on the 2021 test sets) and can be wrong, especially on "
    "voices, phone lines or codecs it has not seen. Do not rely on it alone."
)


def analyze(audio_path):
    if audio_path is None:
        raise gr.Error("Upload or record an audio clip first.")
    try:
        label, score, threshold, info = predict(audio_path)
    except (FileNotFoundError, ValueError) as exc:
        raise gr.Error(str(exc))
    verdict = ("🚨 Likely AI-generated (fake)" if label == "fake"
               else "✅ Likely a real human voice")
    details = (f"Fake score: **{score:.1%}** (flagged as fake at {threshold:.1%} or higher)\n\n"
               f"Model: {info}. Analyzes the first ~4 seconds after trimming silence.")
    return {"fake": score, "real": 1 - score}, verdict, details


with gr.Blocks(title="Vishing Detector") as demo:
    gr.Markdown("# 📞 Vishing Detector\nDetect AI-generated voices in voice phishing calls.")
    with gr.Row():
        with gr.Column():
            audio = gr.Audio(sources=["upload", "microphone"], type="filepath",
                             label="Call audio (wav, flac, mp3)")
            button = gr.Button("Analyze", variant="primary")
        with gr.Column():
            verdict = gr.Markdown()
            confidence = gr.Label(label="Confidence", num_top_classes=2)
            details = gr.Markdown()
    gr.Markdown(f"*{DISCLAIMER}*")
    button.click(analyze, audio, [confidence, verdict, details])

if __name__ == "__main__":
    demo.launch()
