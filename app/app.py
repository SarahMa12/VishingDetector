"""Gradio demo: upload or record a call clip and see whether the voice looks real or AI-generated.

Run locally from the project root:  python app/app.py
"""

import traceback

import gradio as gr

from predict import predict

# ---------------------------------------------------------------- theme / css

theme = gr.themes.Soft(
    primary_hue=gr.themes.colors.indigo,
    secondary_hue=gr.themes.colors.indigo,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.Font("system-ui"), gr.themes.Font("-apple-system"), "Segoe UI", "sans-serif"],
)

CSS = """
.gradio-container { max-width: 1040px !important; margin: 0 auto; }

/* hero */
.hero { text-align: center; padding: 28px 12px 8px; }
.hero .badge { display: inline-block; font-size: 12px; font-weight: 600; letter-spacing: .06em;
  text-transform: uppercase; padding: 4px 12px; border-radius: 999px;
  background: rgba(99,102,241,.14); color: #6366f1; }
.hero h1 { font-size: 40px; font-weight: 800; margin: 12px 0 6px; letter-spacing: -.02em; }
.hero p { font-size: 17px; opacity: .75; max-width: 620px; margin: 0 auto; }

/* upload / microphone switcher: keep the icons off the bottom edge of the box */
.source-selection { padding: 12px 0 16px !important; gap: 8px; }

/* result card: no extra padding around it, and stretch it to the height of the left column */
#result { padding: 0 !important; }
#result .html-container { padding: 0 !important; height: 100%; }
#result .prose { height: 100%; max-width: none; }
.card { border-radius: 16px; padding: 24px; height: 100%; min-height: 330px; box-sizing: border-box;
  border: 1px solid rgba(128,128,128,.28); background: rgba(128,128,128,.07); }
.card .icon { font-size: 44px; line-height: 1; }
.card .verdict { font-size: 26px; font-weight: 800; margin: 10px 0 4px; letter-spacing: -.01em; }
.card .sub { opacity: .8; font-size: 15px; margin-bottom: 20px; }
.card.idle { display: flex; flex-direction: column; justify-content: center; align-items: center;
  text-align: center; opacity: .85; }
.card.idle .sub { margin-bottom: 0; max-width: 300px; }
.card.fake { border-color: rgba(239,68,68,.55); background: rgba(239,68,68,.10); }
.card.fake .verdict { color: #ef4444; }
.card.real { border-color: rgba(34,197,94,.55); background: rgba(34,197,94,.10); }
.card.real .verdict { color: #22c55e; }

/* gauge */
.gauge-labels { display: flex; justify-content: space-between; font-size: 12px; font-weight: 600;
  opacity: .75; margin-bottom: 6px; }
.gauge { position: relative; height: 14px; border-radius: 999px;
  background: linear-gradient(90deg, #22c55e 0%, #eab308 50%, #ef4444 100%); }
.gauge .marker { position: absolute; top: -5px; width: 6px; height: 24px; border-radius: 3px;
  background: #fff; border: 2px solid #1e293b; transform: translateX(-50%); }
.gauge::after { content: ""; position: absolute; left: 50%; top: -3px; width: 2px; height: 20px;
  background: rgba(128,128,128,.9); transform: translateX(-50%); }
.gauge .cutoff { position: absolute; left: 50%; top: 18px; transform: translateX(-50%);
  font-size: 11px; opacity: .65; white-space: nowrap; }

/* stats */
.stats { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 38px; }
.stat { border-radius: 12px; padding: 12px 14px; background: rgba(128,128,128,.12); }
.stat .k { font-size: 12px; opacity: .65; text-transform: uppercase; letter-spacing: .05em; }
.stat .v { font-size: 20px; font-weight: 700; margin-top: 2px; }

/* misc */
.how { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
.how .step { border-radius: 14px; padding: 16px; background: rgba(128,128,128,.08);
  border: 1px solid rgba(128,128,128,.2); }
.how .n { width: 28px; height: 28px; border-radius: 50%; display: inline-flex; align-items: center;
  justify-content: center; font-weight: 700; font-size: 14px; background: #6366f1; color: #fff; }
.how h4 { margin: 10px 0 4px; font-size: 16px; }
.how p { margin: 0; font-size: 14px; opacity: .78; }
.notice { font-size: 13px; opacity: .75; text-align: center; margin-top: 8px; }
@media (max-width: 720px) { .how { grid-template-columns: 1fr; } .hero h1 { font-size: 30px; } }
"""

# ---------------------------------------------------------------- html pieces

HERO = """
<div class="hero">
  <span class="badge">Voice phishing defense</span>
  <h1>📞 Vishing Detector</h1>
  <p>Is the caller a real person or an AI-generated voice? Upload or record a short clip
  and get an instant second opinion.</p>
</div>
"""

IDLE = """
<div class="card idle">
  <div class="icon">🎧</div>
  <div class="verdict">Ready when you are</div>
  <div class="sub">Add a short voice clip on the left, then press <b>Analyze</b>.</div>
</div>
"""

HOW = """
<div class="how">
  <div class="step"><span class="n">1</span><h4>Listen</h4>
    <p>The clip is trimmed of silence and cut to about 4 seconds at 16 kHz.</p></div>
  <div class="step"><span class="n">2</span><h4>Represent</h4>
    <p>Wav2Vec2, a speech model pretrained by Meta, turns the audio into 768 numbers that capture how it sounds.</p></div>
  <div class="step"><span class="n">3</span><h4>Decide</h4>
    <p>An SVM classifier trained on the ASVspoof dataset scores those numbers as real or fake.</p></div>
</div>
"""

NOTICE = (
    "Research prototype trained on ASVspoof 2019/2021. Its equal error rate is 11–17% on the 2021 "
    "test sets, so it can be wrong, especially on phone-quality audio, new codecs or voices it has "
    "not seen. Never rely on it alone. Audio is processed on this computer and is not stored."
)


def strength(share):
    """Plain-language strength of the signal, from how far the score is from the cut-off."""
    sure = max(share, 1 - share)
    if sure < 0.65:
        return "Borderline"
    if sure < 0.90:
        return "Moderate"
    return "Strong"


def result_card(label, share, score, threshold):
    fake = label == "fake"
    icon, verdict = ("🚨", "Likely AI-generated") if fake else ("✅", "Likely a real voice")
    sub = ("This clip has characteristics of synthetic speech." if fake
           else "This clip sounds like natural human speech.")
    return f"""
<div class="card {label}">
  <div class="icon">{icon}</div>
  <div class="verdict">{verdict}</div>
  <div class="sub">{sub}</div>
  <div class="gauge-labels"><span>REAL</span><span>FAKE</span></div>
  <div class="gauge"><div class="marker" style="left:{share * 100:.1f}%"></div>
    <div class="cutoff">decision cut-off</div></div>
  <div class="stats">
    <div class="stat"><div class="k">Signal strength</div><div class="v">{strength(share)}</div></div>
    <div class="stat"><div class="k">Model score</div><div class="v">{score:.2f}
      <span style="font-size:12px;opacity:.6">(fake ≥ {threshold:.2f})</span></div></div>
  </div>
</div>
"""


def analyze(audio_path):
    if audio_path is None:
        raise gr.Error("Upload or record an audio clip first.")
    try:
        label, share, score, threshold, _info = predict(audio_path)
    except (FileNotFoundError, ValueError) as exc:
        raise gr.Error(str(exc))
    except Exception as exc:  # unreadable audio, model failed to load, ...
        traceback.print_exc()  # full details in the terminal
        raise gr.Error(f"Could not analyze this audio ({type(exc).__name__}: {exc}). "
                       "Try a wav or flac file, and check the terminal for details.")
    return result_card(label, share, score, threshold)


def clear():
    return None, IDLE


# ---------------------------------------------------------------- layout

with gr.Blocks(title="Vishing Detector") as demo:
    gr.HTML(HERO)
    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            audio = gr.Audio(sources=["upload", "microphone"], type="filepath",
                             label="Call audio (wav, flac, mp3 …)",
                             waveform_options=gr.WaveformOptions(waveform_progress_color="#6366f1"))
            with gr.Row():
                analyze_btn = gr.Button("🔍  Analyze", variant="primary", scale=3, size="lg")
                clear_btn = gr.Button("Clear", scale=1, size="lg")
        with gr.Column(scale=1):
            result = gr.HTML(IDLE, elem_id="result")

    with gr.Accordion("How it works", open=False):
        gr.HTML(HOW)

    gr.HTML(f'<div class="notice">{NOTICE}</div>')

    analyze_btn.click(analyze, audio, result, show_progress="full")
    clear_btn.click(clear, None, [audio, result])

if __name__ == "__main__":
    demo.launch(theme=theme, css=CSS)
