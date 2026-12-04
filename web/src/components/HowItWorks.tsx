import './HowItWorks.css'

export function HowItWorks() {
  return (
    <section className="how" aria-labelledby="how-title" id="how-it-works">
      <h2 id="how-title">How it works</h2>
      <ol>
        <li>Silence is trimmed, and the first 4 seconds of speech are kept. That's the highlighted part of the recording.</li>
        <li>Wav2Vec2, a speech model pretrained by Meta, turns those seconds into 768 numbers that describe how the voice sounds.</li>
        <li>A classifier trained on the ASVspoof 2019 dataset compares those numbers with a fixed cut-off.</li>
      </ol>
      <p className="how-note">Recordings are sent to the server to be checked and aren't stored.</p>
    </section>
  )
}
