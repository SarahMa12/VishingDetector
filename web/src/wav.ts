/**
 * Convert a browser recording (usually webm/opus or mp4/aac) into a mono 16-bit WAV.
 * The backend reads WAV with no extra codecs. decodeAudioData returns audio at the
 * browser's audio rate (usually 44.1 or 48 kHz, not necessarily the mic's own rate);
 * the backend resamples that to 16 kHz with librosa, as in training.
 */
export async function toWav(recording: Blob): Promise<Blob> {
  const ctx = new AudioContext()
  try {
    const audio = await ctx.decodeAudioData(await recording.arrayBuffer())
    return encodeWav(mixToMono(audio), audio.sampleRate)
  } finally {
    void ctx.close()
  }
}

function mixToMono(audio: AudioBuffer): Float32Array {
  const out = new Float32Array(audio.length)
  for (let c = 0; c < audio.numberOfChannels; c++) {
    const data = audio.getChannelData(c)
    for (let i = 0; i < data.length; i++) out[i] += data[i] / audio.numberOfChannels
  }
  return out
}

function encodeWav(samples: Float32Array, sampleRate: number): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2)
  const view = new DataView(buffer)
  const text = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i))
  }
  text(0, 'RIFF')
  view.setUint32(4, 36 + samples.length * 2, true)
  text(8, 'WAVE')
  text(12, 'fmt ')
  view.setUint32(16, 16, true) // PCM chunk size
  view.setUint16(20, 1, true) // PCM
  view.setUint16(22, 1, true) // mono
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * 2, true) // byte rate
  view.setUint16(32, 2, true) // block align
  view.setUint16(34, 16, true) // bits per sample
  text(36, 'data')
  view.setUint32(40, samples.length * 2, true)
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]))
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true)
  }
  return new Blob([buffer], { type: 'audio/wav' })
}
