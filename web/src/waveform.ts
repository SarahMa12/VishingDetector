/** Waveform peaks and the stretch the model will check, computed in the browser for display. */

const CLIP_SECONDS = 4 // the model scores about 4 s of speech
const TOP_DB = 30 // same silence threshold as the backend's librosa.effects.trim
const FRAME = 2048
const HOP = 512
const BACKEND_RATE = 16000 // the backend resamples to this before trimming

export interface Waveform {
  /** Peak amplitude per bar, 0–1, normalised to the loudest bar. */
  peaks: number[]
  duration: number
  /** The checked window, in seconds. */
  start: number
  end: number
  /** True when the speech is shorter than 4 s, so the model hears it repeated. */
  looped: boolean
}

export async function analyseWaveform(blob: Blob, bars = 160): Promise<Waveform> {
  const ctx = new AudioContext()
  try {
    const audio = await ctx.decodeAudioData(await blob.arrayBuffer())
    const data = mixToMono(audio) // the backend mixes to mono too
    const rate = audio.sampleRate
    const duration = audio.duration
    if (!data.length || !(duration > 0)) throw new Error('empty audio')

    // Bars: peak absolute amplitude in each slice.
    const per = Math.max(1, Math.floor(data.length / bars))
    const peaks: number[] = []
    for (let b = 0; b < bars; b++) {
      let peak = 0
      for (let i = b * per, end = Math.min(data.length, i + per); i < end; i++) peak = Math.max(peak, Math.abs(data[i]))
      peaks.push(peak)
    }
    // Loops instead of Math.max(...arr): spreading long arrays overflows Safari's argument limit.
    const loudest = maxOf(peaks) || 1

    // Mirror librosa.effects.trim on the backend's 16 kHz audio: centred frames of 2048
    // samples with a 512 hop (scaled to this decode rate), kept when their RMS is within
    // 30 dB of the loudest frame; speech runs from first*hop to (last+1)*hop.
    const scale = rate / BACKEND_RATE
    const frame = Math.round(FRAME * scale)
    const hop = Math.round(HOP * scale)
    const half = Math.floor(frame / 2)
    const rms: number[] = []
    for (let c = 0; c < data.length; c += hop) {
      let sum = 0
      for (let j = Math.max(0, c - half), end = Math.min(data.length, c + half); j < end; j++) sum += data[j] * data[j]
      rms.push(Math.sqrt(sum / frame)) // zero padding at the edges, like librosa's centring
    }
    const cutoff = maxOf(rms) * 10 ** (-TOP_DB / 20)
    const first = rms.findIndex((v) => v > cutoff)
    const last = rms.findLastIndex((v) => v > cutoff)
    const speechStart = first < 0 ? 0 : (first * hop) / rate
    const speechEnd = first < 0 ? duration : Math.min(duration, ((last + 1) * hop) / rate)

    const looped = speechEnd - speechStart < CLIP_SECONDS
    return {
      peaks: peaks.map((p) => p / loudest),
      duration,
      start: speechStart,
      end: looped ? speechEnd : speechStart + CLIP_SECONDS,
      looped,
    }
  } finally {
    void ctx.close()
  }
}

function mixToMono(audio: AudioBuffer): Float32Array {
  if (audio.numberOfChannels === 1) return audio.getChannelData(0)
  const out = new Float32Array(audio.length)
  for (let c = 0; c < audio.numberOfChannels; c++) {
    const ch = audio.getChannelData(c)
    for (let i = 0; i < ch.length; i++) out[i] += ch[i] / audio.numberOfChannels
  }
  return out
}

function maxOf(values: number[]) {
  let max = 0
  for (const v of values) if (v > max) max = v
  return max
}

export function formatSeconds(s: number) {
  return `${s.toFixed(1)} s`
}
