export type Label = 'real' | 'fake'

export interface Prediction {
  label: Label
  /** Distance from the cut-off squashed into 0-1 for display (0.5 = at the cut-off). */
  share: number
  /** Raw classifier score; score >= threshold means fake. */
  score: number
  threshold: number
  model: string
}

/**
 * Where the backend lives, e.g. https://example--vishing-detector-web.modal.run
 * Set VITE_API_BASE at build time (Vercel: Project Settings → Environment Variables).
 * Left empty, requests go to the same origin, which `npm run dev` forwards to the local server.
 */
const API_BASE = (import.meta.env.VITE_API_BASE ?? '').replace(/\/+$/, '')

export async function predictClip(clip: Blob, filename: string, signal?: AbortSignal): Promise<Prediction> {
  const body = new FormData()
  body.append('file', clip, filename)

  let res: Response
  try {
    res = await fetch(`${API_BASE}/predict`, { method: 'POST', body, signal })
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') throw err
    throw new Error('Could not reach the server. Check your connection and try again.')
  }

  if (!res.ok) {
    const detail = await res.json().then((j) => j?.detail).catch(() => null)
    throw new Error(typeof detail === 'string' ? detail : `The server returned an error (${res.status}).`)
  }
  // Check the shape: a misconfigured host can answer 200 with an HTML page or other JSON.
  const j: unknown = await res.json().catch(() => null)
  if (!isPredictResponse(j)) {
    throw new Error("The server's reply wasn't a result. The app may be pointing at the wrong address.")
  }
  // The API calls the display share `fake_share`.
  return { label: j.label, share: j.fake_share, score: j.score, threshold: j.threshold, model: j.model }
}

function isPredictResponse(j: unknown): j is PredictResponse {
  if (typeof j !== 'object' || j === null) return false
  const r = j as Record<string, unknown>
  return (r.label === 'real' || r.label === 'fake') &&
    [r.fake_share, r.score, r.threshold].every((v) => typeof v === 'number' && Number.isFinite(v)) &&
    typeof r.model === 'string'
}

/** JSON returned by POST /predict. */
interface PredictResponse {
  label: Label
  fake_share: number
  score: number
  threshold: number
  signal_strength: string
  model: string
}

export type Strength = 'Borderline' | 'Moderate' | 'Strong'

/** Plain-language strength of the signal, from how far the score is from the cut-off. */
export function strength(share: number): Strength {
  const sure = Math.max(share, 1 - share)
  if (sure < 0.65) return 'Borderline'
  if (sure < 0.9) return 'Moderate'
  return 'Strong'
}
