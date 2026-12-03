import { useCallback, useEffect, useRef, useState } from 'react'
import { toWav } from './wav'

const MAX_SECONDS = 30

// Ask for the raw microphone signal. Browser echo cancellation, noise suppression and
// auto gain reshape the voice, and the model was trained on unprocessed audio.
const RAW_AUDIO: MediaStreamConstraints = {
  audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
}

export type RecorderState =
  | { status: 'idle' }
  | { status: 'starting' }
  | { status: 'recording'; seconds: number }
  | { status: 'error'; message: string }

interface Session {
  stream: MediaStream
  recorder: MediaRecorder
  timer: number
  /** Set when the recording should be thrown away instead of delivered. */
  discard: boolean
}

/** Record from the microphone; onDone receives a mono WAV. Stops itself after 30 s. */
export function useRecorder(onDone: (wav: Blob) => void) {
  const [state, setState] = useState<RecorderState>({ status: 'idle' })
  const session = useRef<Session | null>(null)
  const busy = useRef(false) // true from the click until the session ends; blocks double starts
  const cancelPending = useRef(false) // cancel arrived while the permission prompt was open

  const end = useCallback((discard: boolean) => {
    const s = session.current
    if (!s) {
      if (busy.current && discard) cancelPending.current = true
      return
    }
    s.discard ||= discard
    window.clearInterval(s.timer)
    if (s.recorder.state !== 'inactive') s.recorder.stop() // onstop releases the mic
    else s.stream.getTracks().forEach((t) => t.stop())
  }, [])

  const stop = useCallback(() => end(false), [end])
  /** Stop and throw the recording away, e.g. when the user picks a file instead. */
  const cancel = useCallback(() => end(true), [end])

  const start = useCallback(async () => {
    if (busy.current) return
    busy.current = true
    cancelPending.current = false
    const fail = (message: string) => {
      busy.current = false
      setState({ status: 'error', message })
    }
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      fail('This browser cannot record audio. Upload a file instead.')
      return
    }
    setState({ status: 'starting' })

    let stream: MediaStream
    try {
      stream = await navigator.mediaDevices.getUserMedia(RAW_AUDIO)
    } catch {
      fail('Microphone access was blocked. Allow it in your browser settings, or upload a file.')
      return
    }
    if (cancelPending.current) { // the user moved on while the prompt was open
      stream.getTracks().forEach((t) => t.stop())
      busy.current = false
      setState({ status: 'idle' })
      return
    }

    const chunks: Blob[] = []
    let recorder: MediaRecorder
    try {
      recorder = new MediaRecorder(stream)
      recorder.ondataavailable = (e) => chunks.push(e.data)
      recorder.start()
    } catch {
      stream.getTracks().forEach((t) => t.stop())
      fail('Recording could not start in this browser. Upload a file instead.')
      return
    }

    const started = Date.now()
    const s: Session = { stream, recorder, discard: false, timer: 0 }
    session.current = s
    s.timer = window.setInterval(() => {
      const seconds = Math.floor((Date.now() - started) / 1000)
      if (seconds >= MAX_SECONDS) end(false)
      else setState({ status: 'recording', seconds })
    }, 250)
    setState({ status: 'recording', seconds: 0 })

    recorder.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop())
      window.clearInterval(s.timer)
      // The session stays current while converting, so a cancel() in that window can still
      // mark it discarded (e.g. the user drops a file right after pressing Stop).
      let wav: Blob | null = null
      let failed = false
      if (!s.discard) {
        try { wav = await toWav(new Blob(chunks, { type: recorder.mimeType })) } catch { failed = true }
      }
      session.current = null
      busy.current = false
      if (failed && !s.discard) {
        setState({ status: 'error', message: 'The recording could not be processed. Try again.' })
        return
      }
      setState({ status: 'idle' })
      if (wav && !s.discard) onDone(wav)
    }
  }, [end, onDone])

  /** Clear a previous error, e.g. once the user has picked a file instead. */
  const reset = useCallback(() => {
    setState((s) => (s.status === 'error' ? { status: 'idle' } : s))
  }, [])

  useEffect(() => () => end(true), [end]) // release the mic if the page goes away

  return { state, start, stop, cancel, reset, maxSeconds: MAX_SECONDS }
}

export type Recorder = ReturnType<typeof useRecorder>
