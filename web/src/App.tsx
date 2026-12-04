import { useCallback, useEffect, useRef, useState, type DragEvent } from 'react'
import { predictClip, type Prediction } from './api'
import { fileToClip, type Clip } from './clip'
import { HowItWorks } from './components/HowItWorks'
import { Stage } from './components/Stage/Stage'
import { useRecorder } from './useRecorder'
import { VerdictError, VerdictLoading, VerdictResult } from './components/Verdict/Verdict'
import './App.css'

type Check =
  | { status: 'idle' }
  | { status: 'loading' }
  | { status: 'done'; prediction: Prediction }
  | { status: 'error'; message: string }

export default function App() {
  const [clip, setClip] = useState<Clip | null>(null)
  const [fileError, setFileError] = useState<string | null>(null)
  const [check, setCheck] = useState<Check>({ status: 'idle' })
  const [dragging, setDragging] = useState(false)
  const pending = useRef<AbortController | null>(null)
  const loading = check.status === 'loading'

  const selectClip = useCallback((next: Clip | null) => {
    pending.current?.abort()
    setClip(next)
    setFileError(null)
    setCheck({ status: 'idle' })
  }, [])

  const onRecorded = useCallback((wav: Blob) => selectClip({ blob: wav, name: 'recording.wav' }), [selectClip])
  const recorder = useRecorder(onRecorded)
  const { cancel: cancelRecording, reset: resetRecorder, start: beginRecording } = recorder

  // A valid picked or dropped file wins over a recording in progress, which is thrown away.
  // An invalid one only shows an error and leaves the recording alone.
  const onFile = useCallback((file: File) => {
    const result = fileToClip(file)
    if (typeof result === 'string') {
      setFileError(result)
      return
    }
    cancelRecording()
    selectClip(result)
  }, [cancelRecording, selectClip])

  // Once there's a clip, an earlier microphone error no longer applies.
  useEffect(() => { if (clip) resetRecorder() }, [clip, resetRecorder])

  // Starting a recording clears an earlier file error, so a mic error can show.
  const startRecording = useCallback(() => {
    setFileError(null)
    return beginRecording()
  }, [beginRecording])

  async function runCheck() {
    if (!clip) return
    const controller = new AbortController()
    pending.current = controller
    setCheck({ status: 'loading' })
    try {
      setCheck({ status: 'done', prediction: await predictClip(clip.blob, clip.name, controller.signal) })
    } catch (err) {
      if (controller.signal.aborted) return
      setCheck({ status: 'error', message: err instanceof Error ? err.message : 'Something went wrong.' })
    }
  }

  // Accept a file dropped anywhere on the page. dragenter/dragleave fire for every child,
  // so count them to know when the drag has really left the page.
  const dragDepth = useRef(0)
  const isFileDrag = (e: DragEvent) => e.dataTransfer.types.includes('Files')
  const dropProps = {
    onDragEnter: (e: DragEvent) => { if (isFileDrag(e) && !loading) { dragDepth.current++; setDragging(true) } },
    // Always claim file drags, even while checking; otherwise the browser opens the file.
    onDragOver: (e: DragEvent) => { if (isFileDrag(e)) e.preventDefault() },
    onDragLeave: (e: DragEvent) => { if (isFileDrag(e) && --dragDepth.current <= 0) { dragDepth.current = 0; setDragging(false) } },
    onDrop: (e: DragEvent) => {
      e.preventDefault()
      dragDepth.current = 0
      setDragging(false)
      const f = e.dataTransfer.files[0]
      if (f && !loading) onFile(f)
    },
  }

  return (
    <div className={`app${dragging ? ' is-dragging' : ''}`} {...dropProps}>
      <a href="#main" className="skip-link">Skip to content</a>

      <header className="topbar">
        <span className="wordmark">Vishing Detector</span>
      </header>

      <main id="main" className="main">
        <div className="intro">
          <h1>Is this caller's voice real?</h1>
          <p>Add a recording of the call. You'll get a plain answer on whether the voice sounds human or AI-generated, and what to do next.</p>
        </div>

        <div className="work">
          <div className="step">
            <Stage clip={clip} error={fileError} checking={loading} recorder={{ ...recorder, start: startRecording }}
              onFile={onFile} onRemove={() => selectClip(null)} />
            <button type="button" className="btn btn-primary check-btn" onClick={runCheck} disabled={!clip || loading}>
              {loading ? 'Checking…' : 'Check voice'}
            </button>
          </div>

          {check.status === 'loading' && <VerdictLoading />}
          {check.status === 'done' && <VerdictResult key={JSON.stringify(check.prediction)} prediction={check.prediction} />}
          {check.status === 'error' && <VerdictError message={check.message} onRetry={runCheck} />}
        </div>

        <HowItWorks />
      </main>

      {dragging && <div className="drop-overlay" aria-hidden="true"><p>Drop the audio file to use it</p></div>}
    </div>
  )
}
