import { useEffect, useId, useRef, useState } from 'react'
import { ACCEPT, clipKey, formatBytes, formatTime, type Clip } from '../../clip'
import type { Recorder } from '../../useRecorder'
import { analyseWaveform, formatSeconds, type Waveform as WaveData } from '../../waveform'
import { MicIcon, StopIcon, UploadIcon } from '../icons'
import { Waveform } from './Waveform'
import './Stage.css'

interface Props {
  clip: Clip | null
  error: string | null
  checking: boolean
  recorder: Recorder
  onFile: (file: File) => void
  onRemove: () => void
}

/** The call recording: pick or record a clip, then see what the model will listen to. */
export function Stage({ clip, error, checking, recorder, onFile, onRemove }: Props) {
  const rec = recorder.state
  const message = error ?? (!clip && rec.status === 'error' ? rec.message : null)

  return (
    <section className="stage" aria-label="Call recording">
      {clip ? (
        // keyed per clip so a new clip never shows the previous clip's waveform
        <ClipView key={clipKey(clip)} clip={clip} checking={checking} onRemove={onRemove} />
      ) : rec.status === 'recording' ? (
        <div className="stage-empty">
          <p className="stage-timer">
            <span className="rec-dot" aria-hidden="true" />
            <span className="sr-only">Recording, </span>
            {formatTime(rec.seconds)} <span className="stage-quiet">of {formatTime(recorder.maxSeconds)}</span>
          </p>
          <button type="button" className="btn btn-on-stage" onClick={recorder.stop}><StopIcon /> Stop recording</button>
        </div>
      ) : (
        <EmptyView onFile={onFile} onRecord={recorder.start} starting={rec.status === 'starting'} />
      )}
      {message && <p className="stage-error" role="alert">{message}</p>}
    </section>
  )
}

function EmptyView({ onFile, onRecord, starting }: { onFile: (f: File) => void; onRecord: () => void; starting: boolean }) {
  const inputId = useId()
  const hintId = useId()
  return (
    <div className="stage-empty">
      <svg className="stage-flatline" viewBox="0 0 400 40" preserveAspectRatio="none" aria-hidden="true">
        <path d="M0 20H400" />
      </svg>
      <div className="stage-actions">
        <label htmlFor={inputId} className="btn btn-on-stage btn-on-stage-primary"><UploadIcon /> Upload a recording</label>
        <input id={inputId} type="file" accept={ACCEPT} className="sr-only" aria-describedby={hintId}
          onChange={(e) => { const f = e.target.files?.[0]; if (f) onFile(f); e.target.value = '' }} />
        <button type="button" className="btn btn-on-stage" onClick={onRecord} disabled={starting}>
          <MicIcon /> {starting ? 'Waiting for the microphone…' : 'Record now'}
        </button>
      </div>
      <p id={hintId} className="stage-quiet">
        You can also drop a file anywhere on this page: WAV, FLAC, MP3, M4A or OGG, up to 15 MB.
      </p>
    </div>
  )
}

function ClipView({ clip, checking, onRemove }: { clip: Clip; checking: boolean; onRemove: () => void }) {
  // Create and revoke the object URL in the same effect, and hand it to the <audio>
  // element directly. With useMemo, StrictMode's extra cleanup in development revoked
  // the URL while the player still pointed at it.
  const player = useRef<HTMLAudioElement>(null)
  useEffect(() => {
    const url = URL.createObjectURL(clip.blob)
    if (player.current) player.current.src = url
    return () => URL.revokeObjectURL(url)
  }, [clip])

  const [wave, setWave] = useState<WaveData | null | 'failed'>(null)
  useEffect(() => {
    let live = true
    analyseWaveform(clip.blob).then((w) => live && setWave(w), () => live && setWave('failed'))
    return () => { live = false }
  }, [clip])

  return (
    <div className="stage-clip">
      {wave && wave !== 'failed' ? (
        <>
          <Waveform wave={wave} checking={checking} label={`Waveform of ${clip.name}`} />
          <p className="stage-caption">
            {wave.looped
              ? `The speech is ${formatSeconds(wave.end - wave.start)} long, so the check repeats it to fill 4 seconds.`
              : `The check listens to ${formatSeconds(wave.start)} to ${formatSeconds(wave.end)}, the first 4 seconds of speech.`}
          </p>
        </>
      ) : (
        <p className="stage-caption">{wave === 'failed' ? "This browser can't draw this file, but it can still be checked." : 'Reading the recording…'}</p>
      )}
      <div className="stage-file">
        <span className="stage-name" title={clip.name}>{clip.name}</span>
        <span className="stage-quiet">{formatBytes(clip.blob.size)}</span>
        <button type="button" className="stage-link" onClick={onRemove} disabled={checking}>Use another clip</button>
      </div>
      <audio ref={player} controls className="stage-player" aria-label={`Play ${clip.name}`} />
    </div>
  )
}
