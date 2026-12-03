import { useEffect, useRef, useState } from 'react'
import { strength, type Prediction } from '../../api'
import { AlertIcon, CheckIcon, ErrorIcon, QuestionIcon } from '../icons'
import { copyFor, tierOf, type Tier } from './tiers'
import './Verdict.css'

const ICONS: Record<Tier, () => React.JSX.Element> = { fake: AlertIcon, unsure: QuestionIcon, real: CheckIcon }

/** Move focus to a newly shown result so keyboard and screen-reader users land on it. */
function useFocusOnMount<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  useEffect(() => { ref.current?.focus() }, [])
  return ref
}

export function VerdictResult({ prediction }: { prediction: Prediction }) {
  const tier = tierOf(prediction)
  const copy = copyFor(tier, prediction)
  const Icon = ICONS[tier]
  const heading = useFocusOnMount<HTMLHeadingElement>()

  return (
    <article className={`verdict verdict-${tier}`} aria-labelledby="verdict-title">
      <div className="verdict-head">
        <span className="verdict-icon"><Icon /></span>
        <div>
          <h2 id="verdict-title" ref={heading} tabIndex={-1}>{copy.title}</h2>
          <p className="verdict-summary">{copy.summary}</p>
        </div>
      </div>
      <div className="verdict-action">
        <h3>What to do</h3>
        <p>{copy.action}</p>
      </div>
      <details className="verdict-details">
        <summary>Show details</summary>
        <ScoreScale prediction={prediction} />
        <dl className="verdict-facts">
          <div><dt>Score</dt><dd>{prediction.score.toFixed(2)}</dd></div>
          <div><dt>Cut-off</dt><dd>{prediction.threshold.toFixed(2)} (at or above is AI-generated)</dd></div>
          <div><dt>Signal</dt><dd>{strength(prediction.share)}</dd></div>
          <div><dt>Model</dt><dd>{prediction.model}</dd></div>
        </dl>
      </details>
    </article>
  )
}

function ScoreScale({ prediction: p }: { prediction: Prediction }) {
  const side = p.score >= p.threshold ? 'AI-generated' : 'real'
  return (
    <figure className="scale">
      <div className="scale-track" aria-hidden="true">
        <span className="scale-cut" />
        {/* keep the marker fully on the track at the extremes */}
        <span className="scale-dot" style={{ left: `${(Math.min(0.98, Math.max(0.02, p.share)) * 100).toFixed(1)}%` }} />
      </div>
      <div className="scale-labels" aria-hidden="true">
        <span>Real</span><span>Cut-off</span><span>AI-generated</span>
      </div>
      <figcaption className="sr-only">
        The score is {p.score.toFixed(2)}, on the {side} side of the cut-off of {p.threshold.toFixed(2)}.
      </figcaption>
    </figure>
  )
}

export function VerdictLoading() {
  // The first request after the server has been idle has to start it, which can take a while.
  const [slow, setSlow] = useState(false)
  useEffect(() => {
    const t = window.setTimeout(() => setSlow(true), 6000)
    return () => window.clearTimeout(t)
  }, [])
  return (
    // The sweeping highlighter on the waveform is the visual progress; this is the spoken one.
    <p className="verdict-loading" role="status" aria-live="polite">
      {slow ? 'Starting the server. The first check after a quiet spell can take up to a minute.' : 'Listening to the highlighted part…'}
    </p>
  )
}

export function VerdictError({ message, onRetry }: { message: string; onRetry: () => void }) {
  const heading = useFocusOnMount<HTMLHeadingElement>()
  return (
    <div className="verdict verdict-error" role="alert">
      <div className="verdict-head">
        <span className="verdict-icon"><ErrorIcon /></span>
        <div>
          <h2 ref={heading} tabIndex={-1}>The check didn't finish</h2>
          <p className="verdict-summary">{message}</p>
        </div>
      </div>
      <button type="button" className="btn" onClick={onRetry}>Try again</button>
    </div>
  )
}
