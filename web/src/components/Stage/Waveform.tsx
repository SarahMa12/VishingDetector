import type { Waveform as WaveData } from '../../waveform'

const BAR = 4 // viewBox units per bar
const HEIGHT = 120

/** Bars for the whole clip, with a highlighter band over the stretch the model checks. */
export function Waveform({ wave, checking, label }: { wave: WaveData; checking: boolean; label: string }) {
  const width = wave.peaks.length * BAR
  const x0 = (wave.start / wave.duration) * width
  const x1 = (Math.min(wave.end, wave.duration) / wave.duration) * width

  return (
    <svg className={`wave${checking ? ' is-checking' : ''}`} viewBox={`0 0 ${width} ${HEIGHT}`}
      preserveAspectRatio="none" role="img"
      aria-label={`${label}, ${wave.duration.toFixed(1)} seconds. The checked part is highlighted.`}>
      <rect className="wave-band" x={x0} y={0} width={Math.max(2, x1 - x0)} height={HEIGHT} />
      <rect className="wave-sweep" x={x0} y={0} width={Math.max(2, x1 - x0)} height={HEIGHT} />
      {wave.peaks.map((p, i) => {
        const h = Math.max(2, p * (HEIGHT - 16))
        const x = i * BAR
        const inside = x + BAR > x0 && x < x1
        return <rect key={i} className={inside ? 'wave-bar is-in' : 'wave-bar'} x={x + 1} y={(HEIGHT - h) / 2}
          width={BAR - 2} height={h} rx={1} />
      })}
    </svg>
  )
}
