import { strength, type Prediction } from '../../api'

export type Tier = 'fake' | 'unsure' | 'real'

export interface VerdictCopy {
  title: string
  summary: string
  action: string
}

/** Borderline scores are reported as inconclusive rather than forced into real or fake. */
export function tierOf(p: Prediction): Tier {
  return strength(p.share) === 'Borderline' ? 'unsure' : p.label
}

export function copyFor(tier: Tier, p: Prediction): VerdictCopy {
  switch (tier) {
    case 'fake':
      return {
        title: 'Likely AI-generated',
        summary: 'This voice has the characteristics of synthetic speech.',
        action: 'Treat the call as suspicious. Hang up and call back on a number you already trust. ' +
          "Don't share codes, passwords or payment details.",
      }
    case 'unsure':
      return {
        title: 'Inconclusive',
        summary: `The score is close to the cut-off. It leans ${p.label === 'fake' ? 'AI-generated' : 'real'}, but not by much.`,
        action: 'Try a longer or clearer clip. Either way, confirm who is calling through a channel you trust.',
      }
    case 'real':
      return {
        title: 'Likely a real voice',
        summary: 'This voice sounds like natural human speech.',
        action: 'A real person can still be a scammer. Be wary of urgent requests for money, codes or personal details.',
      }
  }
}
