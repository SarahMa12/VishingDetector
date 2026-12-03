# Vishing Detector UI: design plan

## Brief
- **Subject:** a check for AI-generated voices in phone scams (vishing).
- **Audience:** someone holding a recording of a suspicious call. Often older, often anxious, not technical.
- **Job:** check one clip, then say plainly what to do next.

## The one bold thing: the listening stage
The model only hears about **4 seconds of speech after silence is trimmed**. The page draws the
clip's waveform large on a deep "dial-blue" stage. A yellow **highlighter band** marks the stretch
the model actually checks, like marking a passage on a call transcript. While the check runs, the
highlighter sweeps across that band. This is the page's only ambient motion, and it's triggered by
the user. Everything else stays quiet.

## Tokens
| Name | Light | Dark | Role |
|---|---|---|---|
| Paper | `#EEF2F5` | `#0F1A21` | page |
| Graphite | `#15222E` | `#E8EEF2` | text |
| Dial blue | `#0B4A5E` stage / `#0B6E8A` action | `#0E3442` / `#5CC8E0` | the stage and primary action |
| Line blue | `#8FD8EA` | same | waveform on the stage |
| Highlighter | `#FFD84D` | `#E8C33A` | the checked window |
| Verdicts | `#B42318` / `#8A4B08` / `#166534` | lighter tints | AI-generated / inconclusive / real |

**Type:** Atkinson Hyperlegible Next, one family for everything. The Braille Institute designed it
to keep letters easy to tell apart for low-vision readers, which suits this audience. Scale
(~1.25 ratio): 0.875 / 1 / 1.25 / 1.563 / 2.441 rem. Weights 400 and 600, plus 800 for the
headline only. Body line length stays under 70 characters.

**Shape:** radius follows hierarchy. Stage 16 px, verdict 10 px, buttons 8 px. No shadows.

## Layout (left-aligned)
Wide screens (≥ 64 rem) use the full width, up to 90 rem. The question sits in a left column and
stays in view while you scroll. The stage and verdict take the wider right column. How it works
spans the full width below, with its three steps side by side. Smaller screens stack the same
pieces in this order:
```
Vishing Detector
Is this caller's voice real?                 ← h1, 800, two lines on mobile
Add a recording of the call …

┌ stage (dial blue) ───────────────────────────────────────┐
│ ▁▂▅▇▅▃▁ ░░▓▓▓▓▓▓▓▓▓░░ ▂▄▆▄▂▁▃▅▆▅▃▁                       │
│          └ checked: 0.4–4.4 s ┘                          │
│ call.m4a  91 KB                          Use another clip │
└──────────────────────────────────────────────────────────┘
[ Check voice ]

┌ verdict (tinted by result) ──────────────────────────────┐
│ ⚠ Likely AI-generated                                    │
│ What to do …                       Show details ▸        │
└──────────────────────────────────────────────────────────┘
How it works: ordered list (it really is a sequence), then a one-line privacy note
```

## Review against the brief: what I changed and why
- **Dropped** the full-width brand bar and the single blue-accented word in the h1. Both are
  template tells, and neither says anything about calls or voices.
- **Dropped** monospace for the numbers. It's a generic "data" costume. The same face with tabular
  figures does the job.
- **Dropped** the numbered circles. The steps still use a plain ordered list, because they really are a sequence.
- **Replaced** the drop zone, a generic dashed box, with the stage. The stage shows the actual
  audio and what the model will listen to, which is information rather than decoration.
- **Kept** colour reserved for meaning: blue for the voice and actions, yellow for "what's checked",
  red/amber/green for verdicts, always with an icon and words.
