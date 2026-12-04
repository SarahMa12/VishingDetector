export interface Clip {
  blob: Blob
  name: string
}

const AUDIO_EXT = /\.(wav|flac|mp3|m4a|ogg|webm|aac)$/i
export const MAX_BYTES = 15 * 1024 * 1024 // the API rejects larger uploads
export const ACCEPT = 'audio/*,.wav,.flac,.mp3,.m4a,.ogg'

/** Validate a picked or dropped file. Returns the clip, or a message saying what's wrong. */
export function fileToClip(file: File): Clip | string {
  if (!file.type.startsWith('audio/') && !AUDIO_EXT.test(file.name)) {
    return `"${file.name}" isn't an audio file. Use WAV, FLAC, MP3, M4A or OGG.`
  }
  if (file.size > MAX_BYTES) return `"${file.name}" is larger than 15 MB.`
  if (file.size === 0) return `"${file.name}" is empty.`
  return { blob: file, name: file.name }
}

const keys = new WeakMap<Clip, number>()
let nextKey = 0
/** A stable React key per clip object, so components reset when the clip changes. */
export function clipKey(clip: Clip): number {
  let k = keys.get(clip)
  if (k === undefined) keys.set(clip, (k = ++nextKey))
  return k
}

export function formatBytes(n: number) {
  return n < 1024 * 1024 ? `${Math.max(1, Math.round(n / 1024))} KB` : `${(n / 1024 / 1024).toFixed(1)} MB`
}

export function formatTime(s: number) {
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}
