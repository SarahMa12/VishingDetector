/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Backend URL, e.g. the Modal app. Empty means same origin. */
  readonly VITE_API_BASE?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
