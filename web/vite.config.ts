import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    // With VITE_API_BASE unset, `npm run dev` forwards API calls to the local API
    // started with `python modal_api/modal_app.py` (port 8000).
    proxy: { '/predict': 'http://127.0.0.1:8000', '/health': 'http://127.0.0.1:8000' },
  },
})
