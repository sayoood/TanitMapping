import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Production build is served by the FastAPI server at "/". For `npm run dev` the API is proxied.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8790',
      '/media': 'http://127.0.0.1:8790',
    },
  },
  build: { target: 'es2020', chunkSizeWarningLimit: 900 },
})
