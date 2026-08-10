import { fileURLToPath, URL } from 'node:url'

import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

/** Where the dev proxy forwards `/v1` and `/healthz`. Override with `CAS_API_URL`. */
const API_TARGET = process.env['CAS_API_URL'] ?? 'http://localhost:8000'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  server: {
    port: 5173,
    // Proxied rather than called cross-origin in development, so the dev setup exercises
    // the same relative URLs production uses. Hard-coding `http://localhost:8000` into the
    // client would work locally and break the moment the dashboard is served from the API.
    //
    // The target is an env var because 8000 is not always free — on Windows it is a
    // popular default and can also fall inside a reserved exclusion range, which surfaces
    // as a bind error rather than as "port in use".
    proxy: {
      '/v1': { target: API_TARGET, changeOrigin: true },
      '/healthz': { target: API_TARGET, changeOrigin: true },
    },
  },
  build: {
    outDir: 'dist',
    sourcemap: true,
  },
})
