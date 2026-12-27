import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// Only for `npm run dev`. The app refuses other origins, so the proxy states the expected one.
const app = 'http://127.0.0.1:8765'

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': { target: app, changeOrigin: true, ws: true, headers: { origin: app } },
    },
  },
  test: { include: ['tests/**/*.test.ts'] },
})
