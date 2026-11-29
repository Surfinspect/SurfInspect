import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { surfInspectPlugin } from './vite/inspectPlugin.js'

export default defineConfig({
  plugins: [react(), surfInspectPlugin()],
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
})
