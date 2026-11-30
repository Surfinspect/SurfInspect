/**
 * Browser-to-Vite communication bridge for Model B (autoencoder anomaly maps).
 *
 * Reuses the generic upload/session endpoints from inspectionBridge.js and
 * talks to the Model B run endpoint, which streams NDJSON progress/results.
 */

import { uploadFilesInBatches } from './inspectionBridge'

let activeSessionId = null
let activeController = null

export async function getAutoencoderEnvironmentInfo() {
  try {
    const res = await fetch('/api/autoencoder/env')
    const contentType = res.headers.get('content-type') || ''
    if (!res.ok || !contentType.includes('application/json')) {
      return {
        available: false,
        error: 'SurfInspect Vite bridge not detected. Launch via `npm run dev` or `npm run preview`.',
      }
    }
    const info = await res.json()
    if (!info?.available) {
      return {
        available: false,
        error: 'Model B Vite bridge unavailable.',
      }
    }
    return info
  } catch {
    return {
      available: false,
      error: 'SurfInspect Vite bridge not reachable. Launch via `npm run dev` or `npm run preview`.',
    }
  }
}

export async function startAutoencoderInspection({ files, onEvent, onUploadProgress }) {
  if (!files || files.length === 0) {
    return { started: false, error: 'No images selected for Model B analysis.' }
  }

  const controller = new AbortController()
  activeController = controller

  try {
    const sessionRes = await fetch('/api/inspect/session', {
      method: 'POST',
      signal: controller.signal,
    })
    if (!sessionRes.ok) {
      throw new Error('Could not initialize inspection session on Vite server.')
    }
    const { sessionId } = await sessionRes.json()
    activeSessionId = sessionId

    await uploadFilesInBatches(sessionId, files, controller.signal, onUploadProgress)

    const runRes = await fetch('/api/autoencoder/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sessionId }),
      signal: controller.signal,
    })

    if (!runRes.ok) {
      const errBody = await runRes.json().catch(() => ({}))
      return { started: false, error: errBody.error || 'Could not start Model B analysis.' }
    }

    const reader = runRes.body?.getReader()
    if (!reader) {
      throw new Error('Streaming response unavailable in this browser.')
    }

    const decoder = new TextDecoder()
    let buffer = ''

    while (true) {
      const { value, done } = await reader.read()
      if (done) break

      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split(/\r?\n/)
      buffer = lines.pop() || ''

      for (const line of lines) {
        const trimmed = line.trim()
        if (!trimmed) continue
        try {
          onEvent?.(JSON.parse(trimmed))
        } catch {
          // ignore malformed line
        }
      }
    }

    if (buffer.trim()) {
      try {
        onEvent?.(JSON.parse(buffer.trim()))
      } catch {
        // ignore trailing non-JSON
      }
    }

    return { started: true }
  } catch (err) {
    if (err.name === 'AbortError') {
      return { started: true, canceled: true }
    }
    // Clean up the server-side session/temp dir if upload or startup failed.
    await cancelAutoencoderInspection()
    throw err
  } finally {
    if (activeController === controller) {
      activeController = null
    }
    activeSessionId = null
  }
}

export async function cancelAutoencoderInspection() {
  const sessionId = activeSessionId
  if (activeController) {
    activeController.abort()
    activeController = null
  }
  try {
    const res = await fetch('/api/inspect/cancel', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sessionId }),
    })
    return await res.json()
  } catch {
    return { canceled: false }
  }
}
