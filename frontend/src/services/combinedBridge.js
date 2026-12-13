/**
 * Browser-to-Vite communication bridge for SurfInspect Combined flow
 * (Model A supervised + Model B unsupervised + Decision Fusion).
 */

import { readNdjsonStream, uploadFilesInBatches } from './inspectionBridge'

let activeSessionId = null
let activeController = null

export async function getCombinedEnvironmentInfo() {
  try {
    const res = await fetch('/api/combined/env')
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
        error: 'Combined Vite bridge unavailable.',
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

export async function startCombinedInspection({
  files,
  objThresh,
  nmsThresh,
  calibrationQuantile,
  anomalyThreshold,
  minRegionArea,
  boxMarginPx,
  onEvent,
  onUploadProgress,
}) {
  if (!files || files.length === 0) {
    return { started: false, error: 'No images selected for combined inspection.' }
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

    const runRes = await fetch('/api/combined/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        sessionId,
        objThresh,
        nmsThresh,
        calibrationQuantile,
        anomalyThreshold,
        minRegionArea,
        boxMarginPx,
      }),
      signal: controller.signal,
    })

    if (!runRes.ok) {
      const errBody = await runRes.json().catch(() => ({}))
      return { started: false, error: errBody.error || 'Could not start combined inspection.' }
    }

    await readNdjsonStream(runRes, onEvent)
    return { started: true }
  } catch (err) {
    if (err.name === 'AbortError') {
      return { started: true, canceled: true }
    }
    await cancelCombinedInspection()
    throw err
  } finally {
    if (activeController === controller) {
      activeController = null
    }
    activeSessionId = null
  }
}

export async function cancelCombinedInspection() {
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
