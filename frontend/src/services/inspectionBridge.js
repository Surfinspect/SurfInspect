/**
 * Browser-to-Vite communication bridge for SurfInspect.
 *
 * Uploads browser-selected image files to the local Vite server middleware
 * (/api/inspect/*), which spawns Python inference and streams JSON-lines
 * progress and detection results back to React.
 */

const IMAGE_EXTENSIONS = new Set(['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'])

let activeSessionId = null
let activeController = null

function getExtension(name) {
  const dot = name.lastIndexOf('.')
  return dot >= 0 ? name.slice(dot).toLowerCase() : ''
}

export async function getEnvironmentInfo() {
  try {
    const res = await fetch('/api/env')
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
        error: 'SurfInspect Vite bridge unavailable.',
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

export function prepareSelectedFiles(fileList) {
  const rawFiles = Array.from(fileList || [])
    .filter((file) => IMAGE_EXTENSIONS.has(getExtension(file.name)))
    .sort((a, b) => {
      const pa = a.webkitRelativePath || a.name
      const pb = b.webkitRelativePath || b.name
      return pa.localeCompare(pb)
    })

  let folderLabel = ''
  if (rawFiles.length > 0) {
    const firstRel = rawFiles[0].webkitRelativePath || ''
    if (firstRel.includes('/')) {
      folderLabel = firstRel.split('/')[0]
    } else {
      folderLabel = `${rawFiles.length} selected image(s)`
    }
  }

  const files = rawFiles.map((file, idx) => ({
    id:
      typeof crypto !== 'undefined' && crypto.randomUUID
        ? crypto.randomUUID()
        : `file_${idx}_${Date.now()}`,
    filename: file.name,
    relativePath: file.webkitRelativePath || file.name,
    sizeBytes: file.size,
    file,
    objectUrl: URL.createObjectURL(file),
  }))

  return { folderLabel, files }
}

export function revokeFilePreviews(files) {
  for (const item of files || []) {
    if (item?.objectUrl) {
      URL.revokeObjectURL(item.objectUrl)
    }
  }
}

export async function uploadFilesInBatches(sessionId, files, signal, onUploadProgress) {
  const concurrency = 4
  let nextIndex = 0
  let uploadedCount = 0

  async function worker() {
    while (nextIndex < files.length) {
      const idx = nextIndex++
      const item = files[idx]
      const params = new URLSearchParams({
        sessionId,
        fileId: item.id,
        filename: item.filename,
        relativePath: item.relativePath,
      })

      const res = await fetch(`/api/inspect/upload?${params.toString()}`, {
        method: 'POST',
        body: item.file,
        signal,
      })
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}))
        throw new Error(errBody.error || `Failed to upload ${item.filename}`)
      }
      uploadedCount += 1
      onUploadProgress?.(uploadedCount, files.length)
    }
  }

  const workers = Array.from({ length: Math.min(concurrency, files.length) }, () => worker())
  await Promise.all(workers)
}

export async function readNdjsonStream(response, onEvent) {
  const reader = response.body?.getReader()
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
}

export async function startBatchInspection({
  files,
  objThresh,
  nmsThresh,
  onEvent,
  onUploadProgress,
}) {
  if (!files || files.length === 0) {
    return { started: false, error: 'No images selected for inspection.' }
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

    const runRes = await fetch('/api/inspect/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sessionId, objThresh, nmsThresh }),
      signal: controller.signal,
    })

    if (!runRes.ok) {
      const errBody = await runRes.json().catch(() => ({}))
      return { started: false, error: errBody.error || 'Could not start inspection.' }
    }

    await readNdjsonStream(runRes, onEvent)

    return { started: true }
  } catch (err) {
    if (err.name === 'AbortError') {
      return { started: true, canceled: true }
    }
    throw err
  } finally {
    if (activeController === controller) {
      activeController = null
    }
    activeSessionId = null
  }
}

export async function cancelBatchInspection() {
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
