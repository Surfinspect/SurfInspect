import { spawn } from 'node:child_process'
import crypto from 'node:crypto'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const SURFINSPECT_ROOT = path.resolve(__dirname, '..', '..')
const PREDICT_SCRIPT = path.join(SURFINSPECT_ROOT, 'inference', 'predict.py')
const CHECKPOINT_PATH = path.join(SURFINSPECT_ROOT, 'models', 'neu_det_detector_best.pt')
const IMAGE_EXTENSIONS = new Set(['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'])

function resolvePythonExecutable() {
  const candidates = [
    process.env.SURFINSPECT_PYTHON,
    path.resolve(SURFINSPECT_ROOT, '..', 'neu_det_yolo', '.venv', 'Scripts', 'python.exe'),
    path.join(SURFINSPECT_ROOT, '.venv', 'Scripts', 'python.exe'),
    path.resolve(SURFINSPECT_ROOT, '..', 'neu_det_yolo', '.venv', 'bin', 'python'),
  ].filter(Boolean)

  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate
    }
  }
  return 'python'
}

function sendJson(res, statusCode, payload) {
  res.statusCode = statusCode
  res.setHeader('Content-Type', 'application/json; charset=utf-8')
  res.end(JSON.stringify(payload))
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    let raw = ''
    req.on('data', (chunk) => {
      raw += chunk.toString('utf8')
    })
    req.on('end', () => {
      if (!raw.trim()) {
        resolve({})
        return
      }
      try {
        resolve(JSON.parse(raw))
      } catch (err) {
        reject(err)
      }
    })
    req.on('error', reject)
  })
}

function sanitizeFilename(name, index) {
  const base = path.basename(name || `image_${index}.jpg`).replace(/[^a-zA-Z0-9._-]/g, '_')
  const ext = path.extname(base).toLowerCase()
  const safeExt = IMAGE_EXTENSIONS.has(ext) ? ext : '.bin'
  const stem = path.basename(base, path.extname(base)) || 'image'
  return `${String(index).padStart(5, '0')}_${stem}${safeExt}`
}

function enrichResult(result, fileMap) {
  if (!result || !result.path) return result
  const meta = fileMap.get(path.resolve(result.path))
  if (!meta) return result
  return {
    ...result,
    fileId: meta.fileId,
    filename: meta.filename,
    relativePath: meta.relativePath,
  }
}

function createMiddleware() {
  const sessions = new Map()
  let activeRun = null

  function cleanupSession(sessionId) {
    const session = sessions.get(sessionId)
    if (!session) return
    sessions.delete(sessionId)
    try {
      fs.rmSync(session.dir, { recursive: true, force: true })
    } catch {
      // Ignore cleanup errors on temp files
    }
  }

  return async function surfInspectMiddleware(req, res, next) {
    const url = new URL(req.url || '/', 'http://localhost')
    if (!url.pathname.startsWith('/api/')) {
      next()
      return
    }

    if (req.method === 'GET' && url.pathname === '/api/env') {
      sendJson(res, 200, {
        available: true,
        mode: 'vite',
        pythonExecutable: resolvePythonExecutable(),
        predictScript: PREDICT_SCRIPT,
        checkpointPath: CHECKPOINT_PATH,
        checkpointExists: fs.existsSync(CHECKPOINT_PATH),
        predictScriptExists: fs.existsSync(PREDICT_SCRIPT),
      })
      return
    }

    if (req.method === 'POST' && url.pathname === '/api/inspect/session') {
      const sessionId = crypto.randomUUID()
      const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'surfinspect-'))
      sessions.set(sessionId, { dir, files: new Map(), counter: 0 })
      sendJson(res, 200, { sessionId })
      return
    }

    if (req.method === 'POST' && url.pathname === '/api/inspect/upload') {
      const sessionId = url.searchParams.get('sessionId') || ''
      const fileId = url.searchParams.get('fileId') || ''
      const filename = url.searchParams.get('filename') || 'image'
      const relativePath = url.searchParams.get('relativePath') || filename

      const session = sessions.get(sessionId)
      if (!session) {
        sendJson(res, 404, { ok: false, error: 'Inspection session not found or expired.' })
        return
      }

      session.counter += 1
      const destPath = path.join(session.dir, sanitizeFilename(filename, session.counter))

      try {
        await new Promise((resolve, reject) => {
          const out = fs.createWriteStream(destPath)
          req.pipe(out)
          out.on('finish', resolve)
          out.on('error', reject)
          req.on('error', reject)
        })

        session.files.set(path.resolve(destPath), {
          fileId,
          filename,
          relativePath,
        })
        sendJson(res, 200, { ok: true, fileId })
      } catch (err) {
        sendJson(res, 500, { ok: false, error: err.message })
      }
      return
    }

    if (req.method === 'POST' && url.pathname === '/api/inspect/cancel') {
      let body = {}
      try {
        body = await readJsonBody(req)
      } catch {
        body = {}
      }
      if (activeRun && activeRun.child && !activeRun.child.killed) {
        activeRun.canceled = true
        activeRun.child.kill('SIGTERM')
        cleanupSession(activeRun.sessionId)
        activeRun = null
        sendJson(res, 200, { canceled: true })
        return
      }
      if (body?.sessionId) {
        cleanupSession(body.sessionId)
        sendJson(res, 200, { canceled: true })
        return
      }
      sendJson(res, 200, { canceled: false })
      return
    }

    if (req.method === 'POST' && url.pathname === '/api/inspect/run') {
      let body
      try {
        body = await readJsonBody(req)
      } catch {
        sendJson(res, 400, { started: false, error: 'Invalid JSON request body.' })
        return
      }

      const sessionId = body?.sessionId
      const session = sessions.get(sessionId)
      if (!session || session.files.size === 0) {
        if (sessionId) cleanupSession(sessionId)
        sendJson(res, 400, { started: false, error: 'No uploaded images found for session.' })
        return
      }

      if (activeRun && activeRun.child && !activeRun.child.killed) {
        cleanupSession(sessionId)
        sendJson(res, 409, { started: false, error: 'An inspection batch is already running.' })
        return
      }

      const pythonExe = resolvePythonExecutable()
      if (!fs.existsSync(PREDICT_SCRIPT)) {
        cleanupSession(sessionId)
        sendJson(res, 500, { started: false, error: `Inference script not found: ${PREDICT_SCRIPT}` })
        return
      }
      if (!fs.existsSync(CHECKPOINT_PATH)) {
        cleanupSession(sessionId)
        sendJson(res, 500, { started: false, error: `Model checkpoint not found: ${CHECKPOINT_PATH}` })
        return
      }

      const objThresh = Number.isFinite(Number(body?.objThresh)) ? Number(body.objThresh) : 0.35
      const nmsThresh = Number.isFinite(Number(body?.nmsThresh)) ? Number(body.nmsThresh) : 0.4

      const args = [
        PREDICT_SCRIPT,
        '--stdin-json',
        '--stream',
        '--checkpoint',
        CHECKPOINT_PATH,
        '--obj-thresh',
        String(objThresh),
        '--nms-thresh',
        String(nmsThresh),
      ]

      res.statusCode = 200
      res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8')
      res.setHeader('Cache-Control', 'no-cache, no-transform')
      res.setHeader('X-Accel-Buffering', 'no')

      const child = spawn(pythonExe, args, {
        cwd: path.join(SURFINSPECT_ROOT, 'inference'),
        windowsHide: true,
        stdio: ['pipe', 'pipe', 'pipe'],
      })

      const runState = { child, sessionId, canceled: false }
      activeRun = runState

      let stdoutBuffer = ''
      let stderrBuffer = ''
      let receivedDone = false

      const emitPayload = (payload) => {
        if (res.writableEnded) return
        if (payload.event === 'result' && payload.result) {
          payload = { ...payload, result: enrichResult(payload.result, session.files) }
        } else if (payload.event === 'done' && Array.isArray(payload.results)) {
          receivedDone = true
          payload = {
            ...payload,
            results: payload.results.map((item) => enrichResult(item, session.files)),
          }
        }
        res.write(JSON.stringify(payload) + '\n')
      }

      child.stdout.on('data', (chunk) => {
        stdoutBuffer += chunk.toString('utf8')
        const lines = stdoutBuffer.split(/\r?\n/)
        stdoutBuffer = lines.pop() || ''

        for (const line of lines) {
          const trimmed = line.trim()
          if (!trimmed) continue
          try {
            emitPayload(JSON.parse(trimmed))
          } catch {
            // Ignore non-JSON log lines if any library prints stdout warnings
          }
        }
      })

      child.stderr.on('data', (chunk) => {
        stderrBuffer += chunk.toString('utf8')
      })

      child.on('error', (err) => {
        if (activeRun === runState) activeRun = null
        cleanupSession(sessionId)
        emitPayload({
          event: 'fatal_error',
          error: `Failed to start Python inference process (${pythonExe}): ${err.message}`,
        })
        if (!res.writableEnded) res.end()
      })

      child.on('close', (code, signal) => {
        if (stdoutBuffer.trim()) {
          try {
            emitPayload(JSON.parse(stdoutBuffer.trim()))
          } catch {
            // ignore trailing non-JSON
          }
        }

        if (activeRun === runState) activeRun = null
        cleanupSession(sessionId)

        if (!receivedDone && !runState.canceled && signal !== 'SIGTERM') {
          const errText = stderrBuffer.trim() || `Inference process exited with code ${code}`
          emitPayload({ event: 'fatal_error', error: errText })
        }

        if (!res.writableEnded) res.end()
      })

      res.on('close', () => {
        if (!res.writableEnded && !child.killed) {
          runState.canceled = true
          child.kill('SIGTERM')
          cleanupSession(sessionId)
          if (activeRun === runState) activeRun = null
        }
      })

      child.stdin.write(JSON.stringify({ images: Array.from(session.files.keys()) }))
      child.stdin.end()
      return
    }

    sendJson(res, 404, { error: `Unknown endpoint: ${url.pathname}` })
  }
}

export function surfInspectPlugin() {
  return {
    name: 'surfinspect-bridge',
    configureServer(server) {
      server.middlewares.use(createMiddleware())
    },
    configurePreviewServer(server) {
      server.middlewares.use(createMiddleware())
    },
  }
}
