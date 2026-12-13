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

const AUTOENCODER_REPO_CANDIDATES = [
  path.join(SURFINSPECT_ROOT, 'vendor', 'autoencoder'),
  path.join(SURFINSPECT_ROOT, '..', 'autoencoder'),
  path.join(SURFINSPECT_ROOT, '..', 'unsupervised', 'autoencoder'),
].map((candidate) => path.resolve(candidate))
const AUTOENCODER_PREDICT_SCRIPT = path.join(
  SURFINSPECT_ROOT,
  'inference',
  'predict_autoencoder.py',
)
const AUTOENCODER_CHECKPOINT_DEFAULT = path.join(
  SURFINSPECT_ROOT,
  'models',
  'autoencoder_best.pt',
)
const COMBINED_PREDICT_SCRIPT = path.join(
  SURFINSPECT_ROOT,
  'inference',
  'predict_combined.py',
)
const MODEL_A_REPO_CANDIDATES = [
  path.join(SURFINSPECT_ROOT, 'vendor', 'neu_det_yolo'),
  path.join(SURFINSPECT_ROOT, '..', 'neu_det_yolo'),
].map((candidate) => path.resolve(candidate))

function hasModelARepo(repoRoot) {
  return (
    fs.existsSync(path.join(repoRoot, 'detector_model.py')) &&
    fs.existsSync(path.join(repoRoot, 'inference.py'))
  )
}

function resolveModelARoot() {
  const explicit = process.env.SURFINSPECT_MODEL_REPO
  if (explicit) {
    return path.resolve(explicit)
  }
  const found = MODEL_A_REPO_CANDIDATES.find((candidate) => hasModelARepo(candidate))
  return found || MODEL_A_REPO_CANDIDATES[0]
}

function hasAutoencoderInfer(repoRoot) {
  return fs.existsSync(path.join(repoRoot, 'src', 'infer.py'))
}

function resolveAutoencoderRoot() {
  const explicit = process.env.SURFINSPECT_AUTOENCODER_REPO
  if (explicit) {
    return path.resolve(explicit)
  }
  const found = AUTOENCODER_REPO_CANDIDATES.find((candidate) => hasAutoencoderInfer(candidate))
  return found || AUTOENCODER_REPO_CANDIDATES[0]
}

function resolvePythonExecutable({ preferAutoencoder = false } = {}) {
  const autoencoderRoot = resolveAutoencoderRoot()
  const modelAVenvs = [
    path.resolve(SURFINSPECT_ROOT, '..', 'neu_det_yolo', '.venv', 'Scripts', 'python.exe'),
    path.resolve(SURFINSPECT_ROOT, '..', 'neu_det_yolo', '.venv', 'bin', 'python'),
  ]
  const modelBVenvs = [
    path.join(autoencoderRoot, '.venv', 'Scripts', 'python.exe'),
    path.join(autoencoderRoot, '.venv', 'bin', 'python'),
    path.resolve(SURFINSPECT_ROOT, '..', 'autoencoder', '.venv', 'Scripts', 'python.exe'),
  ]
  const orderedSiblingVenvs = preferAutoencoder
    ? [...modelBVenvs, ...modelAVenvs]
    : [...modelAVenvs, ...modelBVenvs]

  const candidates = [
    process.env.SURFINSPECT_PYTHON,
    path.join(SURFINSPECT_ROOT, '.venv', 'Scripts', 'python.exe'),
    ...orderedSiblingVenvs,
  ].filter(Boolean)

  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate
    }
  }
  return 'python'
}

function resolveAutoencoderCheckpoint() {
  const explicit = process.env.SURFINSPECT_AUTOENCODER_CHECKPOINT
  const candidate = explicit ? path.resolve(explicit) : AUTOENCODER_CHECKPOINT_DEFAULT
  try {
    if (fs.statSync(candidate).isDirectory()) {
      return path.join(candidate, 'best.pt')
    }
  } catch {
    // Missing paths are reported by /api/autoencoder/env and run validation.
  }
  return candidate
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

  function startPythonStream({ res, sessionId, session, pythonExe, args, cwd }) {
    res.statusCode = 200
    res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8')
    res.setHeader('Cache-Control', 'no-cache, no-transform')
    res.setHeader('X-Accel-Buffering', 'no')

    const child = spawn(pythonExe, args, {
      cwd,
      windowsHide: true,
      stdio: ['pipe', 'pipe', 'pipe'],
    })

    const runState = { child, sessionId, canceled: false }
    activeRun = runState

    let stdoutBuffer = ''
    let stderrBuffer = ''
    let receivedDone = false
    let receivedFatal = false

    const emitPayload = (payload) => {
      if (res.writableEnded) return
      if (payload.event === 'result' && payload.result) {
        payload = { ...payload, result: enrichResult(payload.result, session.files) }
      } else if (payload.event === 'progress' && payload.path) {
        const meta = enrichResult({ path: payload.path }, session.files)
        if (meta.fileId) {
          payload = {
            ...payload,
            fileId: meta.fileId,
            filename: meta.filename,
            relativePath: meta.relativePath,
          }
        }
      } else if (payload.event === 'done') {
        receivedDone = true
        if (Array.isArray(payload.results)) {
          payload = {
            ...payload,
            results: payload.results.map((item) => enrichResult(item, session.files)),
          }
        }
      } else if (payload.event === 'fatal_error') {
        receivedFatal = true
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

      if (!receivedDone && !receivedFatal && !runState.canceled && signal !== 'SIGTERM') {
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

    if (req.method === 'GET' && url.pathname === '/api/autoencoder/env') {
      const autoencoderRepo = resolveAutoencoderRoot()
      const checkpointPath = resolveAutoencoderCheckpoint()
      sendJson(res, 200, {
        available: true,
        mode: 'vite',
        pythonExecutable: resolvePythonExecutable({ preferAutoencoder: true }),
        autoencoderRepo,
        autoencoderRepoExists: hasAutoencoderInfer(autoencoderRepo),
        predictScript: AUTOENCODER_PREDICT_SCRIPT,
        predictScriptExists: fs.existsSync(AUTOENCODER_PREDICT_SCRIPT),
        checkpointPath,
        checkpointDefault: AUTOENCODER_CHECKPOINT_DEFAULT,
        checkpointExists: fs.existsSync(checkpointPath),
        checkpointSource: process.env.SURFINSPECT_AUTOENCODER_CHECKPOINT
          ? 'env'
          : 'default',
      })
      return
    }

    if (req.method === 'GET' && url.pathname === '/api/combined/env') {
      const modelARepo = resolveModelARoot()
      const autoencoderRepo = resolveAutoencoderRoot()
      const checkpointBPath = resolveAutoencoderCheckpoint()
      sendJson(res, 200, {
        available: true,
        mode: 'vite',
        pythonExecutable: resolvePythonExecutable({ preferAutoencoder: true }),
        predictScript: COMBINED_PREDICT_SCRIPT,
        predictScriptExists: fs.existsSync(COMBINED_PREDICT_SCRIPT),
        modelARepo,
        modelARepoExists: hasModelARepo(modelARepo),
        checkpointAPath: CHECKPOINT_PATH,
        checkpointAExists: fs.existsSync(CHECKPOINT_PATH),
        autoencoderRepo,
        autoencoderRepoExists: hasAutoencoderInfer(autoencoderRepo),
        checkpointBPath,
        checkpointBDefault: AUTOENCODER_CHECKPOINT_DEFAULT,
        checkpointBExists: fs.existsSync(checkpointBPath),
        checkpointBSource: process.env.SURFINSPECT_AUTOENCODER_CHECKPOINT
          ? 'env'
          : 'default',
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
        if (body?.sessionId && activeRun.sessionId !== body.sessionId) {
          cleanupSession(body.sessionId)
          sendJson(res, 200, { canceled: false })
          return
        }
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

      startPythonStream({
        res,
        sessionId,
        session,
        pythonExe,
        args,
        cwd: path.join(SURFINSPECT_ROOT, 'inference'),
      })
      return
    }

    if (req.method === 'POST' && url.pathname === '/api/autoencoder/run') {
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

      const pythonExe = resolvePythonExecutable({ preferAutoencoder: true })
      const checkpointPath = resolveAutoencoderCheckpoint()

      if (!fs.existsSync(AUTOENCODER_PREDICT_SCRIPT)) {
        cleanupSession(sessionId)
        sendJson(res, 500, {
          started: false,
          error: `Model B inference script not found: ${AUTOENCODER_PREDICT_SCRIPT}`,
        })
        return
      }
      if (!fs.existsSync(checkpointPath)) {
        cleanupSession(sessionId)
        sendJson(res, 500, {
          started: false,
          error:
            `Model B checkpoint not found: ${checkpointPath}. ` +
            'Download the Kaggle best.pt to models/autoencoder_best.pt or set ' +
            'SURFINSPECT_AUTOENCODER_CHECKPOINT.',
        })
        return
      }

      const args = [
        AUTOENCODER_PREDICT_SCRIPT,
        '--stdin-json',
        '--stream',
        '--checkpoint',
        checkpointPath,
      ]
      if (Number.isFinite(Number(body?.maxSize)) && Number(body.maxSize) > 0) {
        args.push('--max-size', String(Number(body.maxSize)))
      }
      if (Number.isFinite(Number(body?.stride)) && Number(body.stride) > 0) {
        args.push('--stride', String(Number(body.stride)))
      }

      startPythonStream({
        res,
        sessionId,
        session,
        pythonExe,
        args,
        cwd: path.join(SURFINSPECT_ROOT, 'inference'),
      })
      return
    }

    if (req.method === 'POST' && url.pathname === '/api/combined/run') {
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

      const pythonExe = resolvePythonExecutable({ preferAutoencoder: true })
      const checkpointBPath = resolveAutoencoderCheckpoint()

      if (!fs.existsSync(COMBINED_PREDICT_SCRIPT)) {
        cleanupSession(sessionId)
        sendJson(res, 500, {
          started: false,
          error: `Combined inference script not found: ${COMBINED_PREDICT_SCRIPT}`,
        })
        return
      }
      if (!fs.existsSync(CHECKPOINT_PATH)) {
        cleanupSession(sessionId)
        sendJson(res, 500, {
          started: false,
          error: `Model A checkpoint not found: ${CHECKPOINT_PATH}`,
        })
        return
      }
      if (!fs.existsSync(checkpointBPath)) {
        cleanupSession(sessionId)
        sendJson(res, 500, {
          started: false,
          error:
            `Model B checkpoint not found: ${checkpointBPath}. ` +
            'Download the Kaggle best.pt to models/autoencoder_best.pt or set ' +
            'SURFINSPECT_AUTOENCODER_CHECKPOINT.',
        })
        return
      }

      const objThresh = Number.isFinite(Number(body?.objThresh)) ? Number(body.objThresh) : 0.35
      const nmsThresh = Number.isFinite(Number(body?.nmsThresh)) ? Number(body.nmsThresh) : 0.4
      const minRegionArea = Number.isFinite(Number(body?.minRegionArea))
        ? Math.max(1, Math.round(Number(body.minRegionArea)))
        : 64
      const boxMarginPx = Number.isFinite(Number(body?.boxMarginPx))
        ? Math.max(0, Math.round(Number(body.boxMarginPx)))
        : 8

      const args = [
        COMBINED_PREDICT_SCRIPT,
        '--stdin-json',
        '--stream',
        '--checkpoint-a',
        CHECKPOINT_PATH,
        '--checkpoint-b',
        checkpointBPath,
        '--obj-thresh',
        String(objThresh),
        '--nms-thresh',
        String(nmsThresh),
        '--min-region-area',
        String(minRegionArea),
        '--box-margin-px',
        String(boxMarginPx),
      ]

      if (
        body?.anomalyThreshold !== null &&
        body?.anomalyThreshold !== undefined &&
        body?.anomalyThreshold !== '' &&
        Number.isFinite(Number(body.anomalyThreshold)) &&
        Number(body.anomalyThreshold) > 0
      ) {
        args.push('--anomaly-threshold', String(Number(body.anomalyThreshold)))
      } else {
        const quantile = Number.isFinite(Number(body?.calibrationQuantile))
          ? Number(body.calibrationQuantile)
          : 99.5
        args.push('--calibration-quantile', String(quantile))
      }

      startPythonStream({
        res,
        sessionId,
        session,
        pythonExe,
        args,
        cwd: path.join(SURFINSPECT_ROOT, 'inference'),
      })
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
