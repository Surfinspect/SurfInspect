import { useEffect, useRef, useState } from 'react'
import {
  cancelAutoencoderInspection,
  getAutoencoderEnvironmentInfo,
  startAutoencoderInspection,
} from '../services/autoencoderBridge'
import { prepareSelectedFiles, revokeFilePreviews } from '../services/inspectionBridge'

function formatMetric(value, digits = 5) {
  return typeof value === 'number' && Number.isFinite(value)
    ? value.toFixed(digits)
    : '—'
}

export default function AutoencoderPanel({ hidden = false }) {
  const [envInfo, setEnvInfo] = useState(null)
  const [folderLabel, setFolderLabel] = useState('')
  const [selectedFiles, setSelectedFiles] = useState([])
  const [isRunning, setIsRunning] = useState(false)
  const [progress, setProgress] = useState({
    current: 0,
    total: 0,
    percent: 0,
    currentFile: '',
    device: '',
  })
  const [results, setResults] = useState([])
  const [summary, setSummary] = useState(null)
  const [error, setError] = useState('')

  const folderInputRef = useRef(null)
  const filesInputRef = useRef(null)
  const selectedFilesRef = useRef([])

  useEffect(() => {
    getAutoencoderEnvironmentInfo().then(setEnvInfo)
    if (folderInputRef.current) {
      folderInputRef.current.webkitdirectory = true
      folderInputRef.current.directory = true
    }
  }, [])

  useEffect(() => {
    selectedFilesRef.current = selectedFiles
  }, [selectedFiles])

  useEffect(() => {
    return () => {
      revokeFilePreviews(selectedFilesRef.current)
    }
  }, [])

  function handleFilesSelected(event) {
    const fileList = event.target.files
    if (!fileList || fileList.length === 0) return

    setError('')
    const { folderLabel: nextLabel, files } = prepareSelectedFiles(fileList)
    event.target.value = ''

    if (files.length === 0) {
      setError('No supported image files (.jpg, .jpeg, .png, .bmp, .tif, .tiff) found.')
      return
    }

    revokeFilePreviews(selectedFiles)
    setFolderLabel(nextLabel)
    setSelectedFiles(files)
    setResults([])
    setSummary(null)
    setProgress({ current: 0, total: 0, percent: 0, currentFile: '', device: '' })
  }

  function handleEvent(evt) {
    if (!evt || !evt.event) return

    if (evt.event === 'init') {
      setProgress({
        current: 0,
        total: evt.total || 0,
        percent: 0,
        currentFile: 'Loading Model B...',
        device: evt.device || '',
      })
    } else if (evt.event === 'progress') {
      setProgress((prev) => ({
        ...prev,
        current: evt.current ?? prev.current,
        total: evt.total ?? prev.total,
        percent: evt.percent ?? prev.percent,
        currentFile: evt.filename || '',
      }))
    } else if (evt.event === 'result') {
      if (!evt.result) return
      setResults((prev) => [...prev, evt.result])
      setProgress((prev) => ({
        ...prev,
        current: evt.current ?? prev.current,
        total: evt.total ?? prev.total,
        percent: evt.percent ?? prev.percent,
      }))
    } else if (evt.event === 'done') {
      setIsRunning(false)
      setSummary({
        total: evt.total,
        succeeded: evt.succeeded,
        failed: evt.failed,
        device: evt.device,
        vmax: evt.vmax,
      })
      setProgress((prev) => ({
        ...prev,
        current: evt.total ?? prev.total,
        percent: 100,
        currentFile: 'Completed',
      }))
    } else if (evt.event === 'fatal_error') {
      setIsRunning(false)
      setError(evt.error || 'Model B inference failed unexpectedly.')
    }
  }

  async function handleStart() {
    if (selectedFiles.length === 0 || isRunning) return
    setError('')
    setResults([])
    setSummary(null)
    setIsRunning(true)
    setProgress({
      current: 0,
      total: selectedFiles.length,
      percent: 0,
      currentFile: 'Uploading images to Vite server...',
      device: '',
    })

    try {
      const res = await startAutoencoderInspection({
        files: selectedFiles,
        onUploadProgress: (uploaded, total) => {
          setProgress((prev) => ({
            ...prev,
            currentFile: `Preparing images (${uploaded}/${total})...`,
          }))
        },
        onEvent: handleEvent,
      })
      if (!res.started) {
        setIsRunning(false)
        setError(res.error || 'Could not start Model B analysis.')
      } else {
        setIsRunning(false)
      }
    } catch (err) {
      setIsRunning(false)
      setError(err.message)
    }
  }

  async function handleCancel() {
    await cancelAutoencoderInspection()
    setIsRunning(false)
    setError('Model B analysis canceled by user.')
  }

  const canRun =
    selectedFiles.length > 0 &&
    !isRunning &&
    envInfo?.available &&
    envInfo?.autoencoderRepoExists &&
    envInfo?.predictScriptExists &&
    envInfo?.checkpointExists

  return (
    <div className={`autoencoder-panel${hidden ? ' model-panel-hidden' : ''}`}>
      <input
        ref={folderInputRef}
        type="file"
        multiple
        accept=".jpg,.jpeg,.png,.bmp,.tif,.tiff,image/*"
        style={{ display: 'none' }}
        onChange={handleFilesSelected}
      />
      <input
        ref={filesInputRef}
        type="file"
        multiple
        accept=".jpg,.jpeg,.png,.bmp,.tif,.tiff,image/*"
        style={{ display: 'none' }}
        onChange={handleFilesSelected}
      />

      {envInfo && !envInfo.available && (
        <div className="banner banner-error">{envInfo.error}</div>
      )}
      {envInfo?.available && !envInfo.autoencoderRepoExists && (
        <div className="banner banner-error">
          Autoencoder repo not found at <span className="mono">{envInfo.autoencoderRepo}</span>.
          Set <span className="mono">SURFINSPECT_AUTOENCODER_REPO</span> to the Component B
          checkout.
        </div>
      )}
      {envInfo?.available && !envInfo.predictScriptExists && (
        <div className="banner banner-error">
          Model B inference script not found at{' '}
          <span className="mono">{envInfo.predictScript}</span>.
        </div>
      )}
      {envInfo?.available && !envInfo.checkpointExists && (
        <div className="banner banner-error">
          Model B checkpoint not found at{' '}
          <span className="mono">{envInfo.checkpointPath}</span>. Download the Kaggle{' '}
          <span className="mono">best.pt</span> to{' '}
          <span className="mono">{envInfo.checkpointDefault}</span> or set{' '}
          <span className="mono">SURFINSPECT_AUTOENCODER_CHECKPOINT</span>.
        </div>
      )}
      {error && <div className="banner banner-error">{error}</div>}

      <section className="control-panel card">
        <div className="control-row">
          <button
            className="btn btn-secondary"
            onClick={() => folderInputRef.current?.click()}
            disabled={isRunning}
          >
            Select Image Folder
          </button>

          <button
            className="btn btn-secondary"
            onClick={() => filesInputRef.current?.click()}
            disabled={isRunning}
          >
            Select Images
          </button>

          <div className="folder-meta">
            <span className="label">Selection:</span>{' '}
            <span className="mono">{folderLabel || 'None selected'}</span>
          </div>

          <div className="count-badge">
            Total Images: <strong>{selectedFiles.length}</strong>
          </div>
        </div>

        <div className="control-row secondary-controls">
          <div className="ae-status">
            <span className="label">Model B:</span>{' '}
            {!envInfo ? (
              <span className="muted">checking...</span>
            ) : envInfo.checkpointExists ? (
              <span className="status-ok">checkpoint ready</span>
            ) : (
              <span className="status-err">checkpoint missing</span>
            )}
            {envInfo?.checkpointSource === 'env' && (
              <span className="muted"> (SURFINSPECT_AUTOENCODER_CHECKPOINT)</span>
            )}
          </div>

          <div className="action-buttons">
            {!isRunning ? (
              <button className="btn btn-primary" onClick={handleStart} disabled={!canRun}>
                Run Anomaly Analysis
              </button>
            ) : (
              <button className="btn btn-danger" onClick={handleCancel}>
                Cancel Analysis
              </button>
            )}
          </div>
        </div>

        {selectedFiles.length > 0 && (
          <details className="file-list-details" open={results.length === 0}>
            <summary>Selected Filenames ({selectedFiles.length})</summary>
            <ul className="file-list">
              {selectedFiles.map((file) => (
                <li key={file.id} title={file.relativePath}>
                  {file.relativePath || file.filename}
                </li>
              ))}
            </ul>
          </details>
        )}
      </section>

      {(isRunning || results.length > 0 || summary) && (
        <section className="progress-panel card">
          <div className="progress-header">
            <span>
              Progress: <strong>{progress.current}</strong> / {progress.total} images (
              {progress.percent}%)
            </span>
            <span className="mono current-file">{progress.currentFile}</span>
          </div>
          <div className="progress-track">
            <div
              className="progress-fill"
              style={{ width: `${Math.min(100, Math.max(0, progress.percent))}%` }}
            />
          </div>
          {summary && (
            <div className="summary-strip">
              <span>Processed: {summary.total}</span>
              <span className="text-ok">Succeeded: {summary.succeeded}</span>
              <span className={summary.failed > 0 ? 'text-err' : ''}>
                Errors: {summary.failed}
              </span>
              {summary.device && <span>Device: {summary.device}</span>}
              {typeof summary.vmax === 'number' && (
                <span>vmax: {formatMetric(summary.vmax, 4)}</span>
              )}
            </div>
          )}
        </section>
      )}

      <section className="card ae-results-card">
        <h2>Reconstruction-Error Results</h2>
        {results.length === 0 ? (
          <p className="empty-state">
            Select images and click &quot;Run Anomaly Analysis&quot; to render Model B
            heatmaps.
          </p>
        ) : (
          <div className="ae-results-grid">
            {results.map((result, index) => (
              <article
                key={result.fileId || result.path || index}
                className="ae-result-card"
              >
                <header className="ae-result-header">
                  <strong className="mono">{result.filename}</strong>
                  <span
                    className={
                      result.status === 'success' ? 'pill pill-ok' : 'pill pill-err'
                    }
                  >
                    {result.status}
                  </span>
                </header>

                {result.status === 'error' ? (
                  <p className="text-err">{result.error}</p>
                ) : (
                  <>
                    {result.heatmap_png && (
                      <img
                        className="ae-figure"
                        src={result.heatmap_png}
                        alt={`Model B heatmap for ${result.filename}`}
                      />
                    )}
                    <div className="ae-stats">
                      {result.image_size && (
                        <span>
                          Size: {result.image_size.width}×{result.image_size.height}
                        </span>
                      )}
                      <span>
                        Tiles: {result.tiles_scored} scored / {result.tiles_dropped}{' '}
                        skipped
                      </span>
                      <span>Error mean: {formatMetric(result.error_mean)}</span>
                      <span>p99: {formatMetric(result.error_p99)}</span>
                      <span>max: {formatMetric(result.error_max)}</span>
                      <span>vmax: {formatMetric(result.vmax, 4)}</span>
                    </div>
                    {result.heatmap_png && (
                      <a
                        className="btn btn-secondary ae-download"
                        href={result.heatmap_png}
                        download={`${String(result.filename || 'image').replace(
                          /\.[^.]+$/,
                          '',
                        )}_heatmap.png`}
                      >
                        Download PNG
                      </a>
                    )}
                  </>
                )}
              </article>
            ))}
          </div>
        )}
      </section>

      <p className="ae-note">
        Reconstruction-error visualization only — no anomaly threshold is applied.
        Higher error means the image differs more from the defect-free plates the
        autoencoder was trained on. Model B was trained on Fraunhofer steel plates
        (grayscale, ~2448×2050), not NEU-DET; heatmaps on NEU-DET crops are not
        meaningful.
      </p>
    </div>
  )
}
