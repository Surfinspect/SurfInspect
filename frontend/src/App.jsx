import { useEffect, useMemo, useRef, useState } from 'react'
import AutoencoderPanel from './components/AutoencoderPanel'
import CombinedPanel from './components/CombinedPanel'
import {
  cancelBatchInspection,
  getEnvironmentInfo,
  prepareSelectedFiles,
  revokeFilePreviews,
  startBatchInspection,
} from './services/inspectionBridge'
import { formatBbox, getClassColor } from './utils/defectDisplay'

export default function App() {
  const [activeModel, setActiveModel] = useState('a')
  const [envInfo, setEnvInfo] = useState(null)
  const [folderLabel, setFolderLabel] = useState('')
  const [selectedFiles, setSelectedFiles] = useState([])
  const [objThresh, setObjThresh] = useState(0.35)
  const [nmsThresh, setNmsThresh] = useState(0.4)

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
  const [globalError, setGlobalError] = useState('')

  const [filterMode, setFilterMode] = useState('all')
  const [selectedResult, setSelectedResult] = useState(null)
  const [previewError, setPreviewError] = useState('')

  const folderInputRef = useRef(null)
  const filesInputRef = useRef(null)
  const selectedFilesRef = useRef([])

  useEffect(() => {
    getEnvironmentInfo().then(setEnvInfo)
    if (folderInputRef.current) {
      folderInputRef.current.webkitdirectory = true
      folderInputRef.current.directory = true
    }
    return () => {
      revokeFilePreviews(selectedFilesRef.current)
    }
  }, [])

  useEffect(() => {
    selectedFilesRef.current = selectedFiles
  }, [selectedFiles])

  useEffect(() => {
    setPreviewError('')
  }, [selectedResult])

  function handleFilesSelected(event) {
    const fileList = event.target.files
    if (!fileList || fileList.length === 0) return

    setGlobalError('')
    const { folderLabel: nextLabel, files } = prepareSelectedFiles(fileList)
    event.target.value = ''

    if (files.length === 0) {
      setGlobalError('No supported image files (.jpg, .jpeg, .png, .bmp, .tif, .tiff) found.')
      return
    }

    revokeFilePreviews(selectedFiles)
    setFolderLabel(nextLabel)
    setSelectedFiles(files)
    setResults([])
    setSummary(null)
    setSelectedResult(null)
    setProgress({ current: 0, total: 0, percent: 0, currentFile: '', device: '' })
  }

  function handleInspectionEvent(evt) {
    if (!evt || !evt.event) return

    if (evt.event === 'init') {
      setProgress({
        current: 0,
        total: evt.total || 0,
        percent: 0,
        currentFile: 'Loading model...',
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
      const res = evt.result
      setResults((prev) => [...prev, res])
      setSelectedResult((prev) => prev || res)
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
        totalDetections: evt.total_detections,
        device: evt.device,
      })
      setProgress((prev) => ({
        ...prev,
        current: evt.total ?? prev.total,
        percent: 100,
        currentFile: 'Completed',
      }))
    } else if (evt.event === 'fatal_error') {
      setIsRunning(false)
      setGlobalError(evt.error || 'Inference process failed unexpectedly.')
    }
  }

  async function handleStartInspection() {
    if (selectedFiles.length === 0 || isRunning) return
    setGlobalError('')
    setResults([])
    setSummary(null)
    setSelectedResult(null)
    setIsRunning(true)
    setProgress({
      current: 0,
      total: selectedFiles.length,
      percent: 0,
      currentFile: 'Uploading images to Vite server...',
      device: '',
    })

    try {
      const res = await startBatchInspection({
        files: selectedFiles,
        objThresh,
        nmsThresh,
        onUploadProgress: (uploaded, total) => {
          setProgress((prev) => ({
            ...prev,
            currentFile: `Preparing images (${uploaded}/${total})...`,
          }))
        },
        onEvent: handleInspectionEvent,
      })
      if (!res.started) {
        setIsRunning(false)
        setGlobalError(res.error || 'Could not start inspection.')
      } else {
        setIsRunning(false)
      }
    } catch (err) {
      setIsRunning(false)
      setGlobalError(err.message)
    }
  }

  async function handleCancelInspection() {
    await cancelBatchInspection()
    setIsRunning(false)
    setGlobalError('Inspection canceled by user.')
  }

  const selectedPreviewUrl = useMemo(() => {
    if (!selectedResult || selectedResult.status === 'error') return ''
    const match = selectedFiles.find(
      (f) =>
        (selectedResult.fileId && f.id === selectedResult.fileId) ||
        f.relativePath === selectedResult.relativePath ||
        f.filename === selectedResult.filename
    )
    return match?.objectUrl || ''
  }, [selectedResult, selectedFiles])

  const filteredResults = useMemo(() => {
    if (filterMode === 'defects') {
      return results.filter((r) => r.status === 'success' && r.num_detections > 0)
    }
    if (filterMode === 'clean') {
      return results.filter((r) => r.status === 'success' && r.num_detections === 0)
    }
    if (filterMode === 'errors') {
      return results.filter((r) => r.status === 'error')
    }
    return results
  }, [results, filterMode])

  const counts = useMemo(() => {
    let defects = 0
    let clean = 0
    let errors = 0
    for (const r of results) {
      if (r.status === 'error') errors += 1
      else if (r.num_detections > 0) defects += 1
      else clean += 1
    }
    return { all: results.length, defects, clean, errors }
  }, [results])

  return (
    <div className="app-shell">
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

      <header className="app-header">
        <div>
          <h1>SurfInspect</h1>
          <p className="subtitle">
            {activeModel === 'a'
              ? 'Stage 1 — Supervised Steel Surface Defect Detection (Model A: ResNet-34 FPN)'
              : activeModel === 'b'
                ? 'Stage 2 — Unsupervised Reconstruction-Error Analysis (Model B: Convolutional Autoencoder)'
                : 'Combined — Concurrent Model A + Model B with Decision Fusion'}
          </p>
        </div>
        <div className="env-pill">
          {envInfo?.available ? (
            <span
              className={
                activeModel === 'a' && !envInfo.checkpointExists ? 'status-err' : 'status-ok'
              }
            >
              Vite Server Ready
              {activeModel === 'a' && !envInfo.checkpointExists ? ' • checkpoint missing' : ''}
              {progress.device ? ` • ${progress.device.toUpperCase()}` : ''}
            </span>
          ) : (
            <span className="status-err">Vite Bridge Missing</span>
          )}
        </div>
      </header>

      <nav className="model-tabs" aria-label="Inspection model">
        <button
          className={activeModel === 'a' ? 'model-tab active' : 'model-tab'}
          onClick={() => setActiveModel('a')}
        >
          Model A · Supervised
        </button>
        <button
          className={activeModel === 'b' ? 'model-tab active' : 'model-tab'}
          onClick={() => setActiveModel('b')}
        >
          Model B · Anomaly
        </button>
        <button
          className={activeModel === 'combined' ? 'model-tab active' : 'model-tab'}
          onClick={() => setActiveModel('combined')}
        >
          Combined · Fusion
        </button>
      </nav>

      {activeModel === 'a' && (
        <>
      {envInfo && !envInfo.available && (
        <div className="banner banner-error">{envInfo.error}</div>
      )}
      {globalError && <div className="banner banner-error">{globalError}</div>}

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
          <label className="threshold-field">
            Confidence Threshold
            <input
              type="number"
              min="0.05"
              max="0.95"
              step="0.05"
              value={objThresh}
              disabled={isRunning}
              onChange={(e) => setObjThresh(parseFloat(e.target.value) || 0.35)}
            />
          </label>
          <label className="threshold-field">
            NMS IoU Threshold
            <input
              type="number"
              min="0.1"
              max="0.9"
              step="0.05"
              value={nmsThresh}
              disabled={isRunning}
              onChange={(e) => setNmsThresh(parseFloat(e.target.value) || 0.4)}
            />
          </label>

          <div className="action-buttons">
            {!isRunning ? (
              <button
                className="btn btn-primary"
                onClick={handleStartInspection}
                disabled={selectedFiles.length === 0 || !envInfo?.available}
              >
                Start Inspection
              </button>
            ) : (
              <button className="btn btn-danger" onClick={handleCancelInspection}>
                Cancel Inspection
              </button>
            )}
          </div>
        </div>

        {selectedFiles.length > 0 && (
          <details className="file-list-details" open={results.length === 0}>
            <summary>
              Selected Filenames ({selectedFiles.length})
            </summary>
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
              <span>Total Detections: {summary.totalDetections}</span>
            </div>
          )}
        </section>
      )}

      <section className="workspace-grid">
        <div className="card results-card">
          <div className="results-toolbar">
            <h2>Inference Results</h2>
            <div className="filter-tabs">
              <button
                className={filterMode === 'all' ? 'tab active' : 'tab'}
                onClick={() => setFilterMode('all')}
              >
                All ({counts.all})
              </button>
              <button
                className={filterMode === 'defects' ? 'tab active' : 'tab'}
                onClick={() => setFilterMode('defects')}
              >
                Defects ({counts.defects})
              </button>
              <button
                className={filterMode === 'clean' ? 'tab active' : 'tab'}
                onClick={() => setFilterMode('clean')}
              >
                No Defects ({counts.clean})
              </button>
              <button
                className={filterMode === 'errors' ? 'tab active' : 'tab'}
                onClick={() => setFilterMode('errors')}
              >
                Errors ({counts.errors})
              </button>
            </div>
          </div>

          {filteredResults.length === 0 ? (
            <p className="empty-state">
              {results.length === 0
                ? 'Select an image folder and click "Start Inspection" to run Model A.'
                : 'No results match the active filter.'}
            </p>
          ) : (
            <div className="table-wrap">
              <table className="results-table">
                <thead>
                  <tr>
                    <th>Filename</th>
                    <th>Status</th>
                    <th>Detections</th>
                    <th>Classes &amp; Confidence</th>
                    <th>Bounding Boxes [x1, y1, x2, y2]</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredResults.map((row) => {
                    const rowKey = row.fileId || row.path
                    const selectedKey = selectedResult?.fileId || selectedResult?.path
                    const isSelected = selectedKey === rowKey
                    return (
                      <tr
                        key={rowKey}
                        className={isSelected ? 'selected-row' : ''}
                        onClick={() => setSelectedResult(row)}
                      >
                        <td className="mono">{row.filename}</td>
                        <td>
                          {row.status === 'success' ? (
                            <span className="pill pill-ok">success</span>
                          ) : (
                            <span className="pill pill-err">error</span>
                          )}
                        </td>
                        <td>{row.num_detections}</td>
                        <td>
                          {row.status === 'error' ? (
                            <span className="text-err">{row.error}</span>
                          ) : row.detections.length === 0 ? (
                            <span className="muted">None</span>
                          ) : (
                            <div className="class-badges">
                              {row.detections.map((det) => (
                                <span
                                  key={det.id}
                                  className="defect-badge"
                                  style={{ borderColor: getClassColor(det.class_name) }}
                                >
                                  <span
                                    className="dot"
                                    style={{ backgroundColor: getClassColor(det.class_name) }}
                                  />
                                  {det.class_name} ({(det.confidence * 100).toFixed(1)}%)
                                </span>
                              ))}
                            </div>
                          )}
                        </td>
                        <td className="mono bbox-cell">
                          {row.status === 'error'
                            ? '—'
                            : row.bounding_boxes.length === 0
                              ? '—'
                              : row.bounding_boxes.map((b, i) => (
                                  <div key={i}>{formatBbox(b)}</div>
                                ))}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <aside className="card inspector-card">
          <h2>Image Inspector</h2>
          {!selectedResult ? (
            <p className="empty-state">Select a result row to inspect bounding boxes.</p>
          ) : selectedResult.status === 'error' ? (
            <div className="error-detail">
              <div className="mono">{selectedResult.filename}</div>
              <p className="text-err">{selectedResult.error}</p>
            </div>
          ) : (
            <div className="inspector-body">
              <div className="inspector-meta">
                <strong className="mono">{selectedResult.filename}</strong>
                <span className="muted">
                  {selectedResult.image_size?.width}×{selectedResult.image_size?.height} px •{' '}
                  {selectedResult.num_detections} detection(s)
                </span>
              </div>

              <div className="preview-stage">
                {previewError ? (
                  <p className="text-err">{previewError}</p>
                ) : selectedPreviewUrl && selectedResult.image_size ? (
                  <div className="overlay-container">
                    <img
                      src={selectedPreviewUrl}
                      alt={selectedResult.filename}
                      className="preview-img"
                      onError={() =>
                        setPreviewError('Preview unavailable for this image format in browser.')
                      }
                    />
                    <svg
                      className="bbox-overlay"
                      viewBox={`0 0 ${selectedResult.image_size.width} ${selectedResult.image_size.height}`}
                      preserveAspectRatio="none"
                    >
                      {selectedResult.detections.map((det) => {
                        const [x1, y1, x2, y2] = det.bbox
                        const color = getClassColor(det.class_name)
                        return (
                          <g key={det.id}>
                            <rect
                              x={x1}
                              y={y1}
                              width={Math.max(1, x2 - x1)}
                              height={Math.max(1, y2 - y1)}
                              fill="none"
                              stroke={color}
                              strokeWidth="2"
                            />
                            <text
                              x={x1 + 2}
                              y={Math.max(10, y1 - 3)}
                              fill={color}
                              fontSize="10"
                              fontWeight="bold"
                            >
                              {det.class_name} {(det.confidence * 100).toFixed(0)}%
                            </text>
                          </g>
                        )
                      })}
                    </svg>
                  </div>
                ) : (
                  <p className="muted">Preview unavailable.</p>
                )}
              </div>

              <div className="det-detail-list">
                {selectedResult.detections.length === 0 ? (
                  <p className="muted">No known defects exceeded threshold.</p>
                ) : (
                  selectedResult.detections.map((det) => (
                    <div key={det.id} className="det-detail-item">
                      <span
                        className="defect-badge"
                        style={{ borderColor: getClassColor(det.class_name) }}
                      >
                        <span
                          className="dot"
                          style={{ backgroundColor: getClassColor(det.class_name) }}
                        />
                        {det.class_name}
                      </span>
                      <span>{(det.confidence * 100).toFixed(1)}%</span>
                      <span className="mono">{formatBbox(det.bbox)}</span>
                    </div>
                  ))
                )}
              </div>
            </div>
          )}
        </aside>
      </section>
        </>
      )}

      <AutoencoderPanel hidden={activeModel !== 'b'} />
      <CombinedPanel hidden={activeModel !== 'combined'} />
    </div>
  )
}
