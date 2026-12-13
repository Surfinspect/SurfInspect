import { useEffect, useMemo, useRef, useState } from 'react'
import {
  cancelCombinedInspection,
  getCombinedEnvironmentInfo,
  startCombinedInspection,
} from '../services/combinedBridge'
import { prepareSelectedFiles, revokeFilePreviews } from '../services/inspectionBridge'
import { NOVEL_DEFECT_COLOR, formatBbox, getClassColor } from '../utils/defectDisplay'

const DECISION_LABELS = {
  known_and_novel: { label: 'Known + Novel', className: 'pill-warn' },
  known_only: { label: 'Known Only', className: 'pill-known' },
  novel_only: { label: 'Novel Only', className: 'pill-novel' },
  clean: { label: 'Clean', className: 'pill-ok' },
  error: { label: 'Error', className: 'pill-err' },
}

function formatMetric(value, digits = 5) {
  return typeof value === 'number' && Number.isFinite(value)
    ? value.toFixed(digits)
    : '—'
}

export default function CombinedPanel({ hidden = false }) {
  const [envInfo, setEnvInfo] = useState(null)
  const [folderLabel, setFolderLabel] = useState('')
  const [selectedFiles, setSelectedFiles] = useState([])

  // Model A & Fusion parameters
  const [objThresh, setObjThresh] = useState(0.35)
  const [nmsThresh, setNmsThresh] = useState(0.4)
  const [thresholdMode, setThresholdMode] = useState('99.5')
  const [customThreshold, setCustomThreshold] = useState(0.008)
  const [minRegionArea, setMinRegionArea] = useState(64)
  const [boxMarginPx, setBoxMarginPx] = useState(8)

  const [isRunning, setIsRunning] = useState(false)
  const [progress, setProgress] = useState({
    current: 0,
    total: 0,
    percent: 0,
    currentFile: '',
    device: '',
  })
  const [initInfo, setInitInfo] = useState(null)
  const [results, setResults] = useState([])
  const [summary, setSummary] = useState(null)
  const [error, setError] = useState('')

  const [filterMode, setFilterMode] = useState('all')
  const [selectedResult, setSelectedResult] = useState(null)
  const [previewError, setPreviewError] = useState('')
  const [showKnownBoxes, setShowKnownBoxes] = useState(true)
  const [showNovelBoxes, setShowNovelBoxes] = useState(true)
  const [showHeatmapOverlay, setShowHeatmapOverlay] = useState(false)

  const folderInputRef = useRef(null)
  const filesInputRef = useRef(null)
  const selectedFilesRef = useRef([])

  useEffect(() => {
    getCombinedEnvironmentInfo().then(setEnvInfo)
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

  useEffect(() => {
    setPreviewError('')
  }, [selectedResult])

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
    setInitInfo(null)
    setSelectedResult(null)
    setProgress({ current: 0, total: 0, percent: 0, currentFile: '', device: '' })
  }

  function handleEvent(evt) {
    if (!evt || !evt.event) return

    if (evt.event === 'init') {
      setInitInfo(evt)
      setProgress({
        current: 0,
        total: evt.total || 0,
        percent: 0,
        currentFile: 'Loading Model A & Model B...',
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
        partialErrors: evt.partial_errors,
        failed: evt.failed,
        totalKnownDefects: evt.total_known_defects,
        totalNovelDefects: evt.total_novel_defects,
        totalCorroboratedKnown: evt.total_corroborated_known,
        decisionCounts: evt.decision_counts || {},
        device: evt.device,
        anomalyThreshold: evt.anomaly_threshold,
        thresholdSource: evt.threshold_source,
      })
      setProgress((prev) => ({
        ...prev,
        current: evt.total ?? prev.total,
        percent: 100,
        currentFile: 'Completed',
      }))
    } else if (evt.event === 'fatal_error') {
      setIsRunning(false)
      setError(evt.error || 'Combined inference process failed unexpectedly.')
    }
  }

  async function handleStart() {
    if (selectedFiles.length === 0 || isRunning) return
    setError('')
    setResults([])
    setSummary(null)
    setInitInfo(null)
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
      const res = await startCombinedInspection({
        files: selectedFiles,
        objThresh,
        nmsThresh,
        calibrationQuantile: thresholdMode === 'custom' ? 99.5 : Number(thresholdMode),
        anomalyThreshold: thresholdMode === 'custom' ? customThreshold : null,
        minRegionArea,
        boxMarginPx,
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
        setError(res.error || 'Could not start combined inspection.')
      } else {
        setIsRunning(false)
      }
    } catch (err) {
      setIsRunning(false)
      setError(err.message)
    }
  }

  async function handleCancel() {
    await cancelCombinedInspection()
    setIsRunning(false)
    setError('Combined inspection canceled by user.')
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
    if (filterMode === 'known') {
      return results.filter((r) => r.num_known_defects > 0)
    }
    if (filterMode === 'novel') {
      return results.filter((r) => r.num_novel_defects > 0)
    }
    if (filterMode === 'clean') {
      return results.filter((r) => r.decision === 'clean')
    }
    if (filterMode === 'errors') {
      return results.filter((r) => r.status === 'error' || r.status === 'partial_error')
    }
    return results
  }, [results, filterMode])

  const counts = useMemo(() => {
    let known = 0
    let novel = 0
    let clean = 0
    let errors = 0
    for (const r of results) {
      if (r.num_known_defects > 0) known += 1
      if (r.num_novel_defects > 0) novel += 1
      if (r.decision === 'clean') clean += 1
      if (r.status === 'error' || r.status === 'partial_error') errors += 1
    }
    return { all: results.length, known, novel, clean, errors }
  }, [results])

  const canRun =
    selectedFiles.length > 0 &&
    !isRunning &&
    envInfo?.available &&
    envInfo?.predictScriptExists &&
    envInfo?.modelARepoExists &&
    envInfo?.checkpointAExists &&
    envInfo?.autoencoderRepoExists &&
    envInfo?.checkpointBExists

  return (
    <div className={`combined-panel${hidden ? ' model-panel-hidden' : ''}`}>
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
      {envInfo?.available && !envInfo.modelARepoExists && (
        <div className="banner banner-error">
          Model A repository not found at <span className="mono">{envInfo.modelARepo}</span>.
          Set <span className="mono">SURFINSPECT_MODEL_REPO</span>.
        </div>
      )}
      {envInfo?.available && !envInfo.checkpointAExists && (
        <div className="banner banner-error">
          Model A checkpoint not found at <span className="mono">{envInfo.checkpointAPath}</span>.
        </div>
      )}
      {envInfo?.available && !envInfo.autoencoderRepoExists && (
        <div className="banner banner-error">
          Autoencoder repo not found at <span className="mono">{envInfo.autoencoderRepo}</span>.
          Set <span className="mono">SURFINSPECT_AUTOENCODER_REPO</span>.
        </div>
      )}
      {envInfo?.available && !envInfo.checkpointBExists && (
        <div className="banner banner-error">
          Model B checkpoint not found at <span className="mono">{envInfo.checkpointBPath}</span>.
          Download calibrated <span className="mono">best.pt</span> to{' '}
          <span className="mono">{envInfo.checkpointBDefault}</span> or set{' '}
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
          <div className="fusion-controls">
            <label className="threshold-field">
              Model A Conf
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
              NMS IoU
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
            <label className="threshold-field">
              Model B Threshold
              <select
                className="threshold-select"
                value={thresholdMode}
                disabled={isRunning}
                onChange={(e) => setThresholdMode(e.target.value)}
              >
                <option value="99">Calibrated p99</option>
                <option value="99.5">Calibrated p99.5 (vmax)</option>
                <option value="99.9">Calibrated p99.9</option>
                <option value="custom">Custom value</option>
              </select>
            </label>
            {thresholdMode === 'custom' && (
              <label className="threshold-field">
                Error Cutoff
                <input
                  type="number"
                  min="0.0001"
                  max="1.0"
                  step="0.001"
                  value={customThreshold}
                  disabled={isRunning}
                  onChange={(e) => setCustomThreshold(parseFloat(e.target.value) || 0.008)}
                />
              </label>
            )}
            <label className="threshold-field">
              Min Novel Area (px)
              <input
                type="number"
                min="4"
                max="10000"
                step="16"
                value={minRegionArea}
                disabled={isRunning}
                onChange={(e) => setMinRegionArea(Math.max(1, parseInt(e.target.value, 10) || 64))}
              />
            </label>
            <label className="threshold-field">
              Known Mask Margin (px)
              <input
                type="number"
                min="0"
                max="128"
                step="2"
                value={boxMarginPx}
                disabled={isRunning}
                onChange={(e) => setBoxMarginPx(Math.max(0, parseInt(e.target.value, 10) || 0))}
              />
            </label>
          </div>

          <div className="action-buttons">
            {!isRunning ? (
              <button className="btn btn-primary" onClick={handleStart} disabled={!canRun}>
                Run Combined Inspection
              </button>
            ) : (
              <button className="btn btn-danger" onClick={handleCancel}>
                Cancel Inspection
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
          {(summary || initInfo) && (
            <div className="summary-strip">
              {summary && (
                <>
                  <span>Processed: {summary.total}</span>
                  <span className="text-ok">Succeeded: {summary.succeeded}</span>
                  <span>
                    Known Defects (A): <strong>{summary.totalKnownDefects}</strong>
                  </span>
                  <span className="text-novel">
                    Newly Identified (B): <strong>{summary.totalNovelDefects}</strong>
                  </span>
                  <span>Corroborated Known: {summary.totalCorroboratedKnown}</span>
                  {summary.failed + summary.partialErrors > 0 && (
                    <span className="text-err">
                      Errors: {summary.failed + summary.partialErrors}
                    </span>
                  )}
                </>
              )}
              {(summary?.anomalyThreshold ?? initInfo?.anomaly_threshold) != null && (
                <span className="mono muted">
                  B Threshold: {summary?.anomalyThreshold ?? initInfo?.anomaly_threshold} (
                  {summary?.thresholdSource ?? initInfo?.threshold_source})
                </span>
              )}
            </div>
          )}
        </section>
      )}

      <section className="workspace-grid">
        <div className="card results-card">
          <div className="results-toolbar">
            <h2>Fused Inspection Results</h2>
            <div className="filter-tabs">
              <button
                className={filterMode === 'all' ? 'tab active' : 'tab'}
                onClick={() => setFilterMode('all')}
              >
                All ({counts.all})
              </button>
              <button
                className={filterMode === 'known' ? 'tab active' : 'tab'}
                onClick={() => setFilterMode('known')}
              >
                Known Defects ({counts.known})
              </button>
              <button
                className={filterMode === 'novel' ? 'tab active' : 'tab'}
                onClick={() => setFilterMode('novel')}
              >
                Newly Identified ({counts.novel})
              </button>
              <button
                className={filterMode === 'clean' ? 'tab active' : 'tab'}
                onClick={() => setFilterMode('clean')}
              >
                Clean ({counts.clean})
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
                ? 'Select images and click "Run Combined Inspection" to run Model A and Model B simultaneously with Decision Fusion.'
                : 'No results match the active filter.'}
            </p>
          ) : (
            <div className="table-wrap">
              <table className="results-table">
                <thead>
                  <tr>
                    <th>Filename</th>
                    <th>Decision</th>
                    <th>Known Defects (Model A)</th>
                    <th>Newly Identified (Model B)</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredResults.map((row) => {
                    const rowKey = row.fileId || row.path
                    const selectedKey = selectedResult?.fileId || selectedResult?.path
                    const isSelected = selectedKey === rowKey
                    const badge = DECISION_LABELS[row.decision] || DECISION_LABELS.error
                    return (
                      <tr
                        key={rowKey}
                        className={isSelected ? 'selected-row' : ''}
                        onClick={() => setSelectedResult(row)}
                      >
                        <td className="mono">{row.filename}</td>
                        <td>
                          <span className={`pill ${badge.className}`}>{badge.label}</span>
                        </td>
                        <td>
                          {row.status === 'error' ? (
                            <span className="text-err">{row.error}</span>
                          ) : row.known_defects.length === 0 ? (
                            <span className="muted">None</span>
                          ) : (
                            <div className="class-badges">
                              {row.known_defects.map((det) => (
                                <span
                                  key={det.id}
                                  className="defect-badge"
                                  style={{ borderColor: getClassColor(det.class_name) }}
                                >
                                  <span
                                    className="dot"
                                    style={{ backgroundColor: getClassColor(det.class_name) }}
                                  />
                                  {det.class_name} ({(det.confidence * 100).toFixed(0)}%)
                                  {det.corroborated_by_model_b && (
                                    <span className="corr-tag" title="Corroborated by Model B error">
                                      +B
                                    </span>
                                  )}
                                </span>
                              ))}
                            </div>
                          )}
                        </td>
                        <td>
                          {row.status === 'error' ? (
                            '—'
                          ) : row.novel_defects.length === 0 ? (
                            <span className="muted">None</span>
                          ) : (
                            <div className="class-badges">
                              {row.novel_defects.map((nov) => (
                                <span
                                  key={nov.id}
                                  className="defect-badge novel-badge"
                                  style={{ borderColor: NOVEL_DEFECT_COLOR }}
                                >
                                  <span
                                    className="dot"
                                    style={{ backgroundColor: NOVEL_DEFECT_COLOR }}
                                  />
                                  Novel #{nov.id + 1} ({nov.severity_ratio.toFixed(1)}× •{' '}
                                  {nov.area_px}px)
                                </span>
                              ))}
                            </div>
                          )}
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
          <h2>Fusion Inspector</h2>
          {!selectedResult ? (
            <p className="empty-state">
              Select a row to inspect separated known and newly identified defects.
            </p>
          ) : selectedResult.status === 'error' ? (
            <div className="error-detail">
              <div className="mono">{selectedResult.filename}</div>
              <p className="text-err">{selectedResult.error}</p>
            </div>
          ) : (
            <div className="inspector-body">
              <div className="inspector-meta">
                <div className="inspector-title-row">
                  <strong className="mono">{selectedResult.filename}</strong>
                  <span
                    className={`pill ${
                      (DECISION_LABELS[selectedResult.decision] || DECISION_LABELS.error).className
                    }`}
                  >
                    {(DECISION_LABELS[selectedResult.decision] || DECISION_LABELS.error).label}
                  </span>
                </div>
                <span className="muted">
                  {selectedResult.image_size?.width}×{selectedResult.image_size?.height} px •{' '}
                  {selectedResult.num_known_defects} known •{' '}
                  {selectedResult.num_novel_defects} newly identified
                </span>
                {selectedResult.error && (
                  <span className="text-err">{selectedResult.error}</span>
                )}
              </div>

              <div className="overlay-toggles">
                <label className="toggle-check">
                  <input
                    type="checkbox"
                    checked={showKnownBoxes}
                    onChange={(e) => setShowKnownBoxes(e.target.checked)}
                  />
                  Known (Model A)
                </label>
                <label className="toggle-check">
                  <input
                    type="checkbox"
                    checked={showNovelBoxes}
                    onChange={(e) => setShowNovelBoxes(e.target.checked)}
                  />
                  Novel (Model B)
                </label>
                <label className="toggle-check">
                  <input
                    type="checkbox"
                    checked={showHeatmapOverlay}
                    disabled={!selectedResult.model_b?.heatmap_overlay_png}
                    onChange={(e) => setShowHeatmapOverlay(e.target.checked)}
                  />
                  Heatmap Overlay
                </label>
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
                    {showHeatmapOverlay && selectedResult.model_b?.heatmap_overlay_png && (
                      <img
                        src={selectedResult.model_b.heatmap_overlay_png}
                        alt="Model B reconstruction error overlay"
                        className="heatmap-overlay"
                      />
                    )}
                    <svg
                      className="bbox-overlay"
                      viewBox={`0 0 ${selectedResult.image_size.width} ${selectedResult.image_size.height}`}
                      preserveAspectRatio="none"
                    >
                      {showKnownBoxes &&
                        selectedResult.known_defects.map((det) => {
                          const [x1, y1, x2, y2] = det.bbox
                          const color = getClassColor(det.class_name)
                          return (
                            <g key={`known-${det.id}`}>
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
                      {showNovelBoxes &&
                        selectedResult.novel_defects.map((nov) => {
                          const [x1, y1, x2, y2] = nov.bbox
                          return (
                            <g key={`novel-${nov.id}`}>
                              <rect
                                x={x1}
                                y={y1}
                                width={Math.max(1, x2 - x1)}
                                height={Math.max(1, y2 - y1)}
                                fill="rgba(244, 114, 182, 0.10)"
                                stroke={NOVEL_DEFECT_COLOR}
                                strokeWidth="2"
                                strokeDasharray="6 3"
                              />
                              <text
                                x={x1 + 2}
                                y={Math.max(10, y1 - 3)}
                                fill={NOVEL_DEFECT_COLOR}
                                fontSize="10"
                                fontWeight="bold"
                              >
                                NOVEL #{nov.id + 1} ({nov.severity_ratio.toFixed(1)}x)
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

              <div className="fusion-section">
                <h3>Already Known Defects (Model A · {selectedResult.num_known_defects})</h3>
                {selectedResult.known_defects.length === 0 ? (
                  <p className="muted">No known defect classes detected by Model A.</p>
                ) : (
                  <div className="det-detail-list">
                    {selectedResult.known_defects.map((det) => (
                      <div key={det.id} className="det-detail-item">
                        <span
                          className="defect-badge"
                          style={{ borderColor: getClassColor(det.class_name) }}
                        >
                          <span
                            className="dot"
                            style={{ backgroundColor: getClassColor(det.class_name) }}
                          />
                          {det.class_name} ({(det.confidence * 100).toFixed(1)}%)
                        </span>
                        <span
                          className={
                            det.corroborated_by_model_b ? 'pill pill-ok' : 'pill pill-muted'
                          }
                          title={`Model B max error: ${formatMetric(det.model_b_error_max)}`}
                        >
                          {det.corroborated_by_model_b ? 'B-corroborated' : 'A-only'}
                        </span>
                        <span className="mono">{formatBbox(det.bbox)}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="fusion-section">
                <h3>
                  Newly Identified Defects (Model B · {selectedResult.num_novel_defects})
                </h3>
                {selectedResult.novel_defects.length === 0 ? (
                  <p className="muted">
                    No unmasked reconstruction-error regions exceeded threshold (
                    {formatMetric(selectedResult.fusion_metadata?.anomaly_threshold, 5)}) with
                    area ≥ {selectedResult.fusion_metadata?.min_region_area} px.
                  </p>
                ) : (
                  <div className="det-detail-list">
                    {selectedResult.novel_defects.map((nov) => (
                      <div key={nov.id} className="det-detail-item">
                        <span
                          className="defect-badge"
                          style={{ borderColor: NOVEL_DEFECT_COLOR }}
                        >
                          <span
                            className="dot"
                            style={{ backgroundColor: NOVEL_DEFECT_COLOR }}
                          />
                          Novel #{nov.id + 1} ({nov.severity_ratio.toFixed(2)}×)
                        </span>
                        <span className="muted">
                          {nov.area_px} px • max {formatMetric(nov.error_max, 5)}
                        </span>
                        <span className="mono">{formatBbox(nov.bbox)}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {selectedResult.model_b?.heatmap_png && (
                <details className="ae-panel-details">
                  <summary>Model B 3-Panel Figure &amp; Fusion Metrics</summary>
                  <div className="ae-panel-details-body">
                    <img
                      className="ae-figure"
                      src={selectedResult.model_b.heatmap_png}
                      alt={`Model B 3-panel heatmap for ${selectedResult.filename}`}
                    />
                    <div className="ae-stats">
                      <span>Error mean: {formatMetric(selectedResult.model_b.error_mean)}</span>
                      <span>p99: {formatMetric(selectedResult.model_b.error_p99)}</span>
                      <span>max: {formatMetric(selectedResult.model_b.error_max)}</span>
                      <span>
                        Masked known px:{' '}
                        {selectedResult.fusion_metadata?.suppressed_anomaly_pixels ?? 0}
                      </span>
                      <span>
                        Novel anomaly px:{' '}
                        {selectedResult.fusion_metadata?.novel_anomaly_pixels ?? 0}
                      </span>
                    </div>
                  </div>
                </details>
              )}
            </div>
          )}
        </aside>
      </section>

      <p className="ae-note">
        Decision Fusion runs Model A (supervised 6-class NEU-DET detector) and Model B
        (unsupervised autoencoder) simultaneously, masking out known defect regions to surface
        newly identified anomalies. Note: Model B was trained on Fraunhofer steel plates
        (grayscale, ~2448×2050), not NEU-DET; anomaly maps on NEU-DET crops are not domain-matched.
      </p>
    </div>
  )
}
