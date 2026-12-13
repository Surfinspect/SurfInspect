# SurfInspect

Local steel-surface inspection UI with two models and a combined decision-fusion flow behind one React + Vite frontend:

- **Model A · Supervised** — ResNet-34 FPN detector (6 NEU-DET defect classes: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`). Draws bounding boxes and confidence scores.
- **Model B · Anomaly** — convolutional autoencoder that scores tiled grayscale images and renders a 3-panel reconstruction-error figure (`input | reconstruction | heatmap`) plus numeric error stats.
- **Combined · Fusion** — runs Model A and Model B concurrently per image and applies decision fusion (`inference/decision_fusion.py`) to separate **known defects** (Model A detections corroborated with Model B reconstruction error) from **novel anomaly regions** (Model B pixel-error regions outside padded Model A boxes).

There is no FastAPI/Flask backend. The HTTP API is Vite middleware in `frontend/vite/inspectPlugin.js`; it spawns the Python inference CLIs and streams NDJSON progress/results to the browser. Model B heatmaps and fusion overlays are returned inline as base64 PNG data URLs.

---

## Project structure

```text
SurfInspect/
├── .venv/                                # Local Python 3.10+ env for Models A, B, and Combined (gitignored)
├── vendor/                               # Bundled model implementations (self-contained defaults)
│   ├── neu_det_yolo/                     # Model A detector, anchors, box utils, NMS, dataset preprocessing
│   └── autoencoder/src/                  # Model B autoencoder, tiling inference, transforms, checkpoint utils
├── models/
│   ├── neu_det_detector_best.pt          # Model A checkpoint (tracked)
│   ├── autoencoder_best.pt               # Model B calibrated checkpoint (gitignored, add locally)
│   └── calibration.json                  # Optional local calibration metadata (gitignored)
├── inference/
│   ├── cli_utils.py                      # Shared --images/--folder/--manifest/--stdin-json parsing
│   ├── model_loader.py                   # Loads ResNetFPNDetector + anchors (prefers vendor/neu_det_yolo)
│   ├── preprocessing.py                  # Model A 320x320 RGB + ImageNet normalization
│   ├── model_a_supervised.py             # Model A interface / result schema
│   ├── predict.py                        # Model A batch CLI (NDJSON streaming)
│   ├── model_b_autoencoder.py            # Model B adapter (prefers vendor/autoencoder)
│   ├── predict_autoencoder.py            # Model B batch CLI (NDJSON streaming)
│   ├── decision_fusion.py                # Known-defect corroboration + novel anomaly region extraction
│   ├── predict_combined.py               # Combined Model A + Model B + Fusion CLI (NDJSON streaming)
│   └── requirements.txt                  # Python runtime dependencies
├── frontend/
│   ├── vite/inspectPlugin.js             # /api/env, /api/autoencoder/env, /api/combined/env, /api/inspect/*
│   └── src/
│       ├── services/inspectionBridge.js  # Model A transport + shared upload helpers
│       ├── services/autoencoderBridge.js # Model B transport
│       ├── services/combinedBridge.js    # Combined · Fusion transport
│       ├── components/AutoencoderPanel.jsx
│       ├── components/CombinedPanel.jsx
│       ├── utils/defectDisplay.js
│       ├── App.jsx                       # Model A UI + Model A / B / Combined tabs
│       └── App.css
└── Start-SurfInspect.bat
```

---

## Prerequisites

1. **Python 3.10+** with the shared environment. `frontend/vite/inspectPlugin.js` looks for `<repo>/.venv/Scripts/python.exe` first (after `SURFINSPECT_PYTHON`):
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r inference\requirements.txt
   ```
   *(For GPU acceleration with CUDA, install the matching CUDA `torch`/`torchvision` wheels before or alongside `inference/requirements.txt`.)*
   Override the interpreter with `SURFINSPECT_PYTHON`.
2. **Node.js LTS** and frontend dependencies:
   ```powershell
   cd frontend
   npm install
   ```

### Model sources & checkpoints

Both model implementations are bundled under `vendor/`, so no external sibling repositories are required. You can still override them with environment variables if needed:

| Model | Default bundled source | Fallback sibling path | Env override |
| --- | --- | --- | --- |
| A | `vendor/neu_det_yolo` | `../neu_det_yolo` | `SURFINSPECT_MODEL_REPO` |
| B | `vendor/autoencoder` | `../autoencoder`, `../unsupervised/autoencoder` | `SURFINSPECT_AUTOENCODER_REPO` |

- **Model A checkpoint:** `models/neu_det_detector_best.pt` is tracked in git.
- **Model B checkpoint:** `models/autoencoder_best.pt` is **gitignored** (needed for **Model B · Anomaly** and **Combined · Fusion**). Place your calibrated `best.pt` there or set `SURFINSPECT_AUTOENCODER_CHECKPOINT`:
  ```powershell
  copy <download>\best.pt models\autoencoder_best.pt
  # or point at a run directory / file:
  $env:SURFINSPECT_AUTOENCODER_CHECKPOINT = 'C:\path\to\run\best.pt'
  ```
  The checkpoint must include `config` (`config_version == 1`) and `calibration`. If a raw training checkpoint lacks `calibration`, calibrate it using `vendor/autoencoder`:
  ```powershell
  cd vendor\autoencoder
  ..\..\.venv\Scripts\python.exe -m src.calibrate --checkpoint ..\..\models\autoencoder_best.pt
  ```

---

## Running

```powershell
cd frontend
npm run dev       # dev server + /api middleware
npm run build     # bundles to frontend/dist
npm run preview   # serves dist + /api middleware
```

Or from the repo root: `Start-SurfInspect.bat` (adds Node to PATH, opens the browser).

### Standalone CLIs

```powershell
# Model A
.\.venv\Scripts\python.exe inference\predict.py --folder <dir> --stream
.\.venv\Scripts\python.exe inference\predict.py --images a.jpg b.jpg --device cpu

# Model B (calibrated checkpoint required)
.\.venv\Scripts\python.exe inference\predict_autoencoder.py `
  --checkpoint models\autoencoder_best.pt --images a.png --stream

# Combined · Fusion (Model A + Model B)
.\.venv\Scripts\python.exe inference\predict_combined.py `
  --images a.png --stream
```

All CLIs emit one JSON object per stdout line (`init`, `progress`, `result`, `done`, or `fatal_error`). Keep stdout pure NDJSON in `--stream` mode; the middleware silently drops non-JSON lines.

---

## Model B & Fusion notes

- **Trained on Fraunhofer steel plates** (grayscale, roughly 2448×2050), not NEU-DET. Heatmaps on NEU-DET crops are not meaningful; the UI notes this.
- In standalone **Model B · Anomaly**, output is a **visualization only** — there is no image-level anomaly score or threshold. Higher reconstruction error means the image differs more from the defect-free plates the autoencoder learned.
- In **Combined · Fusion**, pixel reconstruction error is thresholded using calibrated `pixel_error_quantiles` (default quantile `99.5`, overridable via `--anomaly-threshold`) to corroborate Model A boxes and extract novel anomaly regions outside padded Model A boxes (`--min-region-area`, `--box-margin-px`).
- `src.infer.prepare_image()` prints to stdout; `inference/model_b_autoencoder.py` redirects that to stderr so NDJSON stays clean.

---

## Contracts and gotchas

- `/api/*` exists only while `vite` (dev or preview) runs. Serving `frontend/dist` with a plain static server gives 404s for inspection endpoints.
- Only one inspection run (Model A, Model B, or Combined) is allowed at a time; concurrent requests get `409`.
- `inference/` uses flat imports; `predict.py`, `predict_autoencoder.py`, and `predict_combined.py` add their own directory to `sys.path`.
- Model A results use `ModelInferenceResult` / `DetectionItem` (`model_id: "model_a"`), Model B emits `AutoencoderInferenceResult` (`model_id: "model_b"`), and Combined emits `CombinedInferenceResult` (`model_id: "combined"`).
- Bounding boxes in Model A `bbox` are clamped to original image pixels; `bbox_model_space` keeps the 320×320 detector coordinates.
- There are no test/lint/typecheck scripts. Verify with `npm run build` and real inference runs.
