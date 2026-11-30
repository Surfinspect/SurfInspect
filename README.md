# SurfInspect

Local steel-surface inspection UI with two independent models behind one React +
Vite frontend:

- **Model A · Supervised** — ResNet-34 FPN detector (6 NEU-DET defect classes)
  from the sibling `neu_det_yolo` repo. Draws bounding boxes and confidence
  scores.
- **Model B · Anomaly** — convolutional autoencoder from the sibling
  `autoencoder` repo. Renders a 3-panel reconstruction-error figure
  (`input | reconstruction | heatmap`) per image plus numeric error stats.

There is no FastAPI/Flask backend. The HTTP API is Vite middleware in
`frontend/vite/inspectPlugin.js`; it spawns the Python inference CLIs and streams
NDJSON progress/results to the browser. Model B heatmaps are returned inline as
base64 PNG data URLs, so there are no temp-image lifecycle issues.

---

## Project structure

```text
SurfInspect/
├── .venv/                                # Shared Python 3.12 env for Models A + B
├── models/
│   ├── neu_det_detector_best.pt          # Model A checkpoint (tracked)
│   └── autoencoder_best.pt               # Model B checkpoint (gitignored, add locally)
├── inference/
│   ├── cli_utils.py                      # Shared --images/--folder/--manifest/--stdin-json parsing
│   ├── model_loader.py                   # Loads ResNetFPNDetector + anchors from neu_det_yolo
│   ├── preprocessing.py                  # Model A 320x320 RGB + ImageNet normalization
│   ├── model_a_supervised.py             # Model A interface / result schema
│   ├── predict.py                        # Model A batch CLI (NDJSON streaming)
│   ├── model_b_autoencoder.py            # Model B adapter around ../autoencoder
│   └── predict_autoencoder.py            # Model B batch CLI (NDJSON streaming)
├── frontend/
│   ├── vite/inspectPlugin.js             # /api/env, /api/autoencoder/env, /api/inspect/*
│   └── src/
│       ├── services/inspectionBridge.js  # Model A transport + shared upload helpers
│       ├── services/autoencoderBridge.js # Model B transport
│       ├── components/AutoencoderPanel.jsx
│       ├── App.jsx                       # Model A UI + Model A/B tabs
│       └── App.css
└── Start-SurfInspect.bat
```

---

## Prerequisites

1. **Python 3.10+** with the shared environment. `Start-SurfInspect.bat` and the
   Vite middleware look for `<repo>/.venv/Scripts/python.exe` first.
   ```powershell
   uv venv --python 3.12 .venv
   uv pip install --python .venv\Scripts\python.exe -r inference\requirements.txt
   ```
   `inference/requirements.txt` covers both models. Add
   `-r ..\autoencoder\requirements.txt` only if you also want the sibling repo's
   test dependencies.
   Override the interpreter with `SURFINSPECT_PYTHON`.
2. **Node.js LTS** and frontend deps:
   ```powershell
   cd frontend
   npm install
   ```

### External model sources

| Model | Default repo | Override |
| --- | --- | --- |
| A | `<repo-parent>/neu_det_yolo` | `SURFINSPECT_MODEL_REPO` |
| B | `<repo-parent>/autoencoder` | `SURFINSPECT_AUTOENCODER_REPO` |

Model A also needs `models/neu_det_detector_best.pt` (tracked). Model B needs
`models/autoencoder_best.pt`, which is **not** in the repo:

```powershell
# Put the Kaggle best.pt here (not last.pt):
copy <download>\best.pt C:\Workspace\SurfInspect\models\autoencoder_best.pt
# or point at a run directory / file:
$env:SURFINSPECT_AUTOENCODER_CHECKPOINT = 'C:\path\to\run\best.pt'
```

The checkpoint must contain `config` (`config_version == 1`) and `calibration`
(created by `python -m src.calibrate`). Until it exists, the Model B tab shows a
clear "checkpoint missing" state and the run button stays disabled.

If the Kaggle `best.pt` is a raw training checkpoint without calibration, run the
sibling repo's calibration once (the clean validation split is in
`../autoencoder/data`):

```powershell
cd ..\autoencoder
C:\Workspace\SurfInspect\.venv\Scripts\python.exe -m src.calibrate `
  --checkpoint C:\Workspace\SurfInspect\models\autoencoder_best.pt
```

---

## Running

```powershell
cd frontend
npm run dev       # dev server + /api middleware
npm run build     # bundles to frontend/dist
npm run preview   # serves dist + /api middleware
```

Or from the repo root: `Start-SurfInspect.bat` (adds Node to PATH, opens the
browser).

### Standalone CLIs

```powershell
# Model A
.\.venv\Scripts\python.exe inference\predict.py --folder <dir> --stream
.\.venv\Scripts\python.exe inference\predict.py --images a.jpg b.jpg --device cpu

# Model B (checkpoint required)
.\.venv\Scripts\python.exe inference\predict_autoencoder.py `
  --checkpoint models\autoencoder_best.pt --images a.png --stream
```

Both CLIs emit one JSON object per stdout line (`init`, `progress`, `result`,
`done`, or `fatal_error`). Keep stdout pure NDJSON in `--stream` mode; the
middleware silently drops non-JSON lines.

---

## Model B notes

- **Trained on Fraunhofer steel plates** (grayscale, roughly 2448×2050), not
  NEU-DET. Heatmaps on NEU-DET crops are not meaningful; the UI states this.
- Output is a **visualization only** — there is no image-level anomaly score or
  threshold. Higher reconstruction error means the image differs more from the
  defect-free plates the autoencoder learned.
- The checkpoint's tile size/stride and calibrated `vmax` are reused as-is. The
  UI does not expose stride or per-image scaling.
- `src.infer.prepare_image()` prints to stdout; the adapter redirects that to
  stderr so NDJSON stays clean.

---

## Contracts and gotchas

- `/api/*` exists only while `vite` (dev or preview) runs. Serving
  `frontend/dist` with a plain static server gives 404s for inspection
  endpoints.
- Only one inspection run (Model A or Model B) is allowed at a time; concurrent
  requests get `409`.
- `inference/` uses flat imports; `predict.py` and `predict_autoencoder.py` add
  their own directory to `sys.path`.
- Model A results use `ModelInferenceResult` / `DetectionItem`
  (`source_model: "model_a"`). Model B emits `AutoencoderInferenceResult`
  (`model_id: "model_b"`) with `heatmap_png` as a data URL.
- Bounding boxes in Model A `bbox` are clamped to original image pixels;
  `bbox_model_space` keeps the 320×320 detector coordinates.
- There are no test/lint/typecheck scripts. Verify with `npm run build` and a
  real inference run.
