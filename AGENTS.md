# AGENTS.md

## What this repo is

Local steel-surface defect inspection UI: React 19 + Vite frontend with two
independent Python/PyTorch models:

- **Model A** (`inference/predict.py`, supervised ResNet-34 FPN detector).
- **Model B** (`inference/predict_autoencoder.py`, unsupervised reconstruction
  error from the sibling `autoencoder` repo).

There is **no FastAPI/Flask server**. The HTTP API is implemented as Vite
middleware in `frontend/vite/inspectPlugin.js`; it spawns either CLI as a child
process and streams NDJSON back to the browser. The UI switches models with tabs
(`Model A · Supervised` / `Model B · Anomaly`).

## Commands

Run from `frontend/`:

```powershell
npm install
npm run dev       # dev server + /api/* middleware
npm run build     # bundles to frontend/dist
npm run preview   # serves dist + /api/* middleware
```

Or launch from the repo root with `Start-SurfInspect.bat` (adds Node to PATH, opens browser).

Standalone inference (works from any cwd; the CLIs add their own dir to `sys.path`):

```powershell
python inference/predict.py --folder <dir> --stream
python inference/predict.py --images a.jpg b.jpg --device cpu

# Model B requires a calibrated best.pt
python inference/predict_autoencoder.py --checkpoint models/autoencoder_best.pt --images a.png --stream
```

There are **no tests, lint, typecheck, or formatter scripts** configured. Do not
invent commands like `npm test`; verify with `npm run build` and a real inference run.

## Critical: external model sources are required

Inference does not work from this checkout alone.

**Model A** — `inference/model_loader.py` requires a sibling `neu_det_yolo` repo
containing `detector_model.py`, `inference.py`, `anchor.py`, `box_utils.py`,
`neu_det_dataset.py`, and `nms.py`. Default location is
`<repo-parent>/neu_det_yolo`; override with `SURFINSPECT_MODEL_REPO`. The bundled
`models/neu_det_detector_best.pt` is only the checkpoint, not the code.

**Model B** — `inference/model_b_autoencoder.py` imports `src.infer` from the
sibling `autoencoder` repo. Default location is `<repo-parent>/autoencoder`;
override with `SURFINSPECT_AUTOENCODER_REPO`. The checkpoint must be a calibrated
`best.pt` (contains `config` with `config_version == 1` and `calibration`).
Default path is `models/autoencoder_best.pt` (gitignored); override with
`SURFINSPECT_AUTOENCODER_CHECKPOINT`. Missing checkpoints produce a clear
`/api/autoencoder/env` state and a disabled run button, not a crash. A raw
Kaggle training checkpoint may lack `calibration`; fix it once with
`python -m src.calibrate --checkpoint <best.pt>` from the autoencoder repo (the
clean validation split lives in `../autoencoder/data`).

Python interpreter resolution order (first existing path wins, else `python`):
`SURFINSPECT_PYTHON` → `<repo>/.venv/Scripts/python.exe` →
`<repo-parent>/neu_det_yolo/.venv/Scripts/python.exe` →
`<repo-parent>/autoencoder/.venv/Scripts/python.exe` →
`<repo-parent>/neu_det_yolo/.venv/bin/python`.
The shared `<repo>/.venv` is the intended environment for both models. It needs
`torch`, `torchvision`, `Pillow`, `numpy`, `opencv-python`, `matplotlib`; code
uses `str | None` / `list[str]`, so Python 3.10+.

## Architecture / data flow

1. `App.jsx` selects files → `src/services/inspectionBridge.js` (Model A) or
   `src/services/autoencoderBridge.js` (Model B).
2. Both bridges create a session (`POST /api/inspect/session`) and upload each
   file (`POST /api/inspect/upload`) via the shared `uploadFilesInBatches` helper.
3. Model A calls `POST /api/inspect/run`; Model B calls `POST /api/autoencoder/run`.
4. Middleware writes uploads to a per-session temp dir, spawns the matching CLI
   with `--stdin-json --stream --checkpoint ...` (Model A also passes
   `--obj-thresh` / `--nms-thresh`), and streams NDJSON back.
5. Python emits one JSON object per stdout line (`init`, `progress`, `result`,
   `done`, or `fatal_error`); middleware enriches results with `fileId`/`filename`
   and streams them to the browser. Temp dirs are deleted on completion/cancel.
6. Only one inspection run (either model) is allowed at a time (409 otherwise);
   `activeRun` is shared.

## Contracts and gotchas

- **Keep stdout pure NDJSON in `--stream` mode.** The middleware silently drops
  non-JSON lines, so stray `print()` output disappears rather than erroring.
- `inference/` uses flat imports (`from model_loader import ...`), not package
  relative imports. If you restructure, update both `predict.py` and
  `predict_autoencoder.py` `sys.path` inserts and all module imports together.
- Per-image Model A results use the `ModelInferenceResult` / `DetectionItem`
  dataclasses in `model_a_supervised.py` (`source_model: "model_a"`).
  Model B emits `AutoencoderInferenceResult` (`model_id: "model_b"`) with
  `heatmap_png` as a `data:image/png;base64,...` URL and `status: "success" |
  "error"` per image.
- Model B must keep using `src.infer` (`load_for_inference`, `prepare_image`,
  `score_image`, `resolve_vmax`, `render_figure`) rather than reimplementing
  tiling/preprocessing. `prepare_image` prints to stdout, so the adapter wraps it
  in `contextlib.redirect_stdout(sys.stderr)`; matplotlib must use the `Agg`
  backend. Do not add per-image normalization or expose stride/vmax overrides in
  the UI.
- Model B was trained on Fraunhofer steel plates (~2448×2050 grayscale), not
  NEU-DET. The UI must keep that caveat, and heatmaps are visualization only (no
  image-level anomaly score/threshold).
- Bounding boxes in `bbox` are rescaled and clamped to original image pixels;
  `bbox_model_space` retains the 320×320 detector coordinates.
- Preprocessing must stay delegated to the external repo's `resize_sample` /
  `image_to_tensor` functions (320×320, ImageNet normalization); do not reimplement.
- `/api/*` exists only while `vite` (dev or preview) runs. Serving `frontend/dist`
  with a plain static server gives 404s for inspection endpoints.
- `models/neu_det_detector_best.pt` (~98 MB) is tracked in git despite the
  commented-out ignore rule. Avoid modifying or re-committing it unnecessarily.
- `models/autoencoder_best.pt` is gitignored; it is supplied locally from Kaggle.
- Trust the code's relative-path resolution and env vars rather than hard-coded
  machine paths in older docs.
