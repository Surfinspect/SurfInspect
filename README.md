# SurfInspect — Stage 1

Local steel surface defect inspection application built with **React + Vite** and an integrated **PyTorch ResNet-34 FPN** supervised defect detector (**Model A**).

No FastAPI or Flask backend is required. Vite's local server middleware (`frontend/vite/inspectPlugin.js`) spawns the local Python inference script directly and streams JSON-lines progress and results to the React UI.

---

## Project Structure

```text
SurfInspect/
├── models/
│   └── neu_det_detector_best.pt          # Trained Model A checkpoint (NEU-DET, 6 classes)
├── inference/
│   ├── __init__.py
│   ├── model_loader.py                   # Loads existing ResNetFPNDetector & anchor grid from neu_det_yolo
│   ├── preprocessing.py                  # Validates images and applies 320x320 RGB + ImageNet normalization
│   ├── model_a_supervised.py             # Modular Model A interface (future-ready for Model B + Fusion)
│   └── predict.py                        # Batch CLI with JSON-lines streaming & per-image error handling
├── frontend/
│   ├── vite/
│   │   └── inspectPlugin.js              # Vite dev/preview middleware for /api/env & /api/inspect/*
│   ├── src/
│   │   ├── services/
│   │   │   └── inspectionBridge.js       # Modular transport wrapper around Vite server endpoints
│   │   ├── App.jsx
│   │   ├── App.css
│   │   └── main.jsx
│   ├── index.html
│   ├── vite.config.js
│   └── package.json
└── README.md
```

---

## Model Integration Summary

- **Existing Model Source**: `C:\Users\ASUS\Desktop\neu_det_yolo` (left unmodified).
  - Override path via `SURFINSPECT_MODEL_REPO` if moved.
- **Model Architecture**: `ResNetFPNDetector` (ResNet-34 backbone `C3/C4/C5` + 3-level FPN `P3/P4/P5` + decoupled objectness/class/box heads, 21,000 anchors at `320×320`).
- **Defect Classes**: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`.
- **Modularity for Future Stages**:
  - `model_a_supervised.py` implements `BaseDefectModel` and emits standardized `ModelInferenceResult` objects (`source_model: "model_a"`).
  - Future Stage 2 modules (**Model B** autoencoder and **Decision Fusion Module**) can implement the same interface without modifying Model A.

---

## Prerequisites & Installation

1. **Python environment** (already present in `C:\Users\ASUS\Desktop\neu_det_yolo\.venv`):
   - Contains PyTorch (`torch`), `torchvision`, `Pillow`, and `numpy`.
   - Optionally override Python path with `SURFINSPECT_PYTHON`.
2. **Node.js (LTS)** & frontend dependencies:
   ```powershell
   cd C:\Users\ASUS\Desktop\SurfInspect\frontend
   npm install
   ```

---

## Startup Commands

### Start SurfInspect (Vite + React Dev Server)
```powershell
cd C:\Users\ASUS\Desktop\SurfInspect\frontend
npm run dev
```
Or build and serve with Vite preview:
```powershell
cd C:\Users\ASUS\Desktop\SurfInspect\frontend
npm run build
npm run preview
```

### Test Python Inference CLI Standalone
```powershell
C:\Users\ASUS\Desktop\neu_det_yolo\.venv\Scripts\python.exe `
  C:\Users\ASUS\Desktop\SurfInspect\inference\predict.py `
  --folder C:\Users\ASUS\Desktop\neu_det_yolo\dataset\NEU-DET\validation\images\scratches `
  --stream
```
