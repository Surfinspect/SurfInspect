"""Model loading utilities integrating the existing neu_det_yolo PyTorch detector."""

from dataclasses import dataclass
import importlib.util
import os
import sys
from typing import Any

import torch


SURFINSPECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_CHECKPOINT_PATH = os.path.join(
    SURFINSPECT_ROOT, "models", "neu_det_detector_best.pt"
)
BUNDLED_MODEL_REPO_DIR = os.path.join(SURFINSPECT_ROOT, "vendor", "neu_det_yolo")
DEFAULT_MODEL_REPO_DIR = os.path.abspath(
    os.path.join(SURFINSPECT_ROOT, "..", "neu_det_yolo")
)


class ModelLoadError(RuntimeError):
    """Raised when the existing model codebase or checkpoint cannot be loaded."""


def resolve_model_repo_dir(model_repo_dir: str | None = None) -> str:
    """Resolve and validate the existing neu_det_yolo implementation directory."""
    default_repo_dir = (
        BUNDLED_MODEL_REPO_DIR
        if os.path.isdir(BUNDLED_MODEL_REPO_DIR)
        else DEFAULT_MODEL_REPO_DIR
    )
    repo_dir = os.path.abspath(
        model_repo_dir
        or os.environ.get("SURFINSPECT_MODEL_REPO")
        or default_repo_dir
    )
    required_files = [
        "detector_model.py",
        "inference.py",
        "anchor.py",
        "box_utils.py",
        "neu_det_dataset.py",
        "nms.py",
    ]
    missing = [
        fname for fname in required_files if not os.path.isfile(os.path.join(repo_dir, fname))
    ]
    if missing:
        raise ModelLoadError(
            f"Existing model repository at '{repo_dir}' is missing required files: {missing}"
        )
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    return repo_dir


def _load_existing_inference_module(repo_dir: str):
    """Load neu_det_yolo/inference.py under a unique name to avoid package shadowing."""
    module_name = "_neu_det_yolo_inference"
    if module_name in sys.modules:
        return sys.modules[module_name]

    inference_py = os.path.join(repo_dir, "inference.py")
    spec = importlib.util.spec_from_file_location(module_name, inference_py)
    if spec is None or spec.loader is None:
        raise ModelLoadError(f"Unable to load module spec from '{inference_py}'")

    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclass
class LoadedDetector:
    """Container holding the loaded PyTorch detector, anchors, and metadata."""

    model: torch.nn.Module
    anchors_t: torch.Tensor
    img_size: int
    cfg: dict[str, Any]
    class_names: list[str]
    device: torch.device
    checkpoint_path: str
    detect_fn: Any
    resize_sample_fn: Any
    image_to_tensor_fn: Any


def load_supervised_model(
    checkpoint_path: str | None = None,
    device: str | torch.device | None = None,
    model_repo_dir: str | None = None,
) -> LoadedDetector:
    """Load the existing ResNetFPNDetector checkpoint and anchor grid."""
    ckpt_path = os.path.abspath(checkpoint_path or DEFAULT_CHECKPOINT_PATH)
    if not os.path.isfile(ckpt_path):
        raise ModelLoadError(f"Trained checkpoint not found at '{ckpt_path}'")

    repo_dir = resolve_model_repo_dir(model_repo_dir)
    neu_inference = _load_existing_inference_module(repo_dir)

    from anchor import generate_anchors
    from neu_det_dataset import NEU_CLASSES

    if device is None:
        resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        resolved_device = torch.device(device)
    else:
        resolved_device = device

    model, img_size, cfg = neu_inference.load_model(ckpt_path, device=resolved_device)
    anchors_np = generate_anchors(
        img_size=img_size,
        fpn_strides=cfg["fpn_strides"],
        fpn_scales=cfg["fpn_scales"],
        aspect_ratios=cfg["aspect_ratios"],
    )
    anchors_t = torch.from_numpy(anchors_np).to(resolved_device)

    return LoadedDetector(
        model=model,
        anchors_t=anchors_t,
        img_size=int(img_size),
        cfg=cfg,
        class_names=list(NEU_CLASSES),
        device=resolved_device,
        checkpoint_path=ckpt_path,
        detect_fn=neu_inference.detect,
        resize_sample_fn=neu_inference.resize_sample,
        image_to_tensor_fn=neu_inference.image_to_tensor,
    )
