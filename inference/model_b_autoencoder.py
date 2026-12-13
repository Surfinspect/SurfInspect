"""Model B adapter around the sibling ``autoencoder`` repository.

The Component B repo (``../autoencoder``) exposes its inference path as plain
functions in ``src.infer`` rather than a server. This module imports those
functions, loads a checkpoint once, and returns a JSON-friendly per-image result
with a 3-panel PNG (input | reconstruction | error heatmap).

Nothing in the autoencoder repo is modified. Override the repository location
with ``SURFINSPECT_AUTOENCODER_REPO`` and the checkpoint with
``SURFINSPECT_AUTOENCODER_CHECKPOINT``.
"""

from __future__ import annotations

import base64
import contextlib
import io
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SURFINSPECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUTOENCODER_ROOT = SURFINSPECT_ROOT / "vendor" / "autoencoder"
DEFAULT_AUTOENCODER_CANDIDATES = (
    DEFAULT_AUTOENCODER_ROOT,
    SURFINSPECT_ROOT.parent / "autoencoder",
    SURFINSPECT_ROOT.parent / "unsupervised" / "autoencoder",
)
DEFAULT_CHECKPOINT_PATH = SURFINSPECT_ROOT / "models" / "autoencoder_best.pt"


class ModelBError(RuntimeError):
    """The autoencoder repo, checkpoint, or inference request cannot be used."""


def _missing_autoencoder_files(root: Path) -> list[str]:
    required = [
        root / "src" / "infer.py",
        root / "src" / "models" / "autoencoder.py",
        root / "src" / "utils" / "checkpoint.py",
    ]
    return [str(path) for path in required if not path.is_file()]


def resolve_autoencoder_root() -> Path:
    """Resolve and validate the Component B checkout, adding it to sys.path."""
    explicit = os.environ.get("SURFINSPECT_AUTOENCODER_REPO")
    if explicit:
        root = Path(explicit).expanduser().resolve()
        missing = _missing_autoencoder_files(root)
        if missing:
            raise ModelBError(
                f"Autoencoder repo at '{root}' is missing required files: {missing}. "
                "Set SURFINSPECT_AUTOENCODER_REPO to the Component B checkout."
            )
    else:
        candidates = [path.resolve() for path in DEFAULT_AUTOENCODER_CANDIDATES]
        root = next(
            (candidate for candidate in candidates if not _missing_autoencoder_files(candidate)),
            None,
        )
        if root is None:
            checked = ", ".join(str(candidate) for candidate in candidates)
            raise ModelBError(
                f"Autoencoder repo not found (checked: {checked}). "
                "Set SURFINSPECT_AUTOENCODER_REPO to the Component B checkout."
            )

    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def resolve_checkpoint_path(explicit: str | Path | None = None) -> Path:
    """Resolve a checkpoint file or a run directory (``<run>/best.pt``)."""
    value = (
        explicit
        or os.environ.get("SURFINSPECT_AUTOENCODER_CHECKPOINT")
        or DEFAULT_CHECKPOINT_PATH
    )
    path = Path(value).expanduser()
    if path.is_dir():
        path = path / "best.pt"
    if not path.is_file():
        raise ModelBError(
            f"Model B checkpoint not found: {path}. Download the Kaggle best.pt "
            f"to '{DEFAULT_CHECKPOINT_PATH}' or set "
            "SURFINSPECT_AUTOENCODER_CHECKPOINT."
        )
    return path.resolve()


def _load_infer_module():
    """Import ``src.infer`` after the autoencoder root is on sys.path."""
    resolve_autoencoder_root()
    from src import infer  # noqa: PLC0415

    return infer


@dataclass
class AutoencoderInferenceResult:
    """Standardized per-image output for Model B."""

    model_id: str
    filename: str
    path: str
    status: str
    error: str | None
    image_size: dict[str, int] | None
    tile_size: int
    tile_stride: int
    tiles_scored: int
    tiles_dropped: int
    scored_pixels: int
    error_mean: float | None
    error_p99: float | None
    error_max: float | None
    vmax: float
    heatmap_png: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AutoencoderAnomalyModel:
    """Model B: reconstruction-error anomaly detector."""

    model_id = "model_b"

    def __init__(
        self,
        checkpoint_path: str | None = None,
        device: str | None = None,
        max_size: int | None = None,
        stride: int | None = None,
    ):
        self._infer = _load_infer_module()
        self.checkpoint_path = resolve_checkpoint_path(checkpoint_path)

        if max_size is not None and int(max_size) <= 0:
            raise ModelBError("max_size must be a positive integer")
        if stride is not None and int(stride) <= 0:
            raise ModelBError("stride must be a positive integer")

        try:
            (
                self.model,
                self.config,
                self.calibration,
                self.device,
            ) = self._infer.load_for_inference(self.checkpoint_path, device)
            self.vmax = float(self._infer.resolve_vmax(self.calibration))
        except Exception as exc:
            raise ModelBError(
                f"Could not load Model B checkpoint '{self.checkpoint_path}': {exc}"
            ) from exc

        self.tile_size = int(self.config["data"]["image_size"])
        self.tile_stride = int(self.config["data"]["tile_stride"])
        self.stride = int(stride) if stride is not None else None
        self.max_size = int(max_size) if max_size is not None else None

    def _stats(self, result) -> tuple[int, float | None, float | None, float | None]:
        import numpy as np

        covered = np.isfinite(result.error_map)
        if not covered.any():
            return 0, None, None, None
        values = result.error_map[covered]
        return (
            int(result.scored_pixels),
            float(values.mean()),
            float(np.percentile(values, 99)),
            float(values.max()),
        )

    def _render_png(self, gray, result, filename: str) -> str:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure = self._infer.render_figure(
            gray, result, vmax=self.vmax, title=filename
        )
        buffer = io.BytesIO()
        try:
            # 80 dpi keeps the base64 payload manageable in the browser while
            # remaining legible in the result cards (the CLI's 130 dpi is for
            # saved figures, not NDJSON streaming).
            figure.savefig(buffer, format="png", dpi=80, bbox_inches="tight")
        finally:
            plt.close(figure)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    def _error_result(self, abs_path: str, exc: Exception) -> AutoencoderInferenceResult:
        return AutoencoderInferenceResult(
            model_id=self.model_id,
            filename=os.path.basename(abs_path),
            path=abs_path,
            status="error",
            error=str(exc),
            image_size=None,
            tile_size=self.tile_size,
            tile_stride=int(self.stride or self.tile_stride),
            tiles_scored=0,
            tiles_dropped=0,
            scored_pixels=0,
            error_mean=None,
            error_p99=None,
            error_max=None,
            vmax=self.vmax,
            heatmap_png=None,
        )

    def predict_image_with_map(
        self, image_path: str, *, render_heatmap: bool = True
    ) -> tuple[AutoencoderInferenceResult, Any, tuple[int, int] | None]:
        """Score one image and return (result, raw_error_map, (orig_height, orig_width))."""
        from PIL import Image

        abs_path = os.path.abspath(image_path)
        filename = os.path.basename(abs_path)
        try:
            with Image.open(abs_path) as raw_img:
                orig_width, orig_height = raw_img.size

            # src.infer.prepare_image() prints notes to stdout; keep NDJSON clean.
            with contextlib.redirect_stdout(sys.stderr):
                gray = self._infer.prepare_image(
                    abs_path, tile_size=self.tile_size, max_size=self.max_size
                )
            score_result = self._infer.score_image(
                self.model,
                gray,
                self.config,
                self.device,
                tile_stride=self.stride,
            )
            scored_pixels, error_mean, error_p99, error_max = self._stats(score_result)
            heatmap_png = (
                self._render_png(gray, score_result, filename) if render_heatmap else None
            )
            result = AutoencoderInferenceResult(
                model_id=self.model_id,
                filename=filename,
                path=abs_path,
                status="success",
                error=None,
                image_size={
                    "width": int(gray.shape[1]),
                    "height": int(gray.shape[0]),
                },
                tile_size=self.tile_size,
                tile_stride=int(self.stride or self.tile_stride),
                tiles_scored=int(score_result.tiles_scored),
                tiles_dropped=int(score_result.tiles_dropped),
                scored_pixels=scored_pixels,
                error_mean=error_mean,
                error_p99=error_p99,
                error_max=error_max,
                vmax=self.vmax,
                heatmap_png=heatmap_png,
            )
            return result, score_result.error_map, (int(orig_height), int(orig_width))
        except Exception as exc:
            return self._error_result(abs_path, exc), None, None

    def predict_image(self, image_path: str) -> AutoencoderInferenceResult:
        """Score one image and render its heatmap, capturing per-image errors."""
        result, _, _ = self.predict_image_with_map(image_path, render_heatmap=True)
        return result
