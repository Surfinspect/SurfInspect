"""OpenCV preprocessing for the Steel Plates pipeline (PLAN.md Phase 1.4).

Provisional baseline while the Phase 1.2 exploration is deferred:

* tile ``image_size`` x ``image_size`` with ``tile_stride`` (default: equal, no overlap);
* ``valid_mask`` marks usable pixels (not saturated 255, not black 0);
* drop patches with more than ``max_invalid_fraction`` (default 5%) invalid pixels;
* local normalization off by default (``gaussian`` subtracts a large Gaussian
  blur and maps back to the documented ``[0, 1]`` range via ``0.5 + diff/255``);
* optional light median denoising.

All functions are pure and work on ``uint8`` grayscale arrays. The output of the
pipeline is always ``float32`` in ``[0, 1]`` so the decoder's Sigmoid matches.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

SATURATED_VALUE = 255
BLACK_VALUE = 0
LOCAL_NORMALIZATION_MODES = ("none", "gaussian")


class TransformError(ValueError):
    """Invalid input image or preprocessing option."""


def read_grayscale(path: str | Path) -> np.ndarray:
    """Read an image with OpenCV and return a single-channel ``uint8`` array."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise TransformError(f"could not read image: {path}")
    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            raise TransformError(f"unsupported channel count {image.shape[2]} in {path}")
    if image.ndim != 2:
        raise TransformError(f"unsupported image shape {image.shape} in {path}")
    if image.dtype != np.uint8:
        raise TransformError(
            f"expected 8-bit grayscale, got {image.dtype} in {path}; "
            "convert the source data before training"
        )
    return image


def valid_mask(gray: np.ndarray) -> np.ndarray:
    """1 where a pixel is usable (not saturated 255, not black 0)."""
    return ((gray != SATURATED_VALUE) & (gray != BLACK_VALUE)).astype(np.uint8)


def to_float01(gray: np.ndarray) -> np.ndarray:
    """Scale ``uint8`` to ``float32`` in ``[0, 1]``."""
    return gray.astype(np.float32) / 255.0


def tile_coords(
    height: int, width: int, tile_size: int, stride: int | None = None
) -> list[tuple[int, int]]:
    """Return ``(y, x)`` top-left corners covering the image.

    Regular stride steps plus a final flush tile on each axis so the right and
    bottom edges are always covered. Returns ``[]`` when the image is smaller
    than the tile.
    """
    if tile_size <= 0:
        raise TransformError("tile_size must be positive")
    stride = tile_size if stride is None else int(stride)
    if stride <= 0:
        raise TransformError("tile_stride must be positive")
    if height < tile_size or width < tile_size:
        return []

    ys = list(range(0, height - tile_size + 1, stride))
    xs = list(range(0, width - tile_size + 1, stride))
    if ys[-1] != height - tile_size:
        ys.append(height - tile_size)
    if xs[-1] != width - tile_size:
        xs.append(width - tile_size)
    return [(y, x) for y in ys for x in xs]


def crop_tile(gray: np.ndarray, y: int, x: int, tile_size: int) -> np.ndarray:
    """Return the ``tile_size`` square at ``(y, x)`` (view, not a copy)."""
    return gray[y : y + tile_size, x : x + tile_size]


def invalid_fraction(mask_patch: np.ndarray) -> float:
    """Fraction of masked-out pixels in a patch."""
    return 1.0 - float(np.asarray(mask_patch).mean())


def patch_is_usable(mask_patch: np.ndarray, max_invalid_fraction: float) -> bool:
    """True when the patch has at most ``max_invalid_fraction`` invalid pixels."""
    return invalid_fraction(mask_patch) <= float(max_invalid_fraction)


def denoise(gray: np.ndarray) -> np.ndarray:
    """Light median denoising (3x3), preserving the source dtype."""
    return cv2.medianBlur(gray, 3)


def local_normalize(gray: np.ndarray, mode: str = "none", sigma: float = 32.0) -> np.ndarray:
    """Return ``float32`` in ``[0, 1]`` after optional local normalization.

    ``gaussian`` subtracts a large Gaussian blur (removing the slowly varying
    ring-light intensity) and maps the residual back to ``[0, 1]`` as
    ``clip(0.5 + (gray - blur) / 255, 0, 1)`` so the documented range holds.
    """
    if mode in (None, "", "none"):
        return to_float01(gray)
    if mode == "gaussian":
        blurred = cv2.GaussianBlur(
            gray, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma),
            borderType=cv2.BORDER_REPLICATE,
        )
        residual = 0.5 + (gray.astype(np.float32) - blurred.astype(np.float32)) / 255.0
        return np.clip(residual, 0.0, 1.0).astype(np.float32)
    raise TransformError(
        f"unknown local_normalization {mode!r}; expected one of {LOCAL_NORMALIZATION_MODES}"
    )


def augment_patch(
    patch: np.ndarray,
    mask: np.ndarray | None,
    rng: np.random.Generator,
    *,
    flips: bool = True,
    brightness: float = 0.1,
    contrast: float = 0.1,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Good-image-safe augmentation on a ``[0, 1]`` float patch.

    Horizontal/vertical flips (applied identically to ``mask``) plus a small
    brightness/contrast jitter. Heavy blur, cutouts and noise are deliberately
    excluded: they can look like defects and would corrupt the "good" target.
    """
    if flips:
        if rng.random() < 0.5:
            patch = patch[:, ::-1]
            if mask is not None:
                mask = mask[:, ::-1]
        if rng.random() < 0.5:
            patch = patch[::-1]
            if mask is not None:
                mask = mask[::-1]

    if contrast:
        factor = 1.0 + rng.uniform(-contrast, contrast)
        patch = (patch - patch.mean()) * factor + patch.mean()
    if brightness:
        patch = patch + rng.uniform(-brightness, brightness)

    patch = np.clip(patch, 0.0, 1.0).astype(np.float32)
    return np.ascontiguousarray(patch), (
        None if mask is None else np.ascontiguousarray(mask)
    )
