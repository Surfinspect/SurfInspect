"""Image validation and preprocessing using the existing NEU-DET pipeline."""

from dataclasses import dataclass
import os

import numpy as np
from PIL import Image, UnidentifiedImageError
import torch

from model_loader import LoadedDetector


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class ImagePreprocessingError(ValueError):
    """Raised when an input image is missing, unreadable, or corrupt."""


@dataclass
class PreprocessedImage:
    """Validated and tensorized image ready for Model A inference."""

    path: str
    filename: str
    tensor: torch.Tensor
    orig_width: int
    orig_height: int
    model_input_size: int


def preprocess_image(image_path: str, detector: LoadedDetector) -> PreprocessedImage:
    """Validate an image on disk and apply the exact training/eval preprocessing."""
    abs_path = os.path.abspath(image_path)
    filename = os.path.basename(abs_path)

    if not os.path.exists(abs_path):
        raise ImagePreprocessingError(f"File does not exist: '{abs_path}'")
    if not os.path.isfile(abs_path):
        raise ImagePreprocessingError(f"Path is not a file: '{abs_path}'")
    if os.path.getsize(abs_path) == 0:
        raise ImagePreprocessingError(f"Image file is empty (0 bytes): '{filename}'")

    try:
        with Image.open(abs_path) as raw_img:
            raw_img.load()
            orig_width, orig_height = raw_img.size
            if orig_width <= 0 or orig_height <= 0:
                raise ImagePreprocessingError(
                    f"Invalid image dimensions ({orig_width}x{orig_height}) for '{filename}'"
                )
            empty_boxes = np.zeros((0, 4), dtype=np.float32)
            resized_img, _ = detector.resize_sample_fn(
                raw_img, empty_boxes, img_size=detector.img_size
            )
    except ImagePreprocessingError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImagePreprocessingError(
            f"Unable to decode image '{filename}': {exc}"
        ) from exc

    arr = detector.image_to_tensor_fn(
        resized_img, normalize=bool(detector.cfg.get("imagenet_norm", True))
    )
    tensor = torch.from_numpy(arr).unsqueeze(0).to(detector.device)

    return PreprocessedImage(
        path=abs_path,
        filename=filename,
        tensor=tensor,
        orig_width=int(orig_width),
        orig_height=int(orig_height),
        model_input_size=detector.img_size,
    )
