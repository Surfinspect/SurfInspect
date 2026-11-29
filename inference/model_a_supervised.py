"""Modular Model A wrapper around the existing supervised PyTorch defect detector.

Structured with a uniform model-output schema so future modules (Model B
unsupervised autoencoder and the Decision Fusion Module) can consume results
from multiple models without modifying Model A.
"""

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any

from model_loader import LoadedDetector, load_supervised_model
from preprocessing import PreprocessedImage, preprocess_image


@dataclass
class DetectionItem:
    """Single predicted defect bounding box in standardized format."""

    id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: list[float]
    bbox_model_space: list[float]
    source_model: str


@dataclass
class ModelInferenceResult:
    """Standardized per-image output returned by any SurfInspect model."""

    model_id: str
    filename: str
    path: str
    status: str
    error: str | None
    image_size: dict[str, int] | None
    model_input_size: int
    num_detections: int
    detected_classes: list[str]
    confidences: list[float]
    bounding_boxes: list[list[float]]
    detections: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BaseDefectModel(ABC):
    """Common interface for SurfInspect defect/anomaly models (Model A, future Model B)."""

    model_id: str

    @abstractmethod
    def predict_image(self, image_path: str) -> ModelInferenceResult:
        """Run inference on a single image path and return a structured result."""


class SupervisedDefectModel(BaseDefectModel):
    """Model A: Existing ResNet-34 FPN supervised NEU-DET defect detector."""

    model_id = "model_a"

    def __init__(
        self,
        detector: LoadedDetector | None = None,
        checkpoint_path: str | None = None,
        device: str | None = None,
        obj_thresh: float = 0.35,
        nms_thresh: float = 0.4,
        max_dets: int = 100,
    ):
        self.detector = detector or load_supervised_model(
            checkpoint_path=checkpoint_path, device=device
        )
        self.obj_thresh = float(obj_thresh)
        self.nms_thresh = float(nms_thresh)
        self.max_dets = int(max_dets)

    def _run_preprocessed(self, sample: PreprocessedImage) -> ModelInferenceResult:
        boxes_np, scores_np, classes_np = self.detector.detect_fn(
            self.detector.model,
            self.detector.anchors_t,
            sample.tensor,
            img_size=self.detector.img_size,
            obj_thresh=self.obj_thresh,
            nms_thresh=self.nms_thresh,
            max_dets=self.max_dets,
        )

        scale_x = sample.orig_width / float(sample.model_input_size)
        scale_y = sample.orig_height / float(sample.model_input_size)

        detections: list[dict[str, Any]] = []
        detected_classes: list[str] = []
        confidences: list[float] = []
        bounding_boxes: list[list[float]] = []

        for idx, (box, score, cls_idx) in enumerate(
            zip(boxes_np, scores_np, classes_np)
        ):
            cls_int = int(cls_idx)
            cls_name = (
                self.detector.class_names[cls_int]
                if 0 <= cls_int < len(self.detector.class_names)
                else f"class_{cls_int}"
            )
            conf = round(float(score), 4)
            model_box = [round(float(v), 2) for v in box.tolist()]
            orig_box = [
                round(max(0.0, min(float(sample.orig_width), float(box[0]) * scale_x)), 2),
                round(max(0.0, min(float(sample.orig_height), float(box[1]) * scale_y)), 2),
                round(max(0.0, min(float(sample.orig_width), float(box[2]) * scale_x)), 2),
                round(max(0.0, min(float(sample.orig_height), float(box[3]) * scale_y)), 2),
            ]

            item = DetectionItem(
                id=idx,
                class_id=cls_int,
                class_name=cls_name,
                confidence=conf,
                bbox=orig_box,
                bbox_model_space=model_box,
                source_model=self.model_id,
            )
            detections.append(asdict(item))
            detected_classes.append(cls_name)
            confidences.append(conf)
            bounding_boxes.append(orig_box)

        return ModelInferenceResult(
            model_id=self.model_id,
            filename=sample.filename,
            path=sample.path,
            status="success",
            error=None,
            image_size={"width": sample.orig_width, "height": sample.orig_height},
            model_input_size=sample.model_input_size,
            num_detections=len(detections),
            detected_classes=detected_classes,
            confidences=confidences,
            bounding_boxes=bounding_boxes,
            detections=detections,
        )

    def predict_image(self, image_path: str) -> ModelInferenceResult:
        """Preprocess and run Model A inference on one image, capturing errors cleanly."""
        import os

        abs_path = os.path.abspath(image_path)
        filename = os.path.basename(abs_path)
        try:
            sample = preprocess_image(abs_path, self.detector)
            return self._run_preprocessed(sample)
        except Exception as exc:
            return ModelInferenceResult(
                model_id=self.model_id,
                filename=filename,
                path=abs_path,
                status="error",
                error=str(exc),
                image_size=None,
                model_input_size=self.detector.img_size,
                num_detections=0,
                detected_classes=[],
                confidences=[],
                bounding_boxes=[],
                detections=[],
            )
