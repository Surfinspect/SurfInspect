"""Batch inference CLI for SurfInspect Stage 1 (Model A).

Supports:
  - Explicit image paths (--images ...)
  - Folder scanning (--folder <dir>)
  - JSON manifest file (--manifest <path>) or JSON stdin (--stdin-json)
  - Streaming JSON-lines output (--stream) for local progress updates
"""

import argparse
import json
import os
import sys
from typing import Iterable

# Ensure sibling imports work regardless of current working directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cli_utils import resolve_input_paths  # noqa: E402
from model_a_supervised import SupervisedDefectModel  # noqa: E402
from model_loader import DEFAULT_CHECKPOINT_PATH, load_supervised_model  # noqa: E402


def _emit(payload: dict, stream: bool) -> None:
    if stream:
        sys.stdout.write(json.dumps(payload) + "\n")
        sys.stdout.flush()


def run_batch(
    image_paths: Iterable[str],
    checkpoint_path: str,
    device: str | None = None,
    obj_thresh: float = 0.35,
    nms_thresh: float = 0.4,
    max_dets: int = 100,
    stream: bool = False,
) -> dict:
    image_list = list(image_paths)
    total = len(image_list)

    loaded = load_supervised_model(checkpoint_path=checkpoint_path, device=device)
    model_a = SupervisedDefectModel(
        detector=loaded,
        obj_thresh=obj_thresh,
        nms_thresh=nms_thresh,
        max_dets=max_dets,
    )

    _emit(
        {
            "event": "init",
            "total": total,
            "model_id": model_a.model_id,
            "device": str(loaded.device),
            "classes": loaded.class_names,
            "checkpoint": loaded.checkpoint_path,
        },
        stream=stream,
    )

    results = []
    succeeded = 0
    failed = 0
    total_detections = 0

    for idx, img_path in enumerate(image_list, start=1):
        _emit(
            {
                "event": "progress",
                "current": idx,
                "total": total,
                "filename": os.path.basename(img_path),
                "path": img_path,
                "percent": round((idx - 1) * 100.0 / max(1, total), 1),
            },
            stream=stream,
        )

        res = model_a.predict_image(img_path).to_dict()
        results.append(res)

        if res["status"] == "success":
            succeeded += 1
            total_detections += int(res["num_detections"])
        else:
            failed += 1

        _emit(
            {
                "event": "result",
                "current": idx,
                "total": total,
                "percent": round(idx * 100.0 / max(1, total), 1),
                "result": res,
            },
            stream=stream,
        )

    summary = {
        "event": "done",
        "total": total,
        "succeeded": succeeded,
        "failed": failed,
        "total_detections": total_detections,
        "model_id": model_a.model_id,
        "device": str(loaded.device),
        "results": results,
    }
    _emit(summary, stream=stream)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SurfInspect Stage 1 batch inference")
    parser.add_argument("--images", nargs="*", help="Explicit image paths to inspect")
    parser.add_argument("--folder", help="Folder containing steel surface images")
    parser.add_argument("--manifest", help="JSON file listing image paths")
    parser.add_argument(
        "--stdin-json",
        action="store_true",
        help="Read JSON image list or {'images': [...]} from stdin",
    )
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--device", default=None, help="Force 'cpu' or 'cuda'")
    parser.add_argument("--obj-thresh", type=float, default=0.35)
    parser.add_argument("--nms-thresh", type=float, default=0.4)
    parser.add_argument("--max-dets", type=int, default=100)
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Emit JSON lines for init/progress/result/done events",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        image_paths = resolve_input_paths(args)
        if not image_paths:
            raise ValueError(
                "No input images provided. Use --images, --folder, --manifest, or --stdin-json."
            )
        summary = run_batch(
            image_paths=image_paths,
            checkpoint_path=args.checkpoint,
            device=args.device,
            obj_thresh=args.obj_thresh,
            nms_thresh=args.nms_thresh,
            max_dets=args.max_dets,
            stream=args.stream,
        )
        if not args.stream:
            sys.stdout.write(json.dumps(summary, indent=2) + "\n")
        return 0
    except Exception as exc:
        err_payload = {"event": "fatal_error", "error": str(exc)}
        if args.stream:
            _emit(err_payload, stream=True)
        else:
            sys.stderr.write(json.dumps(err_payload) + "\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
