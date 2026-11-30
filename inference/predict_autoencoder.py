"""Batch inference CLI for SurfInspect Model B (reconstruction-error heatmaps).

Supports the same input modes as the Model A CLI:
  - Explicit image paths (--images ...)
  - Folder scanning (--folder <dir>)
  - JSON manifest file (--manifest <path>) or JSON stdin (--stdin-json)
  - Streaming JSON-lines output (--stream) for the Vite bridge

The actual model lives in the sibling Component B repo (``../autoencoder``);
this script only adapts it to SurfInspect's NDJSON protocol.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Ensure sibling imports work regardless of current working directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cli_utils import resolve_input_paths  # noqa: E402
from model_b_autoencoder import (  # noqa: E402
    DEFAULT_CHECKPOINT_PATH,
    AutoencoderAnomalyModel,
)


def _emit(payload: dict, stream: bool) -> None:
    if stream:
        sys.stdout.write(json.dumps(payload) + "\n")
        sys.stdout.flush()


def run_batch(
    image_paths,
    checkpoint_path: str | None = None,
    device: str | None = None,
    max_size: int | None = None,
    stride: int | None = None,
    stream: bool = False,
) -> dict:
    image_list = list(image_paths)
    total = len(image_list)

    model = AutoencoderAnomalyModel(
        checkpoint_path=checkpoint_path,
        device=device,
        max_size=max_size,
        stride=stride,
    )

    _emit(
        {
            "event": "init",
            "total": total,
            "model_id": model.model_id,
            "device": str(model.device),
            "checkpoint": str(model.checkpoint_path),
            "vmax": model.vmax,
            "tile_size": model.tile_size,
            "tile_stride": int(model.stride or model.tile_stride),
        },
        stream=stream,
    )

    results = []
    succeeded = 0
    failed = 0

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

        result = model.predict_image(img_path).to_dict()
        results.append(result)

        if result["status"] == "success":
            succeeded += 1
        else:
            failed += 1

        _emit(
            {
                "event": "result",
                "current": idx,
                "total": total,
                "percent": round(idx * 100.0 / max(1, total), 1),
                "result": result,
            },
            stream=stream,
        )

    summary = {
        "event": "done",
        "total": total,
        "succeeded": succeeded,
        "failed": failed,
        "model_id": model.model_id,
        "device": str(model.device),
        "vmax": model.vmax,
    }
    if not stream:
        # The streaming path already sent every result; avoid duplicating the
        # base64 PNGs in the terminal summary.
        summary["results"] = results
    _emit(summary, stream=stream)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SurfInspect Model B reconstruction-error inference"
    )
    parser.add_argument("--images", nargs="*", help="Explicit image paths to inspect")
    parser.add_argument("--folder", help="Folder containing steel surface images")
    parser.add_argument("--manifest", help="JSON file listing image paths")
    parser.add_argument(
        "--stdin-json",
        action="store_true",
        help="Read JSON image list or {'images': [...]} from stdin",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help=f"best.pt or run directory (default: {DEFAULT_CHECKPOINT_PATH})",
    )
    parser.add_argument("--device", default=None, help="Force 'cpu' or 'cuda'")
    parser.add_argument(
        "--max-size",
        type=int,
        default=None,
        help="Downscale uploads larger than this before tiling",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Override the checkpoint tile stride (default: checkpoint value)",
    )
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
            max_size=args.max_size,
            stride=args.stride,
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
