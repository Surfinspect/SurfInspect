"""Shared CLI input handling for SurfInspect inference scripts."""

from __future__ import annotations

import json
import os
import sys

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect_folder_images(folder_path: str) -> list[str]:
    """Collect candidate image files from a folder (non-recursive sorted)."""
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Folder does not exist: '{folder_path}'")

    paths: list[str] = []
    for entry in sorted(os.listdir(folder_path)):
        full_path = os.path.join(folder_path, entry)
        if not os.path.isfile(full_path):
            continue
        ext = os.path.splitext(entry)[1].lower()
        if ext in SUPPORTED_IMAGE_EXTENSIONS:
            paths.append(full_path)
    return paths


def resolve_input_paths(args) -> list[str]:
    """Resolve image paths from --images/--folder/--manifest/--stdin-json."""
    paths: list[str] = []
    if getattr(args, "images", None):
        paths.extend(args.images)
    if getattr(args, "folder", None):
        paths.extend(collect_folder_images(args.folder))
    if getattr(args, "manifest", None):
        with open(args.manifest, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "images" in data:
            paths.extend(data["images"])
        elif isinstance(data, list):
            paths.extend(data)
        else:
            raise ValueError("Manifest JSON must be a list or an object with 'images'")
    if getattr(args, "stdin_json", False):
        raw = sys.stdin.read().strip()
        if raw:
            data = json.loads(raw)
            if isinstance(data, dict) and "images" in data:
                paths.extend(data["images"])
            elif isinstance(data, list):
                paths.extend(data)
            else:
                raise ValueError("Stdin JSON must be a list or an object with 'images'")

    # Deduplicate preserving order
    seen: set[str] = set()
    unique_paths: list[str] = []
    for p in paths:
        norm = os.path.abspath(p)
        if norm not in seen:
            seen.add(norm)
            unique_paths.append(norm)
    return unique_paths
