"""Configuration loading and path resolution (PLAN.md conventions).

Everything platform-dependent is resolved here so no module hard-codes paths:

* data root:       ``config["data"]["root"]`` -> ``$DATA_ROOT/raw`` -> ``<repo>/data/raw``
* processed root:  ``config["data"]["processed"]`` -> ``$DATA_ROOT/processed`` -> ``<repo>/data/processed``
* runs root:       ``config["train"]["runs_root"]`` -> ``$RUNS_ROOT`` -> ``<repo>/runs``

The defaults in :data:`DEFAULTS` are the provisional baseline: the Phase 1.2
exploration that would fix the tile stride, local normalization and the patch
filter threshold is deferred, so those knobs are config-overridable and marked
in ``configs/ae_baseline.yaml``.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

#: Version of the checkpoint config contract (PLAN.md 2.2). Bump it whenever a
#: value the inference path reads changes meaning; ``src.infer`` refuses a
#: checkpoint stamped with an older/newer version.
CONFIG_VERSION = 1

DEFAULTS: dict = {
    "config_version": CONFIG_VERSION,
    "seed": 42,
    "device": "auto",
    "data": {
        "dataset": "fraunhofer",
        "root": None,
        "processed": None,
        "manifests": None,
        "patch_index": None,
        "image_size": 256,
        "tile_stride": 256,
        "masking": True,
        "max_invalid_fraction": 0.05,
        "local_normalization": "none",
        "gaussian_sigma": 32.0,
        "denoise": False,
        "augment": True,
        "batch_size": 32,
        "num_workers": 4,
        "pin_memory": True,
        "image_cache": 4,
    },
    "model": {
        "in_channels": 1,
        "base_channels": 32,
        "latent_dim": 256,
    },
    "train": {
        "epochs": 50,
        "lr": 1.0e-3,
        "optimizer": "adam",
        "weight_decay": 0.0,
        "loss": "mse",
        "early_stop_patience": 0,
        "runs_root": None,
        "run_name": None,
        "visuals_every": 5,
        "num_visuals": 8,
        "overfit_images": 0,
        "limit_train_patches": 0,
    },
}


def repo_root() -> Path:
    """Return the repository root (two levels above ``src/utils``)."""
    return Path(__file__).resolve().parents[2]


def _merge(base: dict, override: dict | None) -> dict:
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path) -> dict:
    """Load a YAML config and merge it over :data:`DEFAULTS`."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"config not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"config must be a YAML mapping: {config_path}")
    return _merge(DEFAULTS, raw)


def apply_overrides(config: dict, overrides: list[str]) -> dict:
    """Apply ``--set a.b=value`` style overrides (values parsed as YAML)."""
    result = copy.deepcopy(config)
    for item in overrides:
        key, separator, value = str(item).partition("=")
        if not separator or not key.strip():
            raise ValueError(f"override must look like key=value, got {item!r}")
        parts = key.strip().split(".")
        node = result
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"cannot override non-mapping key in {item!r}")
        node[parts[-1]] = yaml.safe_load(value)
    return result


def resolve_data_root(config: dict) -> Path:
    explicit = config["data"].get("root")
    if explicit:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("DATA_ROOT")
    if env:
        return (Path(env).expanduser() / "raw").resolve()
    return repo_root() / "data" / "raw"


def resolve_processed_root(config: dict) -> Path:
    explicit = config["data"].get("processed")
    if explicit:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("DATA_ROOT")
    if env:
        return (Path(env).expanduser() / "processed").resolve()
    return repo_root() / "data" / "processed"


def resolve_manifests_dir(config: dict) -> Path:
    explicit = config["data"].get("manifests")
    if explicit:
        return Path(explicit).expanduser().resolve()
    return resolve_processed_root(config) / "splits"


def resolve_patch_index_dir(config: dict) -> Path:
    explicit = config["data"].get("patch_index")
    if explicit:
        return Path(explicit).expanduser().resolve()
    return resolve_processed_root(config) / "patch_index"


def resolve_masks_dir(config: dict) -> Path:
    """Return the directory holding decoded PNG masks (e.g. for Severstal)."""
    return resolve_processed_root(config) / "masks"


def resolve_runs_root(config: dict) -> Path:
    explicit = config["train"].get("runs_root")
    if explicit:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("RUNS_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return repo_root() / "runs"


def pick_device(config: dict, override=None):
    """Return the torch device, honouring ``device: auto|cpu|cuda``."""
    import torch

    if isinstance(override, torch.device):
        return override
    requested = str(
        override if override is not None else config.get("device", "auto")
    ).lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device: cuda requested but torch.cuda.is_available() is False")
    return torch.device(requested)


def snapshot(config: dict) -> str:
    """Serialise the effective config for the run directory."""
    return yaml.safe_dump(config, sort_keys=True, allow_unicode=True)
