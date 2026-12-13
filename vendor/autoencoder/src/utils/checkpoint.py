"""Checkpoint contract: loading, validating and safely re-saving (PLAN.md 2.2).

A checkpoint is the only thing the inference path reads. Besides the weights it
carries ``ckpt["config"]``, which must pin every knob the model was trained with:
tile size and stride, the mask threshold, the normalization mode and sigma, the
denoise flag and the model shape. Nothing on the inference path falls back to the
code-level defaults in :data:`src.utils.config.DEFAULTS`, so adding a new key to
the code cannot silently change how an old checkpoint is preprocessed - a missing
value is a hard :class:`CheckpointError`.

``ckpt["calibration"]`` (written by :mod:`src.calibrate`) stores the clean-split
pixel-error distribution. Its ``vmax_default`` is the fixed colour scale the
heatmaps use, so a clean image cannot be stretched to look defective.
"""

from __future__ import annotations

import copy
import math
import os
import tempfile
from pathlib import Path

import torch

from src.utils.config import CONFIG_VERSION

#: Every value the inference path reads straight out of ``ckpt["config"]``; each
#: entry is a path into the config mapping. Adding a key here, or changing what a
#: stored value means, is a contract change: bump ``CONFIG_VERSION`` in
#: :mod:`src.utils.config`.
REQUIRED_INFERENCE_KEYS: tuple[tuple[str, ...], ...] = (
    ("config_version",),
    ("data", "image_size"),
    ("data", "tile_stride"),
    ("data", "masking"),
    ("data", "max_invalid_fraction"),
    ("data", "local_normalization"),
    ("data", "gaussian_sigma"),
    ("data", "denoise"),
    ("model", "in_channels"),
    ("model", "base_channels"),
    ("model", "latent_dim"),
)

#: Quantiles stored by :mod:`src.calibrate` and selectable on the infer CLI.
CALIBRATION_QUANTILES: tuple[float, ...] = (50.0, 90.0, 99.0, 99.5, 99.9)
#: Default heatmap saturation point: the 99.5th percentile of clean-val error.
DEFAULT_VMAX_PERCENTILE = 99.5

#: Config leaves :func:`migrate_inference_config` may add to a pre-contract
#: checkpoint. They are unambiguous from the weights (or the schema version);
#: everything else must already be present, because inventing a tile size, a
#: stride or a mask threshold would silently change the preprocessing.
MIGRATABLE_CONFIG_KEYS: tuple[tuple[str, ...], ...] = (
    ("config_version",),
    ("model", "in_channels"),
)

#: Sidecar file mirroring ``ckpt["calibration"]`` for readability.
CALIBRATION_FILE = "calibration.json"

_MISSING = object()


class CheckpointError(RuntimeError):
    """A checkpoint is missing, malformed or violates the inference contract."""


def quantile_key(percentile: float) -> str:
    """Canonical dictionary key for a percentile (``99.5`` -> ``"99.5"``)."""
    return "%g" % float(percentile)


def _lookup(config: dict, path: tuple[str, ...]):
    node = config
    for part in path:
        if not isinstance(node, dict) or part not in node:
            return _MISSING
        node = node[part]
    return node


def validate_inference_config(config, *, require_version: bool = True) -> None:
    """Raise unless ``config`` pins every value the inference path needs.

    ``require_version=False`` is for :mod:`src.calibrate`, which is the tool that
    upgrades a legacy checkpoint by stamping ``config_version``.
    """
    missing = []
    for path in REQUIRED_INFERENCE_KEYS:
        if path == ("config_version",) and not require_version:
            continue
        value = _lookup(config, path)
        if value is _MISSING or value is None:
            missing.append(".".join(path))
    if missing:
        raise CheckpointError(
            "checkpoint config is missing values the inference path needs: "
            + ", ".join(sorted(missing))
            + ". Run `python -m src.calibrate --checkpoint <file>` to upgrade the "
            "checkpoint, or retrain with the current code."
        )
    if not require_version:
        return
    version = int(_lookup(config, ("config_version",)))
    if version != CONFIG_VERSION:
        raise CheckpointError(
            f"checkpoint config_version {version} is not the supported version "
            f"{CONFIG_VERSION}; retrain or migrate the checkpoint explicitly"
        )


def resolve_checkpoint_path(value: str | Path, which: str = "best") -> Path:
    """Accept a checkpoint file or a run directory (``<run_dir>/<which>.pt``)."""
    path = Path(value).expanduser()
    if path.is_dir():
        path = path / f"{which}.pt"
    if not path.is_file():
        raise CheckpointError(f"checkpoint not found: {path}")
    return path


def load_checkpoint(path: str | Path, map_location="cpu") -> dict:
    """Load a checkpoint written by :mod:`src.train`."""
    checkpoint_path = Path(path).expanduser()
    if not checkpoint_path.is_file():
        raise CheckpointError(f"checkpoint not found: {checkpoint_path}")
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=map_location, weights_only=False
        )
    except TypeError:  # torch < 1.13 has no weights_only argument
        checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if not isinstance(checkpoint, dict):
        raise CheckpointError(
            f"unexpected checkpoint contents in {checkpoint_path}: "
            f"{type(checkpoint).__name__} (expected a mapping)"
        )
    return checkpoint


def checkpoint_config(checkpoint: dict, *, require_version: bool = True) -> dict:
    """Return and validate the ``config`` mapping inside ``checkpoint``."""
    config = checkpoint.get("config") if isinstance(checkpoint, dict) else None
    if not isinstance(config, dict):
        raise CheckpointError("checkpoint has no 'config' mapping")
    validate_inference_config(config, require_version=require_version)
    return config


def build_model(config: dict, device):
    """Instantiate the autoencoder described by ``config["model"]``."""
    from src.models.autoencoder import ConvAutoencoder

    model_cfg = config["model"]
    return ConvAutoencoder(
        in_channels=int(model_cfg["in_channels"]),
        base_channels=int(model_cfg["base_channels"]),
        latent_dim=int(model_cfg["latent_dim"]),
    ).to(device)


def migrate_inference_config(config: dict, state_dict: dict) -> dict:
    """Fill in inference keys a pre-contract checkpoint could not have stored.

    Only keys in :data:`MIGRATABLE_CONFIG_KEYS` are derived - ``model.in_channels``
    comes from the first encoder weight, ``config_version`` is the current schema.
    Anything else missing stays missing so :func:`validate_inference_config`
    reports it instead of a guess being baked into an old checkpoint.
    """
    migrated = copy.deepcopy(config)
    migrated.setdefault("config_version", CONFIG_VERSION)
    model_config = migrated.setdefault("model", {})
    if model_config.get("in_channels") is None:
        weight = state_dict.get("encoder.0.0.weight") if state_dict else None
        if weight is None or getattr(weight, "dim", lambda: 0)() != 4:
            raise CheckpointError(
                "cannot derive model.in_channels from the checkpoint; retrain "
                "with the current code"
            )
        model_config["in_channels"] = int(weight.shape[1])
    return migrated


def model_from_checkpoint(checkpoint: dict, device):
    """Build the model from the checkpoint config and load its weights (eval mode)."""
    config = checkpoint_config(checkpoint)
    state = checkpoint.get("model")
    if not isinstance(state, dict) or not state:
        raise CheckpointError("checkpoint has no 'model' state dict")
    model = build_model(config, device)
    model.load_state_dict(state)
    model.eval()
    return model, config


def assert_same_weights(reference: dict, updated: dict) -> None:
    """Raise unless two model state dicts are bit-identical."""
    if set(reference) != set(updated):
        raise CheckpointError(
            "model state dict keys changed while re-saving the checkpoint"
        )
    for key in reference:
        if not torch.equal(reference[key], updated[key]):
            raise CheckpointError(
                f"model weights changed while re-saving the checkpoint: {key}"
            )


def _values_equal(a, b) -> bool:
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return (
            isinstance(a, torch.Tensor)
            and isinstance(b, torch.Tensor)
            and a.shape == b.shape
            and torch.equal(a, b)
        )
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_values_equal(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_values_equal(x, y) for x, y in zip(a, b))
    return a == b


def _flatten(config: dict, prefix: tuple[str, ...] = ()):
    for key, value in config.items():
        path = prefix + (key,)
        if isinstance(value, dict) and value:
            yield from _flatten(value, path)
        else:
            yield path, value


def _verify_config_unchanged(original: dict, replacement) -> None:
    """Allow only the additive migration of :data:`MIGRATABLE_CONFIG_KEYS`."""
    if not isinstance(replacement, dict):
        raise CheckpointError(
            "re-saving the checkpoint replaced 'config' with a non-mapping"
        )
    old = dict(_flatten(original))
    new = dict(_flatten(replacement))
    removed = set(old) - set(new)
    if removed:
        raise CheckpointError(
            f"re-saving the checkpoint dropped config values: "
            f"{sorted('.'.join(path) for path in removed)}"
        )
    added = set(new) - set(old)
    if added - set(MIGRATABLE_CONFIG_KEYS):
        raise CheckpointError(
            "re-saving the checkpoint changed config keys: "
            f"{sorted('.'.join(path) for path in added)}"
        )
    changed = [
        path for path in old if path in new and not _values_equal(old[path], new[path])
    ]
    if changed:
        raise CheckpointError(
            "re-saving the checkpoint changed existing config values: "
            f"{sorted('.'.join(path) for path in changed)}"
        )


def verify_checkpoint_update(reference: dict, updated: dict) -> None:
    """Assert an in-place update changed nothing but ``calibration``.

    The only other tolerated change is the additive config migration performed by
    :mod:`src.calibrate` (:data:`MIGRATABLE_CONFIG_KEYS`), so a legacy checkpoint
    becomes inference-ready without any of its weights moving.
    """
    if "model" in updated:
        assert_same_weights(reference.get("model") or {}, updated["model"])
    for key, value in reference.items():
        if key in ("calibration", "model"):
            continue
        if key not in updated:
            raise CheckpointError(f"re-saving the checkpoint dropped the {key!r} entry")
        if key == "config":
            _verify_config_unchanged(value, updated["config"])
            continue
        if not _values_equal(value, updated[key]):
            raise CheckpointError(
                f"re-saving the checkpoint changed the {key!r} entry"
            )


def save_checkpoint_atomic(
    path: str | Path, payload: dict, *, reference: dict | None = None
) -> None:
    """Write ``payload`` to ``path`` without ever leaving a half-written file.

    The data goes to a sibling temp file which is reloaded from disk and, when
    ``reference`` is given, checked against it before :func:`os.replace` swaps it
    in. The reload makes the weight assertion cover the serialization round-trip,
    not just the in-memory tensors.
    """
    checkpoint_path = Path(path).expanduser()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(
        prefix=f".{checkpoint_path.name}.", suffix=".tmp", dir=str(checkpoint_path.parent)
    )
    os.close(handle)
    temp_path = Path(temp_name)
    try:
        torch.save(payload, temp_path)
        if reference is not None:
            verify_checkpoint_update(reference, load_checkpoint(temp_path))
        os.replace(temp_path, checkpoint_path)
    except BaseException:
        # os.replace is the last step, so a failure here leaves the target intact.
        temp_path.unlink(missing_ok=True)
        raise
