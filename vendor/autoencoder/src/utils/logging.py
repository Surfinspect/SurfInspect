"""Run-log writer for ``runs/run_log.csv`` (PLAN.md 2.4).

Appends one row per training run. The header is written once; missing fields
are stored as empty strings so older logs stay readable when the schema grows.
"""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path

RUN_LOG_COLUMNS = (
    "run_id",
    "date",
    "git_commit",
    "dataset",
    "image_size",
    "model",
    "latent_dim",
    "loss",
    "optimizer",
    "lr",
    "batch_size",
    "epochs",
    "seed",
    "augmentations",
    "train_images",
    "val_images",
    "final_train_loss",
    "best_val_loss",
    "checkpoint_path",
    "notes",
)


def git_commit(cwd: str | Path | None = None) -> str:
    """Return the current git commit hash, or an empty string outside git."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return ""
    return result.stdout.strip()


def append_run_log(path: str | Path, row: dict) -> None:
    """Append ``row`` to the run log, writing the header when it is new."""
    log_path = Path(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    exists = log_path.is_file()
    with log_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=RUN_LOG_COLUMNS, extrasaction="ignore"
        )
        if not exists:
            writer.writeheader()
        writer.writerow({column: row.get(column, "") for column in RUN_LOG_COLUMNS})
