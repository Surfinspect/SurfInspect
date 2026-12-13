#!/usr/bin/env python3
"""Training entry point (PLAN.md Phase 2.3).

Trains the convolutional autoencoder on defect-free patches only (the
``train``/``val`` manifests contain ``Real_clean`` plates), monitors masked MSE
on the good validation split, and writes everything needed for the run log:

* ``runs/<run_id>/best.pt`` and ``last.pt`` (model + optimizer + config)
* ``runs/<run_id>/config.yaml``, ``history.csv``, ``loss_curve.png``
* ``runs/<run_id>/recon_epoch_XXX.png`` input-vs-reconstruction grids
* one row in ``runs/run_log.csv`` (schema in PLAN.md 2.4)

Usage:
    python -m src.train --config configs/ae_baseline.yaml
    python -m src.train --config configs/ae_baseline.yaml --set data.batch_size=8 --epochs 2
    python -m src.train --config configs/ae_baseline.yaml --overfit-images 16 --epochs 50
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe before pyplot is imported

import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from tqdm import tqdm  # noqa: E402

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibrate import calibrate_checkpoint  # noqa: E402
from src.data.dataset import DatasetError, get_dataloader  # noqa: E402
from src.models.autoencoder import (  # noqa: E402
    ConvAutoencoder,
    count_parameters,
)
from src.utils.checkpoint import (  # noqa: E402
    CheckpointError,
    save_checkpoint_atomic,
    validate_inference_config,
)
from src.utils.config import (  # noqa: E402
    apply_overrides,
    load_config,
    pick_device,
    resolve_runs_root,
    snapshot,
)
from src.utils.logging import append_run_log, git_commit  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


def masked_mse(
    x: torch.Tensor, x_hat: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """MSE over valid pixels only when a mask is given (PLAN.md 2.3)."""
    if mask is None:
        return F.mse_loss(x_hat, x)
    difference = (x_hat - x) ** 2 * mask.to(x_hat.dtype)
    denominator = mask.sum() * difference.shape[1]
    if denominator <= 0:
        return F.mse_loss(x_hat, x)
    return difference.sum() / denominator


def unpack_batch(batch, split: str, masking: bool):
    """Split a collated batch into ``(images, masks, labels, paths)``."""
    items = list(batch)
    images = items.pop(0)
    masks = items.pop(0) if masking else None
    labels = paths = None
    if split == "test":
        labels = items.pop(0)
        paths = items.pop(0)
    return images, masks, labels, paths


def run_epoch(
    model: torch.nn.Module,
    loader,
    *,
    split: str,
    device: torch.device,
    masking: bool,
    training: bool,
    optimizer: torch.optim.Optimizer | None,
    desc: str,
) -> float:
    model.train(training)
    total = 0.0
    seen = 0
    progress = tqdm(loader, desc=desc, leave=False)
    for batch in progress:
        images, masks, _, _ = unpack_batch(batch, split, masking)
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True) if masks is not None else None
        with torch.set_grad_enabled(training):
            x_hat = model(images)
            loss = masked_mse(images, x_hat, masks)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total += loss.item() * images.shape[0]
        seen += images.shape[0]
        progress.set_postfix(loss=f"{loss.item():.5f}")
    progress.close()
    return total / max(seen, 1)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    epoch: int,
    train_loss: float,
    val_loss: float | None,
    config: dict,
) -> None:
    save_checkpoint_atomic(
        path,
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "config": config,
        },
    )


def write_history(path: Path, history: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("epoch", "train_loss", "val_loss"))
        writer.writeheader()
        writer.writerows(history)


def save_loss_curve(path: Path, history: list[dict]) -> None:
    epochs = [row["epoch"] for row in history]
    figure, axis = plt.subplots(figsize=(6.5, 4.0))
    axis.plot(epochs, [row["train_loss"] for row in history], label="train")
    if any(row["val_loss"] is not None for row in history):
        axis.plot(
            epochs,
            [row["val_loss"] if row["val_loss"] is not None else math.nan for row in history],
            label="val",
        )
    axis.set_xlabel("epoch")
    axis.set_ylabel("masked MSE")
    axis.set_yscale("log")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def save_reconstruction_grid(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    masking: bool,
    path: Path,
    max_images: int,
    epoch: int,
) -> None:
    model.eval()
    batch = next(iter(loader))
    images, _, _, _ = unpack_batch(batch, "val", masking)
    images = images[: max(1, max_images)].to(device)
    with torch.no_grad():
        x_hat = model(images)

    count = images.shape[0]
    figure, axes = plt.subplots(2, count, figsize=(1.9 * count, 4.2), squeeze=False)
    for column in range(count):
        for row, (image, title) in enumerate(
            ((images[column, 0], "input"), (x_hat[column, 0], "reconstruction"))
        ):
            axis = axes[row][column]
            axis.imshow(image.detach().cpu().numpy(), cmap="gray", vmin=0, vmax=1)
            axis.set_title(title, fontsize=8)
            axis.axis("off")
    figure.suptitle(f"epoch {epoch}")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the convolutional autoencoder (PLAN.md Phase 2)."
    )
    parser.add_argument("--config", default="configs/ae_baseline.yaml")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        dest="overrides",
        metavar="KEY=VALUE",
        help="override config values, e.g. --set data.batch_size=8",
    )
    parser.add_argument("--device", default=None, help="auto (default), cpu or cuda")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--overfit-images", type=int, default=None)
    parser.add_argument("--limit-train-patches", type=int, default=None)
    parser.add_argument("--rebuild-index", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    config = apply_overrides(config, args.overrides)
    if args.device:
        config["device"] = args.device
    if args.epochs is not None:
        config["train"]["epochs"] = args.epochs
    if args.run_name is not None:
        config["train"]["run_name"] = args.run_name
    if args.overfit_images is not None:
        config["train"]["overfit_images"] = args.overfit_images
    if args.limit_train_patches is not None:
        config["train"]["limit_train_patches"] = args.limit_train_patches

    # Fail before training, not when the checkpoint is used at inference time: a
    # checkpoint must pin everything src.infer reads (PLAN.md 2.2).
    validate_inference_config(config)

    set_seed(int(config["seed"]))
    device = pick_device(config)
    masking = bool(config["data"]["masking"])

    train_loader = get_dataloader("train", config, rebuild_index=args.rebuild_index)
    try:
        val_loader = get_dataloader("val", config)
    except DatasetError as exc:
        print(f"warning: training without validation split ({exc})")
        val_loader = None

    model = ConvAutoencoder(
        in_channels=1,
        base_channels=int(config["model"]["base_channels"]),
        latent_dim=int(config["model"]["latent_dim"]),
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["train"]["lr"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )

    run_name = config["train"].get("run_name") or Path(args.config).stem
    run_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{run_name}"
    run_dir = resolve_runs_root(config) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(snapshot(config), encoding="utf-8")

    train_images = len({row["path"] for row in train_loader.dataset.rows})
    val_images = (
        len({row["path"] for row in val_loader.dataset.rows}) if val_loader else 0
    )
    print(f"run:         {run_dir}")
    print(f"device:      {device}")
    print(f"parameters:  {count_parameters(model):,}")
    print(
        f"patches:     train={len(train_loader.dataset)} ({train_images} images), "
        f"val={len(val_loader.dataset) if val_loader else 0} ({val_images} images)"
    )

    epochs = int(config["train"]["epochs"])
    patience = int(config["train"].get("early_stop_patience", 0))
    visuals_every = int(config["train"].get("visuals_every", 5))
    num_visuals = int(config["train"].get("num_visuals", 8))
    visual_loader = val_loader if val_loader is not None else train_loader

    history: list[dict] = []
    best_score = math.inf
    best_epoch = 0
    stale = 0

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(
            model,
            train_loader,
            split="train",
            device=device,
            masking=masking,
            training=True,
            optimizer=optimizer,
            desc=f"epoch {epoch}/{epochs} train",
        )
        val_loss = None
        if val_loader is not None:
            val_loss = run_epoch(
                model,
                val_loader,
                split="val",
                device=device,
                masking=masking,
                training=False,
                optimizer=None,
                desc=f"epoch {epoch}/{epochs} val",
            )

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        message = f"epoch {epoch:>3}/{epochs}: train {train_loss:.6f}"
        if val_loss is not None:
            message += f", val {val_loss:.6f}"
        print(message)

        score = val_loss if val_loss is not None else train_loss
        if score < best_score:
            best_score, best_epoch, stale = score, epoch, 0
            save_checkpoint(
                run_dir / "best.pt",
                model,
                optimizer,
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                config=config,
            )
        else:
            stale += 1
        save_checkpoint(
            run_dir / "last.pt",
            model,
            optimizer,
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            config=config,
        )

        write_history(run_dir / "history.csv", history)
        save_loss_curve(run_dir / "loss_curve.png", history)
        if visuals_every > 0 and (epoch % visuals_every == 0 or epoch == epochs):
            save_reconstruction_grid(
                model,
                visual_loader,
                device,
                masking,
                run_dir / f"recon_epoch_{epoch:03d}.png",
                num_visuals,
                epoch,
            )

        if patience and stale >= patience:
            print(f"early stopping at epoch {epoch}: no improvement for {patience} epochs")
            break

    # Calibrate the *best* checkpoint (not the in-memory model, which holds the
    # last-epoch weights): the clean-val error distribution is what src.infer
    # scales the heatmaps with. Written atomically, weights asserted unchanged.
    vmax_note = ""
    if val_loader is not None and (run_dir / "best.pt").is_file():
        try:
            calibration = calibrate_checkpoint(
                run_dir / "best.pt",
                split="val",
                force=True,
                loader=val_loader,
                device=device,
            )
        except CheckpointError as exc:
            print(f"warning: calibration skipped ({exc})")
        else:
            vmax_note = f"; vmax_default={calibration['vmax_default']:.4g}"
            print(
                f"calibration: vmax_default="
                f"{calibration['vmax_default']:.6g} "
                f"(p{calibration['vmax_percentile']} of clean val)"
            )
    else:
        print("warning: calibration skipped (no best checkpoint or no val split)")

    dataset_key = str(config["data"].get("dataset") or "fraunhofer").lower()
    dataset_label = (
        "severstal-steel" if dataset_key == "severstal" else "fraunhofer-steelplates"
    )
    augmentations = (
        "flip_hv,brightness,contrast" if config["data"].get("augment") else "none"
    )
    notes = (
        f"patches train={len(train_loader.dataset)}"
        f" val={len(val_loader.dataset) if val_loader else 0}; "
        f"tile={config['data']['image_size']}/{config['data']['tile_stride']}; "
        f"masking={masking}; "
        f"local_norm={config['data']['local_normalization']}; "
        f"max_invalid={config['data']['max_invalid_fraction']}; "
        f"best_epoch={best_epoch}"
        f"{vmax_note}"
    )
    append_run_log(
        resolve_runs_root(config) / "run_log.csv",
        {
            "run_id": run_id,
            "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "dataset": dataset_label,
            "image_size": config["data"]["image_size"],
            "model": "conv_ae",
            "latent_dim": config["model"]["latent_dim"],
            "loss": config["train"]["loss"],
            "optimizer": config["train"]["optimizer"],
            "lr": config["train"]["lr"],
            "batch_size": config["data"]["batch_size"],
            "epochs": len(history),
            "seed": config["seed"],
            "augmentations": augmentations,
            "train_images": train_images,
            "val_images": val_images,
            "final_train_loss": history[-1]["train_loss"],
            "best_val_loss": best_score,
            "checkpoint_path": str(run_dir / "best.pt"),
            "notes": notes,
        },
    )

    print(f"done: best={best_score:.6f} (epoch {best_epoch}); checkpoint {run_dir / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
