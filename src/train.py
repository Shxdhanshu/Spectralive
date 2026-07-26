"""Training loop.

Config-driven, seeded, class-balanced, and checkpointed on best VALIDATION ACER --
not on best loss. Loss is a poor proxy here: with heavily imbalanced classes it keeps
improving long after the operating point has stopped getting better.

    L = L_binary + lambda * L_auxiliary

``L_binary`` is BCE-with-logits using ``pos_weight`` (or focal loss), on top of a
class-balanced sampler. ``L_auxiliary`` is 3-way cross-entropy over
{live, physical, digital}: a regulariser that forces the model to distinguish attack
*families*, and the head that lets demo.py name the predicted family. ``lambda = 0``
is itself ablation A6.

Usage::

    python -m src.train --config configs/protocol_p1.yaml
    python -m src.train --config configs/protocol_p3.yaml --subset \\
        --set protocol=p3_a model.variant=spatial_only seed=2024
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from src import metrics as M
from src.data.dataset import make_dataset, make_loader
from src.evaluate import predict
from src.models.spectralive import build_model
from src.utils import (
    add_override_argument,
    append_result_row,
    count_parameters,
    get_device,
    get_logger,
    load_config,
    resolve_path,
    save_config,
    set_seed,
)

LOGGER = get_logger()


# --------------------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------------------
def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Focal loss on the binary head: down-weights the easy majority of attacks."""
    bce = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight, reduction="none"
    )
    probs = torch.sigmoid(logits)
    p_t = probs * targets + (1 - probs) * (1 - targets)
    return ((1.0 - p_t).pow(gamma) * bce).mean()


class SpectraliveLoss(nn.Module):
    """``L_binary + lambda * L_auxiliary``."""

    def __init__(
        self,
        loss_type: str = "bce",
        focal_gamma: float = 2.0,
        pos_weight: float | None = None,
        aux_lambda: float = 0.3,
    ) -> None:
        super().__init__()
        if loss_type not in ("bce", "focal"):
            raise ValueError(f"Unknown loss type {loss_type!r}")
        self.loss_type = loss_type
        self.focal_gamma = float(focal_gamma)
        self.aux_lambda = float(aux_lambda)
        self.register_buffer(
            "pos_weight",
            torch.tensor(float(pos_weight)) if pos_weight is not None else None,
            persistent=False,
        )

    def forward(
        self,
        outputs: dict,
        labels: torch.Tensor,
        aux_labels: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        logits = outputs["logit"]
        weight = self.pos_weight.to(logits.device) if self.pos_weight is not None else None

        if self.loss_type == "focal":
            binary = focal_bce_with_logits(logits, labels, self.focal_gamma, weight)
        else:
            binary = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=weight)

        total = binary
        aux_value = 0.0
        if self.aux_lambda > 0 and outputs.get("aux_logits") is not None:
            aux = F.cross_entropy(outputs["aux_logits"], aux_labels)
            total = total + self.aux_lambda * aux
            aux_value = float(aux.detach())

        return total, {
            "loss": float(total.detach()),
            "loss_binary": float(binary.detach()),
            "loss_aux": aux_value,
        }


# --------------------------------------------------------------------------------------
# Schedule
# --------------------------------------------------------------------------------------
def build_scheduler(optimiser, cfg: dict, steps_per_epoch: int):
    """Cosine decay with linear warmup, stepped per iteration."""
    optim_cfg = cfg.get("optim", {})
    epochs = int(optim_cfg.get("epochs", 15))
    warmup_epochs = float(optim_cfg.get("warmup_epochs", 1))
    total = max(1, epochs * steps_per_epoch)
    warmup = max(1, int(warmup_epochs * steps_per_epoch))

    if optim_cfg.get("scheduler", "cosine") != "cosine":
        return None

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimiser, lr_lambda)


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------
def validation_acer(model, loader, device, bpcer_target: float = 0.01) -> dict:
    """Model-selection metric: ACER on validation at the validation-fitted EER threshold.

    Fitting and evaluating on validation is correct here -- this is model selection.
    Test is not touched anywhere in this file.
    """
    preds = predict(model, loader, device)
    threshold = M.fit_eer_threshold(preds.scores, preds.labels)
    metrics = M.evaluate_scores(
        preds.scores, preds.labels, preds.attack_types, threshold, criterion="eer"
    )
    bpcer_threshold = M.fit_bpcer_threshold(preds.scores, preds.labels, bpcer_target)
    strict = M.evaluate_scores(
        preds.scores, preds.labels, preds.attack_types, bpcer_threshold, criterion="bpcer1"
    )
    return {
        "val_acer": metrics.acer,
        "val_apcer_mean": metrics.apcer_mean,
        "val_bpcer": metrics.bpcer,
        "val_auc": metrics.auc,
        "val_hter": metrics.hter,
        "val_eer_threshold": threshold,
        "val_acer_at_bpcer1": strict.acer,
    }


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def train(cfg: dict, tag: str = "") -> Path:
    seed = int(cfg.get("seed", 1337))
    set_seed(seed)
    device = get_device()
    protocol = cfg["protocol"]

    train_ds = make_dataset(cfg, "train", protocol=protocol)
    val_ds = make_dataset(cfg, "val", protocol=protocol)
    train_loader = make_loader(cfg, train_ds)
    val_loader = make_loader(cfg, val_ds)
    LOGGER.info("train: %s", train_ds.describe())
    LOGGER.info("val:   %s", val_ds.describe())

    model = build_model(cfg).to(device)
    LOGGER.info(
        "model %s/%s | %.2fM trainable parameters",
        cfg["model"].get("arch", "spectralive"),
        cfg["model"].get("variant"),
        count_parameters(model) / 1e6,
    )

    loss_cfg = cfg.get("loss", {})
    pos_weight = loss_cfg.get("pos_weight", "auto")
    if pos_weight == "auto":
        pos_weight = train_ds.pos_weight()
        LOGGER.info("pos_weight auto = %.3f (n_attack / n_live)", pos_weight)
    criterion = SpectraliveLoss(
        loss_type=loss_cfg.get("type", "bce"),
        focal_gamma=float(loss_cfg.get("focal_gamma", 2.0)),
        pos_weight=float(pos_weight) if pos_weight is not None else None,
        aux_lambda=float(loss_cfg.get("aux_lambda", 0.3)),
    ).to(device)

    optim_cfg = cfg.get("optim", {})
    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=float(optim_cfg.get("lr", 3e-4)),
        weight_decay=float(optim_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = build_scheduler(optimiser, cfg, max(1, len(train_loader)))
    use_amp = bool(optim_cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    grad_clip = float(optim_cfg.get("grad_clip", 5.0))
    epochs = int(optim_cfg.get("epochs", 15))

    run_name = f"{protocol}_{cfg['model'].get('variant', 'both')}_seed{seed}"
    if tag:
        run_name += f"_{tag}"
    ckpt_dir = resolve_path(cfg, "checkpoints_dir")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_name}.pt"
    log_csv = resolve_path(cfg, "results_dir") / "train_log.csv"

    wandb_run = None
    if cfg.get("logging", {}).get("wandb", False):
        try:
            import wandb

            wandb_run = wandb.init(
                project=cfg["logging"].get("project", "spectralive"),
                name=run_name,
                config=cfg,
            )
        except Exception as exc:
            LOGGER.warning("wandb disabled (%s)", exc)

    best_acer = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        running: dict[str, float] = {}
        started = time.time()

        progress = tqdm(train_loader, desc=f"epoch {epoch}/{epochs}", leave=False)
        for step, batch in enumerate(progress, 1):
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            aux_labels = batch["aux_label"].to(device, non_blocking=True)

            optimiser.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(images)
                loss, parts = criterion(outputs, labels, aux_labels)

            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimiser)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimiser)
            scaler.update()
            if scheduler is not None:
                scheduler.step()

            for key, value in parts.items():
                running[key] = running.get(key, 0.0) + value
            progress.set_postfix(loss=f"{running['loss'] / step:.4f}")

        train_stats = {k: v / max(1, len(train_loader)) for k, v in running.items()}
        val_stats = validation_acer(
            model, val_loader, device, float(cfg.get("eval", {}).get("bpcer_target", 0.01))
        )

        LOGGER.info(
            "epoch %2d/%d | loss %.4f (bin %.4f aux %.4f) | val ACER %.2f%% "
            "BPCER %.2f%% AUC %.4f | %.0fs",
            epoch,
            epochs,
            train_stats["loss"],
            train_stats["loss_binary"],
            train_stats["loss_aux"],
            val_stats["val_acer"] * 100,
            val_stats["val_bpcer"] * 100,
            val_stats["val_auc"],
            time.time() - started,
        )

        row = {
            "run": run_name,
            "protocol": protocol,
            "variant": cfg["model"].get("variant"),
            "seed": seed,
            "epoch": epoch,
            "lr": optimiser.param_groups[0]["lr"],
            **{k: round(v, 6) for k, v in train_stats.items()},
            **{k: round(float(v), 6) for k, v in val_stats.items()},
        }
        append_result_row(log_csv, row)
        if wandb_run is not None:
            wandb_run.log(row)

        # Best on validation ACER, never on loss.
        if val_stats["val_acer"] < best_acer:
            best_acer = val_stats["val_acer"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "seed": seed,
                    "val_acer": round(best_acer * 100, 4),
                    "protocol": protocol,
                },
                ckpt_path,
            )
            LOGGER.info("  new best val ACER %.2f%% -> %s", best_acer * 100, ckpt_path)

    save_config(cfg, ckpt_dir / f"{run_name}.yaml")
    LOGGER.info("Training complete. Best val ACER %.2f%% | %s", best_acer * 100, ckpt_path)
    if wandb_run is not None:
        wandb_run.finish()
    return ckpt_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/protocol_p1.yaml")
    parser.add_argument(
        "--subset",
        action="store_true",
        help="Sample 20%% of identities for fast iteration (sec 3.4).",
    )
    parser.add_argument("--tag", default="")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate after training")
    add_override_argument(parser)
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    if args.subset:
        cfg.setdefault("data", {})["subset_fraction"] = 0.2
        LOGGER.info("--subset: sampling 20%% of identities")

    ckpt = train(cfg, tag=args.tag)

    if args.evaluate:
        from src.evaluate import evaluate_checkpoint

        evaluate_checkpoint(cfg, ckpt, tag=args.tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
