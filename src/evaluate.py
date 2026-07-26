"""Evaluation: validation-fitted thresholds applied frozen to test (spec sec 7.1).

THE ONE RULE THIS FILE EXISTS TO ENFORCE
----------------------------------------
Thresholds are fitted on VALIDATION and applied unchanged to TEST. ``fit_thresholds``
takes a validation prediction bundle; ``score_split`` takes a threshold it cannot
derive. There is no code path that sees test labels before choosing an operating point.

Two thresholds are reported for every run, both fitted on validation:
  eer     -- the academic convention (APCER == BPCER)
  bpcer1  -- the production-realistic point: reject at most 1% of genuine users

Usage::

    python -m src.evaluate --config configs/protocol_p1.yaml \\
        --checkpoint models/checkpoints/p1_both_seed1337.pt
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from src import metrics as M
from src.data.dataset import make_dataset, make_loader
from src.models.spectralive import build_model
from src.utils import (
    add_override_argument,
    append_result_row,
    get_device,
    get_logger,
    load_config,
    resolve_path,
    set_seed,
    write_json,
)

LOGGER = get_logger()


# --------------------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------------------
@dataclass
class Predictions:
    """Everything downstream code needs, kept together so nothing is recomputed."""

    scores: np.ndarray  # P(attack)
    labels: np.ndarray  # 1 = attack, 0 = live
    attack_types: np.ndarray
    families: np.ndarray
    sources: np.ndarray
    groups: np.ndarray
    identities: np.ndarray
    aux_probs: np.ndarray | None = None
    gates: np.ndarray | None = None
    paths: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.scores)

    def to_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            k: v
            for k, v in self.__dict__.items()
            if v is not None
        }
        np.savez_compressed(path, **payload)


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Predictions:
    """Run the model over a loader, returning scores and all metadata."""
    model.eval()
    chunks: dict[str, list] = {
        k: []
        for k in (
            "scores", "labels", "types", "families", "sources",
            "groups", "ids", "paths", "aux", "gate",
        )
    }

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        out = model(images)
        chunks["scores"].append(torch.sigmoid(out["logit"].float()).cpu().numpy())
        chunks["labels"].append(batch["label"].numpy().astype(int))
        chunks["types"] += list(batch["attack_type"])
        chunks["families"] += list(batch["attack_family"])
        chunks["sources"] += list(batch["source"])
        chunks["groups"] += list(batch["group"])
        chunks["ids"] += list(batch["identity_id"])
        chunks["paths"] += list(batch["path"])
        if out.get("aux_logits") is not None:
            chunks["aux"].append(torch.softmax(out["aux_logits"].float(), 1).cpu().numpy())
        if out.get("gate") is not None:
            chunks["gate"].append(out["gate"].float().cpu().numpy())

    return Predictions(
        scores=np.concatenate(chunks["scores"]),
        labels=np.concatenate(chunks["labels"]),
        attack_types=np.array(chunks["types"], dtype=object),
        families=np.array(chunks["families"], dtype=object),
        sources=np.array(chunks["sources"], dtype=object),
        groups=np.array(chunks["groups"], dtype=object),
        identities=np.array(chunks["ids"], dtype=object),
        paths=np.array(chunks["paths"], dtype=object),
        aux_probs=np.concatenate(chunks["aux"]) if chunks["aux"] else None,
        gates=np.concatenate(chunks["gate"]) if chunks["gate"] else None,
    )


# --------------------------------------------------------------------------------------
# Thresholds -- validation only
# --------------------------------------------------------------------------------------
def fit_thresholds(
    val: Predictions,
    criteria: Sequence[str] = ("eer", "bpcer1"),
    bpcer_target: float = 0.01,
) -> dict[str, float]:
    """Fit every reported operating point on VALIDATION predictions.

    Takes a ``Predictions`` bundle from the validation split by construction. The test
    bundle never reaches this function in any call path in this repository.
    """
    return {
        criterion: M.fit_threshold(
            val.scores, val.labels, criterion, bpcer_target=bpcer_target
        )
        for criterion in criteria
    }


def score_split(
    preds: Predictions,
    threshold: float,
    criterion: str,
    far_targets: Sequence[float] = (0.01, 0.001),
) -> M.PadMetrics:
    """Apply a frozen threshold. Cannot fit one -- see src/metrics.py."""
    return M.evaluate_scores(
        preds.scores,
        preds.labels,
        preds.attack_types,
        threshold=threshold,
        criterion=criterion,
        far_targets=far_targets,
    )


# --------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------
def load_checkpoint(
    path: Path, cfg: Mapping | None = None, device: torch.device | None = None
) -> tuple[torch.nn.Module, dict]:
    """Rebuild a model from a checkpoint's own stored config.

    Using the checkpoint's config rather than the caller's avoids the classic bug where
    a model is evaluated under different architecture flags than it was trained with.
    """
    device = device or get_device()
    payload = torch.load(path, map_location=device, weights_only=False)
    model_cfg = payload.get("config") or cfg
    if model_cfg is None:
        raise ValueError(f"Checkpoint {path} has no config and none was supplied.")
    model = build_model(model_cfg)
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), payload


def describe_run(cfg: Mapping) -> dict:
    """The columns that identify a run in every result CSV."""
    model_cfg = cfg.get("model", {})
    return {
        "protocol": cfg.get("protocol"),
        "arch": model_cfg.get("arch", "spectralive"),
        "variant": model_cfg.get("variant"),
        "fusion": model_cfg.get("fusion"),
        "seed": cfg.get("seed"),
        "cdc_theta": model_cfg.get("spatial", {}).get("cdc_theta"),
        "cdc_depth": model_cfg.get("spatial", {}).get("cdc_depth"),
        "freq_transform": model_cfg.get("frequency", {}).get("transform"),
        "drop_ll": model_cfg.get("frequency", {}).get("drop_ll"),
        "aux_lambda": cfg.get("loss", {}).get("aux_lambda"),
        "jpeg_aug_p": cfg.get("augment", {}).get("jpeg", {}).get("p"),
        "eval_jpeg_quality": cfg.get("data", {}).get("eval_jpeg_quality"),
    }


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------
def evaluate_checkpoint(
    cfg: dict,
    checkpoint: Path,
    results_csv: Path | None = None,
    tag: str = "",
    save_predictions: bool = True,
) -> list[dict]:
    """Evaluate one checkpoint and append one row per threshold criterion."""
    set_seed(int(cfg.get("seed", 1337)))
    device = get_device()
    protocol = cfg["protocol"]

    model, payload = load_checkpoint(checkpoint, cfg, device)

    val_loader = make_loader(cfg, make_dataset(cfg, "val", protocol=protocol))
    test_loader = make_loader(cfg, make_dataset(cfg, "test", protocol=protocol))

    val_preds = predict(model, val_loader, device)
    test_preds = predict(model, test_loader, device)

    eval_cfg = cfg.get("eval", {})
    thresholds = fit_thresholds(
        val_preds,
        criteria=eval_cfg.get("criteria", ("eer", "bpcer1")),
        bpcer_target=float(eval_cfg.get("bpcer_target", 0.01)),
    )
    LOGGER.info("thresholds fitted on VALIDATION: %s",
                {k: round(v, 4) for k, v in thresholds.items()})

    results_dir = resolve_path(cfg, "results_dir")
    results_csv = results_csv or results_dir / f"protocol_{protocol.split('_')[0].upper()}.csv"
    run = describe_run(cfg)
    rows: list[dict] = []

    for criterion, threshold in thresholds.items():
        test_metrics = score_split(
            test_preds,
            threshold,
            criterion,
            far_targets=eval_cfg.get("far_targets", (0.01, 0.001)),
        )
        val_metrics = score_split(val_preds, threshold, criterion)

        row = {
            **run,
            "tag": tag,
            "split": "test",
            **test_metrics.to_row(),
            "val_acer": val_metrics.acer * 100,
            "checkpoint": str(checkpoint),
            "best_val_acer_at_train": payload.get("val_acer"),
            "epoch": payload.get("epoch"),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        append_result_row(results_csv, row)
        rows.append(row)

        # Per-type APCER lives in its own file: one row per attack type, with counts,
        # so a reader can see which numbers are supported by enough data.
        for entry in test_metrics.per_type:
            append_result_row(
                results_dir / "per_type_apcer.csv",
                {**run, "tag": tag, "criterion": criterion, **entry},
            )

        LOGGER.info(
            "%s | %-6s thr=%.4f | ACER %.2f%% | APCER mean %.2f%% max %.2f%% (%s) | "
            "BPCER %.2f%% | AUC %.4f",
            protocol,
            criterion,
            threshold,
            test_metrics.acer * 100,
            test_metrics.apcer_mean * 100,
            test_metrics.apcer_max * 100,
            test_metrics.apcer_max_type,
            test_metrics.bpcer * 100,
            test_metrics.auc,
        )

    if save_predictions:
        stem = f"{protocol}_{run['variant']}_seed{run['seed']}{('_' + tag) if tag else ''}"
        test_preds.to_npz(results_dir / "predictions" / f"{stem}_test.npz")
        val_preds.to_npz(results_dir / "predictions" / f"{stem}_val.npz")
        write_json(
            {"thresholds": thresholds, "protocol": protocol, **run},
            results_dir / "predictions" / f"{stem}_thresholds.json",
        )

    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/protocol_p1.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--results-csv", default=None)
    parser.add_argument("--tag", default="")
    add_override_argument(parser)
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    evaluate_checkpoint(
        cfg,
        Path(args.checkpoint),
        Path(args.results_csv) if args.results_csv else None,
        tag=args.tag,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
