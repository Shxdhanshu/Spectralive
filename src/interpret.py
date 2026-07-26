"""Interpretability outputs (spec sec 9) -- what makes the project discussable.

Five artifacts, all written under ``results/figures/``:

  1. GRAD-CAM on the spatial branch, for correctly-classified physical attacks. Expect
     activation on screen bezels, paper edges and glare regions -- i.e. on the border
     context that the 1.4x crop deliberately keeps.
  2. SUBBAND ENERGY per DWT band, grouped by class. If digital attacks show
     systematically different high-frequency energy, this single figure explains the
     whole architecture.
  3. SCORE DISTRIBUTIONS overlaid for live / physical / digital, showing where the
     decision boundary sits and which family is harder.
  4. FAILURE GALLERY: the 20 highest-confidence wrong predictions in each direction.
     Look at them, then write what you find in the README -- "where does it fail?" is
     asked in every interview and a specific answer beats a vague one.
  5. ROC / DET curves and confusion matrices.

It also produces the two sliced result tables that are deliverables in their own right:
``results/fairness.csv`` (sec 7.5) and the robustness curve behind
``results/figures/robustness_curve.png`` (sec 7.6).

Usage::

    python -m src.interpret --config configs/protocol_p1.yaml \\
        --checkpoint models/checkpoints/p1_both_seed1337.pt --all
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")  # headless: these run on Colab/Kaggle and in CI

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src import metrics as M
from src.data.dataset import make_dataset, make_loader
from src.data.transforms import denormalize
from src.evaluate import Predictions, describe_run, fit_thresholds, load_checkpoint, predict
from src.utils import add_override_argument, append_result_row, get_device, get_logger, load_config, resolve_path, set_seed

LOGGER = get_logger()

FAMILY_COLOURS = {"none": "#2c7fb8", "physical": "#e6550d", "digital": "#31a354"}
FAMILY_LABELS = {"none": "live", "physical": "physical attack", "digital": "digital attack"}


# --------------------------------------------------------------------------------------
# 1. Grad-CAM
# --------------------------------------------------------------------------------------
class GradCAM:
    """Grad-CAM via forward/backward hooks on a chosen convolutional layer.

    Implemented directly rather than pulled from a library: it is 30 lines, it keeps
    the dependency list short, and the mechanism is worth being able to explain.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inputs, output) -> None:
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_in, grad_out) -> None:
        self.gradients = grad_out[0].detach()

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __call__(self, images: torch.Tensor) -> np.ndarray:
        """Return (B, H, W) maps in [0, 1] for the attack logit."""
        self.model.zero_grad(set_to_none=True)
        outputs = self.model(images)
        outputs["logit"].sum().backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks captured nothing -- wrong target layer?")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1))
        cam = torch.nn.functional.interpolate(
            cam.unsqueeze(1), size=images.shape[-2:], mode="bilinear", align_corners=False
        ).squeeze(1)

        flat = cam.flatten(1)
        lo = flat.min(dim=1).values[:, None, None]
        hi = flat.max(dim=1).values[:, None, None]
        return ((cam - lo) / (hi - lo + 1e-8)).cpu().numpy()


def overlay_heatmap(image_chw: torch.Tensor, cam: np.ndarray) -> np.ndarray:
    """Blend a CAM over a denormalised image, returning RGB uint8."""
    rgb = (denormalize(image_chw).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb, 0.6, heat, 0.4, 0.0)


def save_gradcam_examples(
    model: torch.nn.Module,
    dataset,
    device: torch.device,
    out_dir: Path,
    threshold: float,
    n_examples: int = 20,
    family: str = "physical",
) -> int:
    """Save overlays for correctly-classified attacks of one family."""
    try:
        target_layer = model.gradcam_target
    except RuntimeError as exc:
        LOGGER.warning("Skipping Grad-CAM: %s", exc)
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    candidates = dataset.frame.index[dataset.frame["attack_family"] == family].tolist()
    if not candidates:
        LOGGER.warning("No %s samples available for Grad-CAM", family)
        return 0

    saved = 0
    with GradCAM(model, target_layer) as cam_fn:
        for index in candidates:
            if saved >= n_examples:
                break
            item = dataset[int(index)]
            images = item["image"].unsqueeze(0).to(device)

            with torch.no_grad():
                score = torch.sigmoid(model(images)["logit"]).item()
            if score < threshold:  # only correctly-classified attacks
                continue

            cam = cam_fn(images)[0]
            overlay = overlay_heatmap(item["image"], cam)
            name = f"{saved:02d}_{item['attack_type']}_score{score:.3f}.png"
            cv2.imwrite(str(out_dir / name), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            saved += 1

    LOGGER.info("Grad-CAM: %d overlays -> %s", saved, out_dir)
    return saved


# --------------------------------------------------------------------------------------
# 2. Subband energy
# --------------------------------------------------------------------------------------
@torch.no_grad()
def subband_energy_by_class(
    model: torch.nn.Module, loader, device: torch.device, max_batches: int = 30
) -> pd.DataFrame:
    """Mean DWT subband energy per sample, tagged with its attack family."""
    branch = getattr(model, "frequency", None)
    if branch is None or getattr(branch, "transform", None) != "dwt":
        LOGGER.warning("Skipping subband energy: model has no DWT frequency branch")
        return pd.DataFrame()

    rows: list[dict] = []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        energies = branch.subband_energy(batch["image"].to(device))
        for j, family in enumerate(batch["attack_family"]):
            rows.append(
                {"attack_family": family, **{k: float(v[j]) for k, v in energies.items()}}
            )
    return pd.DataFrame(rows)


def plot_subband_energy(frame: pd.DataFrame, out_path: Path) -> None:
    """The one figure that explains the architecture."""
    if frame.empty:
        return
    bands = [c for c in frame.columns if c != "attack_family"]
    families = [f for f in ("none", "physical", "digital") if f in set(frame["attack_family"])]

    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.8 / max(len(families), 1)
    positions = np.arange(len(bands))

    for i, family in enumerate(families):
        subset = frame[frame["attack_family"] == family]
        means = [subset[b].mean() for b in bands]
        errors = [subset[b].std() / max(np.sqrt(len(subset)), 1) for b in bands]
        ax.bar(
            positions + i * width,
            means,
            width,
            yerr=errors,
            capsize=2,
            label=FAMILY_LABELS.get(family, family),
            color=FAMILY_COLOURS.get(family),
        )

    ax.set_xticks(positions + width * (len(families) - 1) / 2)
    ax.set_xticklabels(bands, rotation=45, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("mean subband energy (log scale)")
    ax.set_title(
        "DWT subband energy by class\n"
        "LL bands are discarded by the model; the detail bands are what it reads"
    )
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    LOGGER.info("subband energy -> %s", out_path)


# --------------------------------------------------------------------------------------
# 3. Score distributions
# --------------------------------------------------------------------------------------
def plot_score_distributions(preds: Predictions, thresholds: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.linspace(0, 1, 51)
    for family in ("none", "physical", "digital"):
        mask = preds.families == family
        if not mask.any():
            continue
        ax.hist(
            preds.scores[mask],
            bins=bins,
            alpha=0.55,
            density=True,
            label=f"{FAMILY_LABELS[family]} (n={int(mask.sum())})",
            color=FAMILY_COLOURS[family],
        )
    for name, value in thresholds.items():
        ax.axvline(value, linestyle="--", linewidth=1.2, color="k")
        ax.text(value, ax.get_ylim()[1] * 0.92, f" {name}", rotation=90, fontsize=8)

    ax.set_xlabel("P(attack)")
    ax.set_ylabel("density")
    ax.set_title("Score distribution by class, with validation-fitted thresholds")
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# 4. Failure gallery
# --------------------------------------------------------------------------------------
def save_failure_gallery(
    preds: Predictions, crops_root: Path, out_dir: Path, threshold: float, n: int = 20
) -> dict:
    """The 20 most confident errors in each direction, plus a summary table."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, list[dict]] = {}

    directions = {
        # Attacks accepted as live: the security failure.
        "attack_accepted_as_live": (preds.labels == 1) & (preds.scores < threshold),
        # Live users rejected: the usability failure.
        "live_rejected_as_attack": (preds.labels == 0) & (preds.scores >= threshold),
    }

    for name, mask in directions.items():
        indices = np.flatnonzero(mask)
        if indices.size == 0:
            summary[name] = []
            continue
        # Most confident errors first: furthest from the threshold on the wrong side.
        confidence = np.abs(preds.scores[indices] - threshold)
        indices = indices[np.argsort(-confidence)][:n]

        folder = out_dir / name
        folder.mkdir(parents=True, exist_ok=True)
        entries = []
        for rank, index in enumerate(indices):
            entry = {
                "rank": rank,
                "score": round(float(preds.scores[index]), 4),
                "attack_type": str(preds.attack_types[index]),
                "attack_family": str(preds.families[index]),
                "source": str(preds.sources[index]),
                "identity_id": str(preds.identities[index]),
            }
            if preds.paths is not None:
                rel = str(preds.paths[index])
                entry["path"] = rel
                image = cv2.imread(str(Path(crops_root) / rel), cv2.IMREAD_COLOR)
                if image is not None:
                    cv2.imwrite(
                        str(folder / f"{rank:02d}_{entry['attack_type']}_{entry['score']:.3f}.png"),
                        image,
                    )
            entries.append(entry)
        summary[name] = entries
        LOGGER.info("failure gallery: %d %s -> %s", len(entries), name, folder)

    return summary


# --------------------------------------------------------------------------------------
# 5. Curves and confusion
# --------------------------------------------------------------------------------------
def plot_roc_det(preds: Predictions, out_dir: Path, tag: str = "") -> None:
    fpr, tpr = M.roc_points(preds.scores, preds.labels)
    auc = M.evaluate_scores(
        preds.scores, preds.labels, preds.attack_types, threshold=0.5
    ).auc

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("BPCER (live falsely rejected)")
    ax.set_ylabel("attack detection rate")
    ax.set_title(f"ROC {tag}".strip())
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"roc{('_' + tag) if tag else ''}.png", dpi=150)
    plt.close(fig)

    bpcer, apcer = M.det_points(preds.scores, preds.labels)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(bpcer * 100, apcer * 100)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("BPCER (%)")
    ax.set_ylabel("APCER (%)")
    ax.set_title(f"DET {tag}".strip())
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"det{('_' + tag) if tag else ''}.png", dpi=150)
    plt.close(fig)


def plot_confusion(preds: Predictions, threshold: float, out_path: Path) -> None:
    counts = M.confusion_counts(preds.scores, preds.labels, threshold)
    matrix = np.array(
        [
            [counts["live_accepted"], counts["live_rejected"]],
            [counts["attack_accepted_as_live"], counts["attack_detected"]],
        ]
    )
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], ["predicted live", "predicted attack"])
    ax.set_yticks([0, 1], ["actually live", "actually attack"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i, j]:,}", ha="center", va="center", fontsize=13)
    ax.set_title(f"Confusion at threshold {threshold:.3f}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_gate_by_family(preds: Predictions, out_path: Path) -> None:
    """Gated fusion only: which branch drives which attack family (sec 6.3)."""
    if preds.gates is None:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    data, labels = [], []
    for family in ("none", "physical", "digital"):
        mask = preds.families == family
        if mask.any():
            data.append(preds.gates[mask])
            labels.append(FAMILY_LABELS[family])
    ax.boxplot(data, tick_labels=labels, showfliers=False)
    ax.axhline(0.5, linestyle="--", color="k", linewidth=0.8)
    ax.set_ylabel("mean gate g\n(1 = spatial branch, 0 = frequency branch)")
    ax.set_title("Which branch drives the decision, by attack family")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Fairness slice (sec 7.5) -- a deliverable, not decoration
# --------------------------------------------------------------------------------------
def fairness_table(preds: Predictions, threshold: float, run: dict, out_csv: Path) -> dict:
    """Per-group APCER/BPCER plus max inter-group spread, with sample counts.

    IMPORTANT SCOPE NOTE, which belongs verbatim in the README: neither CelebA-Spoof
    nor DFDC ships ethnicity annotations. What is sliced here is whatever the manifest
    genuinely carries -- CelebA-derived gender and age brackets -- and DFDC rows are
    'unknown'. This is a real fairness result over a narrower axis, not a proxy for an
    ethnicity breakdown, and it must not be presented as one.
    """
    rows, summary = M.evaluate_by_group(
        preds.scores, preds.labels, preds.attack_types, preds.groups, threshold
    )
    for row in rows:
        append_result_row(out_csv, {**run, **row, "threshold": round(threshold, 6)})
    append_result_row(out_csv, {**run, "group": "__SPREAD__", **summary})

    LOGGER.info("fairness: %d group(s), ACER spread %.2f pp", summary["n_groups"],
                summary["acer_spread_pp"] if summary["acer_spread_pp"] == summary["acer_spread_pp"] else float("nan"))
    for row in rows:
        LOGGER.info(
            "  %-14s n=%-6d APCER %6.2f%%  BPCER %6.2f%%%s",
            row["group"], row["n_total"], row["apcer"], row["bpcer"],
            "  [underpowered]" if row["underpowered"] else "",
        )
    return summary


# --------------------------------------------------------------------------------------
# Robustness curve (sec 7.6)
# --------------------------------------------------------------------------------------
def plot_robustness_curve(results_csv: Path, out_path: Path) -> None:
    """ACER vs JPEG quality, one line per compression-augmentation setting.

    The gap between the two lines IS the value of the sec 5.2 augmentation, made
    visible. Rows come from evaluation runs with ``data.eval_jpeg_quality`` set.
    """
    if not Path(results_csv).exists():
        LOGGER.warning("No robustness rows at %s", results_csv)
        return
    frame = pd.read_csv(results_csv)
    frame = frame[frame["eval_jpeg_quality"].notna()]
    if frame.empty:
        LOGGER.warning("No rows with eval_jpeg_quality in %s", results_csv)
        return

    fig, ax = plt.subplots(figsize=(7, 4.8))
    for jpeg_p, group in frame.groupby("jpeg_aug_p"):
        curve = group.groupby("eval_jpeg_quality")["acer"].mean().sort_index()
        label = (
            "with compression augmentation"
            if float(jpeg_p) > 0
            else "without compression augmentation"
        )
        ax.plot(curve.index, curve.values, marker="o", label=label)

    ax.invert_xaxis()
    ax.set_xlabel("JPEG quality of the test images")
    ax.set_ylabel("ACER (%)")
    ax.set_title("Robustness to real-world image degradation (sec 7.6)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    LOGGER.info("robustness curve -> %s", out_path)


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------
def run_all(cfg: dict, checkpoint: Path, n_examples: int = 20) -> dict:
    set_seed(int(cfg.get("seed", 1337)))
    device = get_device()
    protocol = cfg["protocol"]
    figures_dir = resolve_path(cfg, "figures_dir")
    results_dir = resolve_path(cfg, "results_dir")
    figures_dir.mkdir(parents=True, exist_ok=True)

    model, _ = load_checkpoint(checkpoint, cfg, device)
    val_ds = make_dataset(cfg, "val", protocol=protocol)
    test_ds = make_dataset(cfg, "test", protocol=protocol)
    val_loader = make_loader(cfg, val_ds)
    test_loader = make_loader(cfg, test_ds)

    val_preds = predict(model, val_loader, device)
    test_preds = predict(model, test_loader, device)
    thresholds = fit_thresholds(val_preds)  # validation only, as everywhere else
    primary = thresholds["eer"]
    run = describe_run(cfg)

    plot_score_distributions(test_preds, thresholds, figures_dir / f"scores_{protocol}.png")
    plot_roc_det(test_preds, figures_dir, tag=protocol)
    plot_confusion(test_preds, primary, figures_dir / f"confusion_{protocol}.png")
    plot_gate_by_family(test_preds, figures_dir / f"gate_{protocol}.png")

    energy = subband_energy_by_class(model, test_loader, device)
    if not energy.empty:
        energy.to_csv(results_dir / f"subband_energy_{protocol}.csv", index=False)
        plot_subband_energy(energy, figures_dir / f"subband_energy_{protocol}.png")

    save_gradcam_examples(
        model, test_ds, device, figures_dir / "gradcam" / protocol, primary, n_examples
    )
    gallery = save_failure_gallery(
        test_preds,
        resolve_path(cfg, "crops_root"),
        figures_dir / "failures" / protocol,
        primary,
        n_examples,
    )
    fairness = fairness_table(test_preds, primary, run, results_dir / "fairness.csv")

    return {"thresholds": thresholds, "fairness": fairness, "failures": gallery}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/protocol_p1.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--n-examples", type=int, default=20)
    parser.add_argument(
        "--robustness-from",
        default=None,
        help="CSV of evaluation rows with eval_jpeg_quality set (sec 7.6).",
    )
    add_override_argument(parser)
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)

    if args.robustness_from:
        plot_robustness_curve(
            Path(args.robustness_from),
            resolve_path(cfg, "figures_dir") / "robustness_curve.png",
        )
        if not args.all:
            return 0

    if not args.checkpoint:
        parser.error("--checkpoint is required unless only --robustness-from is used")
    run_all(cfg, Path(args.checkpoint), n_examples=args.n_examples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
