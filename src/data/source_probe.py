"""Dataset-shortcut probe (spec sec 3.2, mitigation 3) -- STAGE 2b GATE.

THE PROBLEM THIS EXISTS TO DETECT
---------------------------------
Merging two unrelated corpora creates a failure mode more dangerous than anything in
sec 12. CelebA-Spoof is celebrity stills; DFDC is actor video. If every physical attack
comes from one source and every digital attack from the other, a model can score
near-perfectly by learning "CelebA-looking => physical, DFDC-looking => digital". It
learns nothing about spoofing, and the P3 table becomes meaningless while looking
excellent.

WHAT THIS SCRIPT DOES
---------------------
Trains a small classifier to predict *which dataset* an image came from, using exactly
the same preprocessing as the real model, on identity-disjoint splits with balanced
sampling so chance is 50%.

  probe accuracy near 100%  -> the shortcut is available; every headline result is
                               suspect; tighten normalisation before proceeding
  probe accuracy near 50%   -> sources are indistinguishable after preprocessing; the
                               family explanation for P3 is the more plausible one

RUN THIS BEFORE ANY HEADLINE EXPERIMENT, and report the number either way -- including
when it is bad. It is a rigour signal that almost no comparable project has.

Note on the word "accuracy": it is banned from src/metrics.py because the PAD classes
are heavily imbalanced and accuracy would mislead. Here the task is a *balanced*
two-class source-identification probe with a meaningful 50% chance level, and the spec
asks for accuracy by name. Balanced accuracy and AUC are both reported.

Usage::

    python -m src.data.source_probe --config configs/protocol_p1.yaml --epochs 3
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.data.dataset import make_dataset, spectralive_worker_init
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

# Interpretation bands, stated up front so the verdict is not chosen after seeing the
# number.
SHORTCUT_THRESHOLD = 0.95
CLEAN_THRESHOLD = 0.60


class SourceLabelDataset(Dataset):
    """Wraps a SpectraliveDataset, relabelling each sample with its source index."""

    def __init__(self, base) -> None:
        self.base = base
        self.sources = sorted(base.frame["source"].unique())
        if len(self.sources) < 2:
            raise ValueError(
                f"Source probe needs >= 2 sources, found {self.sources}. "
                "With one corpus there is no shortcut to detect."
            )
        self.index = {name: i for i, name in enumerate(self.sources)}
        self.labels = np.array(
            [self.index[s] for s in base.frame["source"]], dtype=np.int64
        )
        # Forwarded so spectralive_worker_init can reseed the augmentation RNG.
        self.seed = base.seed

    def reseed(self, seed: int) -> None:
        self.base.reseed(seed)
        self.seed = seed

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.base[i]["image"], torch.tensor(self.labels[i], dtype=torch.long)


def _loader(dataset: SourceLabelDataset, cfg: dict, train: bool) -> DataLoader:
    data_cfg = cfg.get("data", {})
    generator = torch.Generator()
    generator.manual_seed(int(cfg.get("seed", 1337)))

    sampler = None
    if train:
        # Balanced sampling, so 50% is genuinely chance and the number is readable.
        counts = np.bincount(dataset.labels).astype(float)
        counts[counts == 0] = 1.0
        weights = (1.0 / counts)[dataset.labels]
        sampler = WeightedRandomSampler(
            torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(dataset),
            replacement=True,
            generator=generator,
        )

    return DataLoader(
        dataset,
        batch_size=int(data_cfg.get("batch_size", 64)),
        sampler=sampler,
        shuffle=False,
        num_workers=int(data_cfg.get("num_workers", 4)),
        worker_init_fn=spectralive_worker_init,
        generator=generator,
        persistent_workers=int(data_cfg.get("num_workers", 4)) > 0,
    )


def build_probe(n_classes: int, pretrained: bool = True) -> nn.Module:
    """A small MobileNetV3-Small classifier -- deliberately modest.

    A probe that is too weak would under-report the shortcut. MobileNetV3-Small is the
    same capacity class as the model under study, so if the probe cannot separate the
    sources, the real model most likely cannot exploit them either.
    """
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    try:
        net = mobilenet_v3_small(weights=weights)
    except Exception as exc:
        LOGGER.warning("Probe falling back to random init (%s)", exc)
        net = mobilenet_v3_small(weights=None)
    net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, n_classes)
    return net


@torch.no_grad()
def evaluate_probe(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    logits_all, labels_all = [], []
    for images, labels in loader:
        logits = model(images.to(device))
        logits_all.append(logits.cpu())
        labels_all.append(labels)
    logits = torch.cat(logits_all)
    labels = torch.cat(labels_all).numpy()
    probs = torch.softmax(logits, dim=1).numpy()
    return probs.argmax(1), labels, probs


def _probe_once(
    cfg: dict, train_base, test_base, epochs: int, lr: float, label: str
) -> dict:
    """Train and score one probe over a given pair of datasets."""
    device = get_device()
    train_ds = SourceLabelDataset(train_base)
    test_ds = SourceLabelDataset(test_base)
    LOGGER.info(
        "probe [%s] | sources=%s | train=%d test=%d",
        label,
        train_ds.sources,
        len(train_ds),
        len(test_ds),
    )

    model = build_probe(len(train_ds.sources)).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    train_loader = _loader(train_ds, cfg, train=True)
    test_loader = _loader(test_ds, cfg, train=False)

    for epoch in range(epochs):
        model.train()
        running = 0.0
        for step, (images, labels) in enumerate(train_loader, 1):
            images, labels = images.to(device), labels.to(device)
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimiser.step()
            running += loss.item()
        LOGGER.info("  [%s] epoch %d/%d loss %.4f", label, epoch + 1, epochs, running / step)

    preds, labels, probs = evaluate_probe(model, test_loader, device)
    return {
        "sources": train_ds.sources,
        "n_train": len(train_ds),
        "n_test": len(test_ds),
        "balanced_accuracy": round(float(balanced_accuracy_score(labels, preds)), 4),
        "plain_accuracy": round(float((preds == labels).mean()), 4),
        "auc": (
            round(float(roc_auc_score(labels, probs[:, 1])), 4)
            if len(train_ds.sources) == 2
            else float("nan")
        ),
        "chance_level": round(1.0 / len(train_ds.sources), 4),
    }


def run_probe(cfg: dict, epochs: int = 3, lr: float = 3e-4) -> dict:
    """Run BOTH probes and judge on the bona-fide-only one.

    WHY TWO PROBES. The spec asks for a classifier that predicts which dataset an image
    came from. Run naively over all images that question is partly self-answering: with
    the build set, physical attacks exist only in CelebA-Spoof and digital attacks only
    in DFDC, so a probe can identify the source from the *attack artifact* rather than
    from anything about the capture pipeline. That number is a legitimate upper bound
    but it does not tell you whether normalisation is adequate.

    The bona-fide-only probe does. Live images exist in both corpora and carry no attack
    artifact, so whatever separates them is exactly the residual capture-pipeline
    signature -- detector, crop, resize, encoder -- that sec 3.2 mitigation 2 is trying
    to erase. That is the number the verdict is based on, and the one to quote next to
    the P3 table.

    Both are reported, always, including when they are bad.
    """
    set_seed(int(cfg.get("seed", 1337)))
    protocol = cfg.get("protocol", "p1")

    train_base = make_dataset(cfg, "train", protocol=protocol)
    test_base = make_dataset(cfg, "test", protocol=protocol)

    all_images = _probe_once(cfg, train_base, test_base, epochs, lr, "all images")

    live_train = train_base.subset(train_base.frame["label"] == 0)
    live_test = test_base.subset(test_base.frame["label"] == 0)
    bona_fide = _probe_once(cfg, live_train, live_test, epochs, lr, "bona fide only")

    balanced = bona_fide["balanced_accuracy"]
    train_ds_sources = bona_fide["sources"]

    if balanced >= SHORTCUT_THRESHOLD:
        verdict = "SHORTCUT AVAILABLE"
        message = (
            "The sources are trivially separable after preprocessing. Headline results "
            "(especially P3) are largely uninterpretable: fix normalisation -- identical "
            "detector, crop, resize and PNG re-encode for every image -- and re-run."
        )
    elif balanced <= CLEAN_THRESHOLD:
        verdict = "NEAR CHANCE"
        message = (
            "Sources are close to indistinguishable after preprocessing, so the source "
            "explanation for any cross-family gap is weak and the family explanation is "
            "the more plausible one."
        )
    else:
        verdict = "PARTIAL SEPARABILITY"
        message = (
            "Some source signal survives preprocessing. The P3 gap cannot be attributed "
            "to attack family alone; report this number beside the P3 table and lean on "
            "the P3-d control when interpreting it."
        )

    result = {
        "protocol": protocol,
        "seed": int(cfg.get("seed", 1337)),
        "epochs": epochs,
        "sources": train_ds_sources,
        "chance_level": bona_fide["chance_level"],
        # The headline number: bona-fide only, isolating the capture pipeline.
        "balanced_accuracy": balanced,
        "plain_accuracy": bona_fide["plain_accuracy"],
        "auc": bona_fide["auc"],
        "n_train": bona_fide["n_train"],
        "n_test": bona_fide["n_test"],
        # The contaminated upper bound, reported for completeness.
        "balanced_accuracy_all_images": all_images["balanced_accuracy"],
        "auc_all_images": all_images["auc"],
        "n_train_all_images": all_images["n_train"],
        "n_test_all_images": all_images["n_test"],
        "verdict": verdict,
        "interpretation": message,
    }

    chance = 100.0 * bona_fide["chance_level"]
    LOGGER.info("=" * 78)
    LOGGER.info(
        "SOURCE PROBE (bona fide only): balanced accuracy %.1f%% (chance %.0f%%) -> %s",
        balanced * 100,
        chance,
        verdict,
    )
    LOGGER.info(
        "  all images incl. attacks:   %.1f%%  -- upper bound only; attack families are "
        "source-exclusive in the build set, so this probe can win by recognising the "
        "attack rather than the corpus.",
        all_images["balanced_accuracy"] * 100,
    )
    LOGGER.info(message)
    LOGGER.info("=" * 78)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/protocol_p1.yaml")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-4)
    add_override_argument(parser)
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    result = run_probe(cfg, epochs=args.epochs, lr=args.lr)

    results_dir = resolve_path(cfg, "results_dir")
    write_json(result, results_dir / "source_probe.json")
    append_result_row(results_dir / "source_probe.csv", result)
    LOGGER.info("Wrote %s", results_dir / "source_probe.json")

    # Non-zero exit when the gate fails, so scripts/run_all_protocols.sh can stop.
    return 1 if result["verdict"] == "SHORTCUT AVAILABLE" else 0


if __name__ == "__main__":
    raise SystemExit(main())
