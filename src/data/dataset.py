"""Torch Dataset and DataLoader construction.

The dataset reads cached PNG crops listed in the manifest, restricted to the identity
list and row filter of a split file. It applies exactly one transform pipeline, chosen
by split name and nothing else (see src/data/transforms.py, Rule 2).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.data.schema import AUX_CLASS_INDEX, MANIFEST_COLUMNS
from src.data.transforms import build_transforms
from src.utils import get_logger, read_json, resolve_path, seed_worker

LOGGER = get_logger()


def spectralive_worker_init(worker_id: int) -> None:
    """Seed torch/numpy/random *and* the albumentations pipeline for this worker.

    albumentations >= 2.0 keeps a private RNG per Compose that ignores the global
    seeds, so re-seeding it per worker is the only way to get both reproducibility and
    independent augmentation streams across workers.
    """
    seed_worker(worker_id)
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "reseed"):
        info.dataset.reseed(info.dataset.seed + worker_id + 1)


# --------------------------------------------------------------------------------------
# Manifest / split loading
# --------------------------------------------------------------------------------------
def load_manifest(cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Read and validate data/manifest.csv."""
    path = resolve_path(cfg, "manifest")
    if not path.exists():
        raise FileNotFoundError(
            f"Manifest not found at {path}. Run src/data/extract_frames.py first "
            "(or src/data/make_synthetic.py for a pipeline smoke test)."
        )
    df = pd.read_csv(path)
    missing = set(MANIFEST_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    df["label"] = df["label"].astype(int)
    for col in ("identity_id", "video_id", "attack_family", "attack_type", "source"):
        df[col] = df[col].astype(str)
    return df


def split_file_path(splits_dir: Path, protocol: str, split: str) -> Path:
    return Path(splits_dir) / f"{protocol}_{split}.json"


def load_split(cfg: Mapping[str, Any], protocol: str, split: str) -> dict:
    """Load one split descriptor: identity list + row filter."""
    path = split_file_path(resolve_path(cfg, "splits_dir"), protocol, split)
    if not path.exists():
        raise FileNotFoundError(
            f"Split file not found: {path}. Run src/data/build_splits.py "
            f"--protocol {protocol} first."
        )
    return read_json(path)


def apply_split(
    manifest: pd.DataFrame,
    split_spec: Mapping[str, Any],
    subset_fraction: float = 1.0,
    seed: int = 1337,
) -> pd.DataFrame:
    """Select the manifest rows belonging to a split.

    Two independent restrictions, both required:
      1. ``identity_id`` must be in the split's identity list (this is what makes
         splits identity- and, transitively, video-disjoint);
      2. the row must satisfy the split's ``filter`` (attack family / source), which is
         what makes P2 and P3 cross-condition protocols possible.

    ``subset_fraction`` < 1 samples a fraction of *identities*, never of rows, so the
    leakage guarantees survive the --subset fast-iteration path.
    """
    identities = list(split_spec["identities"])
    if subset_fraction < 1.0:
        rng = np.random.default_rng(seed)
        keep = max(1, int(round(len(identities) * subset_fraction)))
        identities = sorted(rng.choice(sorted(identities), size=keep, replace=False))

    df = manifest[manifest["identity_id"].isin(set(identities))]

    for column, allowed in (split_spec.get("filter") or {}).items():
        if column not in df.columns:
            raise ValueError(f"Split filter references unknown column {column!r}")
        df = df[df[column].isin(list(allowed))]

    return df.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------
class SpectraliveDataset(Dataset):
    """Cached face crops for one split.

    Each item is a dict::

        {
          "image": FloatTensor (3, S, S)   normalised, augmented if split == 'train'
          "label": FloatTensor ()          1.0 = attack, 0.0 = live
          "aux_label": LongTensor ()       0 live, 1 physical, 2 digital
          "attack_type": str               'live' for bona-fide rows
          "attack_family": str
          "source": str
          "group": str                     demographic slice label
          "identity_id": str
          "index": int                     row index, for the failure gallery
        }
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        crops_root: Path,
        split: str,
        image_size: int = 224,
        augment_cfg: Mapping[str, Any] | None = None,
        eval_jpeg_quality: int | None = None,
        seed: int = 1337,
    ) -> None:
        if len(frame) == 0:
            raise ValueError(f"Empty dataset for split {split!r}.")
        self.frame = frame.reset_index(drop=True)
        self.crops_root = Path(crops_root)
        self.split = split
        self.seed = int(seed)
        # Kept so subset() can rebuild an identically-configured view.
        self.image_size = int(image_size)
        self.augment_cfg = augment_cfg
        self.eval_jpeg_quality = eval_jpeg_quality
        # One pipeline, selected by split name only. No label is in scope here.
        self.transform = build_transforms(
            split=split,
            image_size=image_size,
            augment_cfg=augment_cfg,
            eval_jpeg_quality=eval_jpeg_quality,
            seed=self.seed,
        )

    def reseed(self, seed: int) -> None:
        """Re-seed the augmentation RNG (used per DataLoader worker).

        Without this every worker would replay the *same* augmentation stream, so a
        4-worker loader would see each augmentation four times per epoch instead of
        four independent draws.
        """
        self.seed = int(seed)
        self.transform.set_random_seed(self.seed)

    def subset(self, mask) -> "SpectraliveDataset":
        """An identically-configured dataset over a subset of rows.

        Used by the source probe to isolate bona-fide images (see source_probe.py).
        """
        return SpectraliveDataset(
            frame=self.frame[mask].reset_index(drop=True),
            crops_root=self.crops_root,
            split=self.split,
            image_size=self.image_size,
            augment_cfg=self.augment_cfg,
            eval_jpeg_quality=self.eval_jpeg_quality,
            seed=self.seed,
        )

    def __len__(self) -> int:
        return len(self.frame)

    def _read_image(self, rel_path: str) -> np.ndarray:
        path = self.crops_root / rel_path
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read cached crop: {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def __getitem__(self, index: int) -> dict:
        row = self.frame.iloc[index]
        image = self._read_image(row["path"])
        image = self.transform(image=image)["image"]
        return {
            "image": image,
            "label": torch.tensor(float(row["label"]), dtype=torch.float32),
            "aux_label": torch.tensor(
                AUX_CLASS_INDEX[row["attack_family"]], dtype=torch.long
            ),
            "attack_type": str(row["attack_type"]),
            "attack_family": str(row["attack_family"]),
            "source": str(row["source"]),
            "group": str(row.get("demographic_group", "unknown")),
            "identity_id": str(row["identity_id"]),
            "path": str(row["path"]),
            "index": int(index),
        }

    # ----------------------------------------------------------------------------------
    @property
    def labels(self) -> np.ndarray:
        return self.frame["label"].to_numpy(dtype=int)

    def class_counts(self) -> dict[int, int]:
        values, counts = np.unique(self.labels, return_counts=True)
        return {int(v): int(c) for v, c in zip(values, counts)}

    def pos_weight(self) -> float:
        """``n_attack / n_live`` for BCEWithLogitsLoss (sec 6.4)."""
        counts = self.class_counts()
        n_live, n_attack = counts.get(0, 0), counts.get(1, 0)
        if n_live == 0:
            raise ValueError("Cannot compute pos_weight without bona-fide samples.")
        return n_attack / n_live

    def describe(self) -> dict:
        return {
            "split": self.split,
            "n_rows": len(self.frame),
            "n_identities": int(self.frame["identity_id"].nunique()),
            "n_videos": int(self.frame["video_id"].nunique()),
            "class_counts": self.class_counts(),
            "by_family": self.frame["attack_family"].value_counts().to_dict(),
            "by_source": self.frame["source"].value_counts().to_dict(),
            "by_attack_type": self.frame["attack_type"].value_counts().to_dict(),
        }


# --------------------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------------------
def build_sampler(dataset: SpectraliveDataset, generator: torch.Generator):
    """Class-balanced sampler: attacks vastly outnumber live samples (sec 3.4)."""
    labels = dataset.labels
    counts = np.bincount(labels, minlength=2).astype(float)
    counts[counts == 0] = 1.0
    weights = (1.0 / counts)[labels]
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(dataset),
        replacement=True,
        generator=generator,
    )


def make_dataset(
    cfg: Mapping[str, Any],
    split: str,
    protocol: str | None = None,
    manifest: pd.DataFrame | None = None,
) -> SpectraliveDataset:
    protocol = protocol or cfg["protocol"]
    manifest = load_manifest(cfg) if manifest is None else manifest
    spec = load_split(cfg, protocol, split)
    data_cfg = cfg.get("data", {})
    frame = apply_split(
        manifest,
        spec,
        subset_fraction=float(data_cfg.get("subset_fraction", 1.0)),
        seed=int(cfg.get("seed", 1337)),
    )
    if len(frame) == 0:
        raise ValueError(
            f"Split {protocol}/{split} selected zero rows. Check the split filter "
            f"{spec.get('filter')} against the manifest contents."
        )
    return SpectraliveDataset(
        frame=frame,
        crops_root=resolve_path(cfg, "crops_root"),
        split=split,
        image_size=int(data_cfg.get("image_size", 224)),
        augment_cfg=cfg.get("augment"),
        # Evaluation-time JPEG degradation applies to val/test only, never to train.
        eval_jpeg_quality=(
            None if split == "train" else data_cfg.get("eval_jpeg_quality")
        ),
        seed=int(cfg.get("seed", 1337)),
    )


def make_loader(
    cfg: Mapping[str, Any],
    dataset: SpectraliveDataset,
    shuffle: bool | None = None,
) -> DataLoader:
    data_cfg = cfg.get("data", {})
    is_train = dataset.split == "train"
    generator = torch.Generator()
    generator.manual_seed(int(cfg.get("seed", 1337)))

    sampler = None
    if is_train and bool(data_cfg.get("balanced_sampler", True)):
        sampler = build_sampler(dataset, generator)

    if shuffle is None:
        shuffle = is_train and sampler is None

    return DataLoader(
        dataset,
        batch_size=int(data_cfg.get("batch_size", 64)),
        shuffle=shuffle,
        sampler=sampler,
        num_workers=int(data_cfg.get("num_workers", 4)),
        pin_memory=torch.cuda.is_available(),
        drop_last=is_train and len(dataset) > int(data_cfg.get("batch_size", 64)),
        worker_init_fn=spectralive_worker_init,
        generator=generator,
        persistent_workers=int(data_cfg.get("num_workers", 4)) > 0,
    )


def make_loaders(
    cfg: Mapping[str, Any],
    splits: Sequence[str] = ("train", "val", "test"),
    protocol: str | None = None,
) -> dict[str, DataLoader]:
    """Build every loader for a protocol and log the composition of each split."""
    manifest = load_manifest(cfg)
    loaders: dict[str, DataLoader] = {}
    for split in splits:
        dataset = make_dataset(cfg, split, protocol=protocol, manifest=manifest)
        LOGGER.info("split %-5s | %s", split, dataset.describe())
        loaders[split] = make_loader(cfg, dataset)
    return loaders


def iter_rows(loader: DataLoader) -> Iterable[dict]:
    """Convenience for evaluation loops that need metadata alongside tensors."""
    for batch in loader:
        yield batch
