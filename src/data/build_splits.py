"""Identity- and video-disjoint split construction (spec sec 4).

Three hard rules. Violating any one silently inflates every number in the project.

  1. IDENTITY-DISJOINT. A person in train appears in no other split. Splits partition
     ``identity_id``, never rows.
  2. VIDEO-DISJOINT. All frames of one clip land in the same split; frames from one
     clip are near-duplicates. This follows from rule 1 *provided* each video belongs
     to exactly one identity, which ``validate_manifest_invariants`` asserts rather
     than assumes.
  3. THRESHOLD FITTED ON VALIDATION, NEVER TEST. Enforced structurally here: a
     protocol's validation filter must equal its *training* filter. You may not fit an
     operating point on the target domain. ``ProtocolSpec.__post_init__`` refuses to
     construct a protocol that breaks this.

Split ratio 60/20/20 by identity, stratified by source so every split contains both
corpora. Everything is seeded; split files are byte-identical across runs.

Split files are written to ``data/splits/{protocol}_{split}.json`` and carry both the
identity list and a positive row filter, e.g.::

    {"protocol": "p3_a", "split": "test", "seed": 1337,
     "identities": ["celeba_0001", ...],
     "filter": {"attack_family": ["none", "digital"]}}

Filters are always *allow-lists* so that src/data/dataset.py needs only an ``isin``.

Usage::

    python -m src.data.build_splits --config configs/base.yaml --protocol all
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from src.data.schema import LIVE_TYPE
from src.utils import add_override_argument, get_logger, load_config, resolve_path, write_json

LOGGER = get_logger()

SPLIT_NAMES = ("train", "val", "test")
DEFAULT_RATIOS = (0.6, 0.2, 0.2)


# --------------------------------------------------------------------------------------
# Protocol definitions
# --------------------------------------------------------------------------------------
@dataclass
class ProtocolSpec:
    """One experimental protocol: an identity pool plus a row filter per split."""

    name: str
    train_filter: dict = field(default_factory=dict)
    test_filter: dict = field(default_factory=dict)
    pool_filter: dict = field(default_factory=dict)
    notes: str = ""

    def __post_init__(self) -> None:
        # Rule 3, made structural: validation always carries the TRAIN-side filter.
        # There is no val_filter field to set incorrectly.
        self.val_filter = dict(self.train_filter)

    def filter_for(self, split: str) -> dict:
        return {
            "train": self.train_filter,
            "val": self.val_filter,
            "test": self.test_filter,
        }[split]


def protocol_specs(manifest: pd.DataFrame, protocol: str) -> list[ProtocolSpec]:
    """Expand a protocol name into concrete specs.

    ``'all'`` expands to P1, the four P3 runs, and one P2 run per attack type.
    """
    if protocol == "all":
        specs = protocol_specs(manifest, "p1") + protocol_specs(manifest, "p3")
        return specs + protocol_specs(manifest, "p2")

    if protocol == "p1":
        return [
            ProtocolSpec(
                name="p1",
                notes=(
                    "In-distribution. All attack types in every split. The easy "
                    "number; proves nothing about robustness."
                ),
            )
        ]

    if protocol in ("p3", "p3_a", "p3_b", "p3_c", "p3_d"):
        all_p3 = [
            ProtocolSpec(
                name="p3_a",
                train_filter={"attack_family": ["none", "physical"]},
                test_filter={"attack_family": ["none", "digital"]},
                notes=(
                    "Train physical, test digital. Spatial-only expected to collapse. "
                    "CONFOUND: with CelebA-Spoof + DFDC this is simultaneously a "
                    "cross-family and a cross-dataset test; report source-probe "
                    "accuracy alongside it."
                ),
            ),
            ProtocolSpec(
                name="p3_b",
                train_filter={"attack_family": ["none", "digital"]},
                test_filter={"attack_family": ["none", "physical"]},
                notes="Train digital, test physical. Frequency-only expected to collapse.",
            ),
            ProtocolSpec(
                name="p3_c",
                notes=(
                    "Train both families, test both. Identical in construction to P1; "
                    "kept as its own protocol so the P3 table is self-contained."
                ),
            ),
            ProtocolSpec(
                name="p3_d",
                train_filter={"attack_family": ["none", "physical"]},
                test_filter={"attack_family": ["none", "physical"]},
                pool_filter={"source": ["celeba_spoof"]},
                notes=(
                    "CONTROL: same family, same source, held-out identities. The gap "
                    "between P3-d and P3-a upper-bounds the combined family+source "
                    "effect, and P3-d confirms the model works when nothing shifts."
                ),
            ),
        ]
        if protocol == "p3":
            return all_p3
        return [s for s in all_p3 if s.name == protocol]

    if protocol == "p2" or protocol.startswith("p2_"):
        types = sorted(
            {
                str(t)
                for t in manifest.loc[manifest["label"] == 1, "attack_type"].unique()
            }
        )
        specs = []
        for attack_type in types:
            others = [t for t in types if t != attack_type]
            if not others:
                LOGGER.warning(
                    "P2 needs at least two attack types; skipping %s", attack_type
                )
                continue
            specs.append(
                ProtocolSpec(
                    name=f"p2_{attack_type}",
                    train_filter={"attack_type": [LIVE_TYPE] + others},
                    test_filter={"attack_type": [LIVE_TYPE, attack_type]},
                    notes=(
                        f"Leave-one-attack-type-out: {attack_type} is unseen in "
                        "training. Simulates the real deployment condition."
                    ),
                )
            )
        if protocol == "p2":
            return specs
        return [s for s in specs if s.name == protocol]

    raise ValueError(f"Unknown protocol {protocol!r}")


# --------------------------------------------------------------------------------------
# Invariants
# --------------------------------------------------------------------------------------
def validate_manifest_invariants(manifest: pd.DataFrame) -> None:
    """Assert the properties that make identity-partitioning sufficient.

    Video-disjointness is *derived* from identity-disjointness, but only if each video
    belongs to exactly one identity. Check it rather than assume it -- a mistake in
    ``identity_id`` derivation would otherwise silently leak clips across splits.
    """
    per_video = manifest.groupby("video_id")["identity_id"].nunique()
    bad = per_video[per_video > 1]
    if len(bad):
        raise ValueError(
            "Video-to-identity mapping is not unique for "
            f"{len(bad)} video(s), e.g. {list(bad.index[:5])}. Identity-based "
            "splitting cannot guarantee video-disjointness until this is fixed."
        )

    per_identity = manifest.groupby("identity_id")["source"].nunique()
    bad = per_identity[per_identity > 1]
    if len(bad):
        raise ValueError(
            f"{len(bad)} identity/identities span multiple sources, e.g. "
            f"{list(bad.index[:5])}. identity_id must be source-prefixed."
        )


def validate_splits(manifest: pd.DataFrame, splits: Mapping[str, dict]) -> dict:
    """Assert zero identity overlap and zero video overlap between splits.

    Returns a small report so callers can log what was checked.
    """
    identities = {name: set(spec["identities"]) for name, spec in splits.items()}
    videos = {
        name: set(
            manifest.loc[manifest["identity_id"].isin(ids), "video_id"].unique()
        )
        for name, ids in identities.items()
    }

    for a, b in combinations(sorted(identities), 2):
        shared_ids = identities[a] & identities[b]
        if shared_ids:
            raise AssertionError(
                f"IDENTITY LEAKAGE between {a} and {b}: {len(shared_ids)} shared, "
                f"e.g. {sorted(shared_ids)[:5]}"
            )
        shared_videos = videos[a] & videos[b]
        if shared_videos:
            raise AssertionError(
                f"VIDEO LEAKAGE between {a} and {b}: {len(shared_videos)} shared, "
                f"e.g. {sorted(shared_videos)[:5]}"
            )

    return {
        "n_identities": {k: len(v) for k, v in identities.items()},
        "n_videos": {k: len(v) for k, v in videos.items()},
    }


# --------------------------------------------------------------------------------------
# Construction
# --------------------------------------------------------------------------------------
def _apply_filter(frame: pd.DataFrame, spec_filter: Mapping[str, Sequence]) -> pd.DataFrame:
    for column, allowed in (spec_filter or {}).items():
        frame = frame[frame[column].isin(list(allowed))]
    return frame


def partition_identities(
    manifest: pd.DataFrame,
    seed: int,
    ratios: Sequence[float] = DEFAULT_RATIOS,
) -> dict[str, list[str]]:
    """Split identities 60/20/20, stratified by source, deterministically.

    Stratifying by source guarantees every split contains both corpora, which matters
    for the source probe and for protocols whose test filter selects one family.
    """
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"Split ratios must sum to 1, got {ratios}")

    out: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}
    pairs = manifest[["identity_id", "source"]].drop_duplicates()

    for source in sorted(pairs["source"].unique()):
        identities = sorted(pairs.loc[pairs["source"] == source, "identity_id"])
        # Seed per source so adding a corpus does not reshuffle the other's partition.
        rng = np.random.default_rng(
            seed + int(hashlib.sha256(source.encode()).hexdigest()[:8], 16)
        )
        order = rng.permutation(len(identities))
        shuffled = [identities[i] for i in order]

        n = len(shuffled)
        n_train = int(round(n * ratios[0]))
        n_val = int(round(n * ratios[1]))
        # Guarantee non-empty val/test whenever there are enough identities at all.
        if n >= 3:
            n_train = min(max(n_train, 1), n - 2)
            n_val = min(max(n_val, 1), n - n_train - 1)
        out["train"] += shuffled[:n_train]
        out["val"] += shuffled[n_train : n_train + n_val]
        out["test"] += shuffled[n_train + n_val :]

    return {name: sorted(ids) for name, ids in out.items()}


def build_protocol(
    manifest: pd.DataFrame,
    spec: ProtocolSpec,
    seed: int,
    ratios: Sequence[float] = DEFAULT_RATIOS,
    manifest_hash: str = "",
) -> dict[str, dict]:
    """Build the three split descriptors for one protocol."""
    pool = _apply_filter(manifest, spec.pool_filter)
    if len(pool) == 0:
        raise ValueError(f"Protocol {spec.name}: pool filter selected zero rows.")

    partition = partition_identities(pool, seed=seed, ratios=ratios)

    splits: dict[str, dict] = {}
    for split in SPLIT_NAMES:
        row_filter = spec.filter_for(split)
        rows = _apply_filter(
            pool[pool["identity_id"].isin(set(partition[split]))], row_filter
        )
        n_live = int((rows["label"] == 0).sum())
        n_attack = int((rows["label"] == 1).sum())
        if n_live == 0 or n_attack == 0:
            LOGGER.warning(
                "Protocol %s split %s has live=%d attack=%d -- evaluation will fail "
                "on this split. Check the manifest composition.",
                spec.name,
                split,
                n_live,
                n_attack,
            )
        splits[split] = {
            "protocol": spec.name,
            "split": split,
            "seed": int(seed),
            "ratios": list(ratios),
            "manifest_sha256": manifest_hash,
            "filter": dict(row_filter),
            "pool_filter": dict(spec.pool_filter),
            "notes": spec.notes,
            "n_identities": len(partition[split]),
            "n_rows": int(len(rows)),
            "n_live": n_live,
            "n_attack": n_attack,
            "attack_types": sorted(
                {str(t) for t in rows.loc[rows["label"] == 1, "attack_type"].unique()}
            ),
            "identities": partition[split],
        }

    validate_splits(pool, splits)
    return splits


def manifest_fingerprint(path: Path) -> str:
    """Short content hash, stored in every split file.

    Lets a later run detect that the manifest changed underneath a split and that the
    splits therefore need rebuilding.
    """
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return digest[:16]


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument(
        "--protocol",
        default="all",
        help="p1 | p2 | p3 | p2_<type> | p3_a..p3_d | all",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--ratios",
        type=float,
        nargs=3,
        default=list(DEFAULT_RATIOS),
        metavar=("TRAIN", "VAL", "TEST"),
    )
    add_override_argument(parser)
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 1337))

    manifest_path = resolve_path(cfg, "manifest")
    manifest = pd.read_csv(manifest_path)
    manifest["label"] = manifest["label"].astype(int)
    validate_manifest_invariants(manifest)

    fingerprint = manifest_fingerprint(manifest_path)
    splits_dir = resolve_path(cfg, "splits_dir")
    splits_dir.mkdir(parents=True, exist_ok=True)

    specs = protocol_specs(manifest, args.protocol)
    LOGGER.info(
        "Manifest %s (%d rows, sha256:%s) -> %d protocol(s)",
        manifest_path,
        len(manifest),
        fingerprint,
        len(specs),
    )

    for spec in specs:
        splits = build_protocol(
            manifest, spec, seed=seed, ratios=tuple(args.ratios), manifest_hash=fingerprint
        )
        for split, payload in splits.items():
            write_json(payload, splits_dir / f"{spec.name}_{split}.json")
        LOGGER.info(
            "%-28s train/val/test rows = %d/%d/%d | identities = %d/%d/%d",
            spec.name,
            splits["train"]["n_rows"],
            splits["val"]["n_rows"],
            splits["test"]["n_rows"],
            splits["train"]["n_identities"],
            splits["val"]["n_identities"],
            splits["test"]["n_identities"],
        )

    LOGGER.info("Wrote %d split files to %s", len(specs) * 3, splits_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
