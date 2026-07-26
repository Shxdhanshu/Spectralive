"""Leakage assertions (spec sec 4). Run these at the start of every training run.

"Get this right or the entire project is worthless." Three hard rules:
  1. identity-disjoint splits,
  2. video-disjoint splits,
  3. threshold fitted on validation, never test.

The first two are asserted both on a synthetic fixture (so the test is self-contained)
and against whatever split files actually exist on disk (so a stale or hand-edited
split file is caught). The third is asserted structurally: a protocol whose validation
filter differs from its training filter cannot be constructed.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import pandas as pd
import pytest

from src.data.build_splits import (
    ProtocolSpec,
    build_protocol,
    partition_identities,
    protocol_specs,
    validate_manifest_invariants,
    validate_splits,
)
from src.data.dataset import apply_split
from src.data.schema import MANIFEST_COLUMNS

REPO_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------------------
# Fixture
# --------------------------------------------------------------------------------------
def make_manifest(n_identities: int = 12) -> pd.DataFrame:
    """A miniature two-source manifest with the real schema.

    Mirrors the real composition: live rows from BOTH sources, physical attacks only
    from celeba_spoof, digital attacks only from dfdc.
    """
    rows = []
    plan = [
        ("celeba_spoof", "celeba", "physical", ["print_a4", "replay_phone"]),
        ("dfdc", "dfdc", "digital", ["digital_faceswap", "digital_gan"]),
    ]
    for source, prefix, family, types in plan:
        for i in range(n_identities):
            identity = f"{prefix}_{i:03d}"
            clips = [("none", "live")] + [(family, t) for t in types]
            for clip_idx, (clip_family, attack_type) in enumerate(clips):
                video_id = f"{identity}_v{clip_idx}"
                for frame in range(4):
                    rows.append(
                        {
                            "path": f"{source}/{video_id}_f{frame}.png",
                            "source": source,
                            "identity_id": identity,
                            "video_id": video_id,
                            "label": 0 if clip_family == "none" else 1,
                            "attack_family": clip_family,
                            "attack_type": attack_type,
                            "demographic_group": "male_young"
                            if source == "celeba_spoof"
                            else "unknown",
                            "split": "",
                        }
                    )
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


@pytest.fixture(scope="module")
def manifest() -> pd.DataFrame:
    return make_manifest()


# --------------------------------------------------------------------------------------
# RULE 1 + 2: identity- and video-disjointness
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "protocol", ["p1", "p3_a", "p3_b", "p3_c", "p3_d", "p2_print_a4"]
)
def test_no_identity_or_video_overlap(manifest, protocol):
    spec = protocol_specs(manifest, protocol)[0]
    splits = build_protocol(manifest, spec, seed=1337)

    for a, b in combinations(("train", "val", "test"), 2):
        ids_a, ids_b = set(splits[a]["identities"]), set(splits[b]["identities"])
        assert not (ids_a & ids_b), f"identity leakage {a}<->{b} in {protocol}"

        videos_a = set(
            manifest.loc[manifest["identity_id"].isin(ids_a), "video_id"]
        )
        videos_b = set(
            manifest.loc[manifest["identity_id"].isin(ids_b), "video_id"]
        )
        assert not (videos_a & videos_b), f"video leakage {a}<->{b} in {protocol}"


def test_every_identity_is_used_exactly_once(manifest):
    spec = protocol_specs(manifest, "p1")[0]
    splits = build_protocol(manifest, spec, seed=1337)
    assigned = [i for s in splits.values() for i in s["identities"]]
    assert len(assigned) == len(set(assigned))
    assert set(assigned) == set(manifest["identity_id"])


def test_validate_splits_detects_injected_identity_leakage(manifest):
    """The guard must actually fire -- a check that cannot fail is not a check."""
    spec = protocol_specs(manifest, "p1")[0]
    splits = build_protocol(manifest, spec, seed=1337)
    splits["test"]["identities"].append(splits["train"]["identities"][0])

    with pytest.raises(AssertionError, match="IDENTITY LEAKAGE"):
        validate_splits(manifest, splits)


def test_validate_splits_detects_injected_video_leakage(manifest):
    """Two identities sharing a video: identity lists stay disjoint, but frames of one
    clip land in two splits. This is the failure identity-splitting alone cannot see."""
    leaky = manifest.copy()
    spec = protocol_specs(leaky, "p1")[0]
    splits = build_protocol(leaky, spec, seed=1337)

    train_id, test_id = splits["train"]["identities"][0], splits["test"]["identities"][0]
    shared_video = leaky.loc[leaky["identity_id"] == train_id, "video_id"].iloc[0]
    leaky.loc[leaky["identity_id"] == test_id, "video_id"] = shared_video

    with pytest.raises(AssertionError, match="VIDEO LEAKAGE"):
        validate_splits(leaky, splits)


def test_manifest_invariant_rejects_video_shared_across_identities(manifest):
    """Caught at build time, before any split file is written."""
    broken = manifest.copy()
    broken.loc[broken.index[0], "video_id"] = broken.loc[broken.index[-1], "video_id"]
    with pytest.raises(ValueError, match="not unique"):
        validate_manifest_invariants(broken)


def test_manifest_invariant_rejects_identity_spanning_sources(manifest):
    broken = manifest.copy()
    first = broken.loc[broken.index[0], "identity_id"]
    broken.loc[broken["identity_id"] == first, "source"] = ["celeba_spoof", "dfdc"] * (
        int((broken["identity_id"] == first).sum()) // 2
    )
    with pytest.raises(ValueError, match="multiple sources"):
        validate_manifest_invariants(broken)


# --------------------------------------------------------------------------------------
# RULE 3: the threshold cannot be fitted on the target domain
# --------------------------------------------------------------------------------------
def test_validation_filter_always_equals_training_filter(manifest):
    """Structural, not conventional: ProtocolSpec derives val_filter from
    train_filter and exposes no way to set it independently."""
    for spec in protocol_specs(manifest, "all"):
        assert spec.val_filter == spec.train_filter, spec.name
    assert not hasattr(ProtocolSpec, "val_filter") or "val_filter" not in {
        f for f in ProtocolSpec.__dataclass_fields__
    }


def test_p3_a_validation_is_in_domain_not_target_domain(manifest):
    """P3-a trains on physical and tests on digital; validation must stay physical,
    otherwise the operating point is tuned on the domain being measured."""
    spec = protocol_specs(manifest, "p3_a")[0]
    splits = build_protocol(manifest, spec, seed=1337)
    assert splits["val"]["filter"]["attack_family"] == ["none", "physical"]
    assert splits["test"]["filter"]["attack_family"] == ["none", "digital"]

    val_rows = apply_split(manifest, splits["val"])
    assert set(val_rows["attack_family"]) <= {"none", "physical"}
    assert "digital" not in set(val_rows["attack_family"])


# --------------------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------------------
def test_partition_is_byte_identical_across_runs(manifest):
    a = partition_identities(manifest, seed=1337)
    b = partition_identities(manifest, seed=1337)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_different_seed_gives_a_different_partition(manifest):
    a = partition_identities(manifest, seed=1337)
    b = partition_identities(manifest, seed=2024)
    assert a != b


def test_partition_ratios_and_source_stratification(manifest):
    partition = partition_identities(manifest, seed=1337, ratios=(0.6, 0.2, 0.2))
    total = sum(len(v) for v in partition.values())
    assert total == manifest["identity_id"].nunique()
    assert len(partition["train"]) / total == pytest.approx(0.6, abs=0.1)

    # Every split must contain both corpora, or the source probe and the P3 filters
    # would silently operate on one source only.
    for split, identities in partition.items():
        prefixes = {i.split("_")[0] for i in identities}
        assert prefixes == {"celeba", "dfdc"}, f"{split} is not source-stratified"


# --------------------------------------------------------------------------------------
# Protocol semantics
# --------------------------------------------------------------------------------------
def test_p2_holds_the_target_type_out_of_training(manifest):
    spec = protocol_specs(manifest, "p2_print_a4")[0]
    splits = build_protocol(manifest, spec, seed=1337)

    train_rows = apply_split(manifest, splits["train"])
    test_rows = apply_split(manifest, splits["test"])

    assert "print_a4" not in set(train_rows["attack_type"])
    assert set(test_rows.loc[test_rows["label"] == 1, "attack_type"]) == {"print_a4"}
    assert (test_rows["label"] == 0).sum() > 0, "test needs bona-fide samples too"


def test_p2_expands_to_one_protocol_per_attack_type(manifest):
    names = {s.name for s in protocol_specs(manifest, "p2")}
    assert names == {
        f"p2_{t}"
        for t in ("print_a4", "replay_phone", "digital_faceswap", "digital_gan")
    }


def test_p3_d_control_is_same_family_same_source(manifest):
    spec = protocol_specs(manifest, "p3_d")[0]
    splits = build_protocol(manifest, spec, seed=1337)
    for split in ("train", "val", "test"):
        rows = apply_split(manifest, splits[split])
        assert set(rows["source"]) == {"celeba_spoof"}
        assert set(rows["attack_family"]) <= {"none", "physical"}


def test_p3_c_matches_p1(manifest):
    """P3-c is P1 by construction; the README says so, and this pins it."""
    p1 = build_protocol(manifest, protocol_specs(manifest, "p1")[0], seed=1337)
    p3c = build_protocol(manifest, protocol_specs(manifest, "p3_c")[0], seed=1337)
    for split in ("train", "val", "test"):
        assert p1[split]["identities"] == p3c[split]["identities"]


def test_every_split_has_both_classes(manifest):
    for spec in protocol_specs(manifest, "all"):
        splits = build_protocol(manifest, spec, seed=1337)
        for split, payload in splits.items():
            assert payload["n_live"] > 0, f"{spec.name}/{split} has no live samples"
            assert payload["n_attack"] > 0, f"{spec.name}/{split} has no attacks"


# --------------------------------------------------------------------------------------
# --subset must sample identities, not rows
# --------------------------------------------------------------------------------------
def test_subset_fraction_samples_identities_not_rows(manifest):
    spec = protocol_specs(manifest, "p1")[0]
    splits = build_protocol(manifest, spec, seed=1337)

    full = apply_split(manifest, splits["train"], subset_fraction=1.0)
    subset = apply_split(manifest, splits["train"], subset_fraction=0.5, seed=1337)

    assert 0 < len(subset) < len(full)
    assert set(subset["identity_id"]) < set(full["identity_id"])
    # Whole identities, never partial ones: every kept identity keeps all its rows.
    for identity, group in subset.groupby("identity_id"):
        assert len(group) == int((full["identity_id"] == identity).sum())


# --------------------------------------------------------------------------------------
# Whatever is actually on disk
# --------------------------------------------------------------------------------------
def _disk_cases() -> list[tuple[Path, Path]]:
    cases = []
    for manifest_name, splits_name in (
        ("manifest.csv", "splits"),
        ("manifest_synth.csv", "splits_synth"),
    ):
        manifest_path = REPO_ROOT / "data" / manifest_name
        splits_dir = REPO_ROOT / "data" / splits_name
        if manifest_path.exists() and splits_dir.exists() and any(splits_dir.glob("*.json")):
            cases.append((manifest_path, splits_dir))
    return cases


@pytest.mark.parametrize("manifest_path,splits_dir", _disk_cases())
def test_split_files_on_disk_are_leakage_free(manifest_path, splits_dir):
    """Catches a stale or hand-edited split file that the fixture tests would miss."""
    frame = pd.read_csv(manifest_path)
    by_protocol: dict[str, dict] = {}
    for path in sorted(splits_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        by_protocol.setdefault(payload["protocol"], {})[payload["split"]] = payload

    assert by_protocol, f"no split files found in {splits_dir}"
    for protocol, splits in by_protocol.items():
        assert set(splits) == {"train", "val", "test"}, f"{protocol} is incomplete"
        validate_splits(frame, splits)
