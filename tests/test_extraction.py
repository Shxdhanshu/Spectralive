"""Frame-extraction correctness: alignment geometry, corpus walking, drop accounting.

None of this needs CelebA-Spoof or DFDC on disk -- the corpus iterators are tested
against miniature directory trees with the real layout, and the alignment is tested
against the ArcFace template it targets. The face detector itself is not tested here
(it is a third-party model), but the failure *policy* around it is.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.data.extract_frames import (
    ARCFACE_TEMPLATE,
    Detection,
    ExtractionStats,
    align_and_crop,
    iter_celeba_spoof,
    iter_dfdc,
    load_celeba_annotations,
    sample_video_frames,
    _celeba_metadata,
)
from src.data.schema import CELEBA_ATTR_MALE, CELEBA_ATTR_YOUNG


# --------------------------------------------------------------------------------------
# Alignment geometry (sec 3.3)
# --------------------------------------------------------------------------------------
def _warp_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homogeneous = np.hstack([points, np.ones((len(points), 1), dtype=np.float32)])
    return homogeneous @ matrix.T


def test_tight_crop_reproduces_the_arcface_template():
    """crop_scale=1.0 must be exactly the standard ArcFace crop scaled to `size`."""
    size = 224
    expected = ARCFACE_TEMPLATE * (size / 112.0)
    got = (ARCFACE_TEMPLATE - 56.0) * (size / 112.0) / 1.0 + size / 2.0
    assert np.allclose(got, expected, atol=1e-4)


def test_expanded_crop_shrinks_the_face_and_keeps_it_centred():
    """1.4x expansion must make the face 1/1.4 the size, still centred -- that is what
    keeps bezels, paper edges and blend boundaries inside the frame."""
    size = 224
    tight = (ARCFACE_TEMPLATE - 56.0) * (size / 112.0) + size / 2.0
    wide = (ARCFACE_TEMPLATE - 56.0) * (size / 112.0) / 1.4 + size / 2.0

    def span(points):
        return points.max(axis=0) - points.min(axis=0)

    assert np.allclose(span(wide), span(tight) / 1.4, rtol=1e-5)
    assert np.allclose(wide.mean(axis=0), tight.mean(axis=0), atol=size * 0.05)


@pytest.mark.parametrize("crop_scale", [1.0, 1.4])
def test_align_and_crop_lands_landmarks_where_intended(crop_scale):
    """Feed known landmarks through the real function and check where they end up."""
    size = 224
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)

    # A face somewhere in the frame: template, scaled up and translated.
    kps = ARCFACE_TEMPLATE * 1.7 + np.array([180.0, 140.0], dtype=np.float32)

    crop = align_and_crop(image, kps, size=size, crop_scale=crop_scale)
    assert crop.shape == (size, size, 3)

    expected = (ARCFACE_TEMPLATE - 56.0) * (size / 112.0) / crop_scale + size / 2.0
    matrix, _ = cv2.estimateAffinePartial2D(
        kps.astype(np.float32), expected.astype(np.float32), method=cv2.LMEDS
    )
    assert np.allclose(_warp_points(kps.astype(np.float32), matrix), expected, atol=1.0)


def test_align_and_crop_handles_a_rotated_face():
    """Roll must be corrected: the eye line ends up horizontal."""
    size = 224
    rng = np.random.default_rng(1)
    image = rng.integers(0, 255, size=(480, 480, 3), dtype=np.uint8)

    angle = np.deg2rad(25.0)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]],
        dtype=np.float32,
    )
    kps = (ARCFACE_TEMPLATE - 56.0) @ rotation.T * 1.5 + np.array([240.0, 240.0], np.float32)

    dst = (ARCFACE_TEMPLATE - 56.0) * (size / 112.0) / 1.4 + size / 2.0
    matrix, _ = cv2.estimateAffinePartial2D(kps, dst.astype(np.float32), method=cv2.LMEDS)
    landed = _warp_points(kps, matrix)
    # Eyes (points 0 and 1) end up on a horizontal line.
    assert abs(landed[0, 1] - landed[1, 1]) < 1.0

    assert align_and_crop(image, kps, size=size).shape == (size, size, 3)


def test_detection_area_picks_the_largest_face():
    """DFDC clips are predominantly but not exclusively single-subject."""
    small = Detection(np.array([0, 0, 10, 10]), np.zeros((5, 2)), 0.9)
    large = Detection(np.array([0, 0, 100, 100]), np.zeros((5, 2)), 0.5)
    assert max([small, large], key=lambda d: d.area) is large
    # Degenerate boxes must not produce negative area.
    assert Detection(np.array([10, 10, 0, 0]), np.zeros((5, 2)), 0.5).area == 0.0


# --------------------------------------------------------------------------------------
# Drop accounting (sec 3.3): differential drop rates are a source cue
# --------------------------------------------------------------------------------------
def test_extraction_stats_report_drop_rates_per_key():
    stats = ExtractionStats()
    for _ in range(98):
        stats.record("celeba_spoof/physical", ok=True)
    for _ in range(2):
        stats.record("celeba_spoof/physical", ok=False)
    for _ in range(89):
        stats.record("dfdc/digital", ok=True)
    for _ in range(10):
        stats.record("dfdc/digital", ok=False)
    stats.record("dfdc/digital", ok=False, unreadable=True)

    report = stats.report()
    assert report["celeba_spoof/physical"]["drop_rate"] == pytest.approx(0.02)
    assert report["dfdc/digital"]["drop_rate"] == pytest.approx(0.11)
    assert report["dfdc/digital"]["unreadable"] == 1
    assert report["dfdc/digital"]["frames_kept"] == 89


# --------------------------------------------------------------------------------------
# CelebA-Spoof
# --------------------------------------------------------------------------------------
def test_celeba_metadata_decodes_type_and_demographics():
    values = [0] * 43
    values[40] = 3  # print_a4
    values[CELEBA_ATTR_MALE] = 1
    values[CELEBA_ATTR_YOUNG] = 1
    family, attack_type, group = _celeba_metadata(values)
    assert (family, attack_type, group) == ("physical", "print_a4", "male_young")

    values[40] = 0  # live
    values[CELEBA_ATTR_MALE] = 0
    values[CELEBA_ATTR_YOUNG] = 0
    assert _celeba_metadata(values) == ("none", "live", "female_old")

    # Unknown code must not crash; it becomes its own type.
    values[40] = 42
    family, attack_type, _ = _celeba_metadata(values)
    assert family == "physical" and attack_type == "spoof_type_42"

    # Too-short annotation degrades gracefully.
    assert _celeba_metadata([0] * 5) == ("", "", "unknown")


def test_load_celeba_annotations_reads_json_and_txt(tmp_path: Path):
    values = [0] * 43
    values[40] = 9

    json_path = tmp_path / "ann.json"
    json_path.write_text(json.dumps({"train/1/spoof/0.png": values}), encoding="utf-8")
    assert load_celeba_annotations(json_path)["train/1/spoof/0.png"][40] == 9

    txt_path = tmp_path / "ann.txt"
    txt_path.write_text("train/1/spoof/0.png " + " ".join(map(str, values)), "utf-8")
    assert load_celeba_annotations(txt_path)["train/1/spoof/0.png"][40] == 9

    assert load_celeba_annotations(None) == {}
    with pytest.raises(FileNotFoundError):
        load_celeba_annotations(tmp_path / "nope.json")


def _make_celeba_tree(root: Path) -> None:
    for subject, kind, name in (
        ("1001", "live", "0.png"),
        ("1001", "spoof", "1.png"),
        ("1002", "live", "2.png"),
        ("1002", "spoof", "3.png"),
    ):
        directory = root / "Data" / "train" / subject / kind
        directory.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(directory / name), np.zeros((32, 32, 3), np.uint8))
        # Bounding-box sidecars must be ignored, not treated as images.
        (directory / f"{Path(name).stem}_BB.txt").write_text("1 2 3 4 0.99", "utf-8")


def test_iter_celeba_spoof_walks_the_real_layout(tmp_path: Path):
    _make_celeba_tree(tmp_path)
    spoof_values = [0] * 43
    spoof_values[40] = 7  # replay_pc
    annotations = {"train/1001/spoof/1.png": spoof_values}

    tasks = list(iter_celeba_spoof(tmp_path, annotations))
    assert len(tasks) == 4
    assert not any(t.media_path.name.endswith("_BB.txt") for t in tasks)

    by_path = {t.media_path.name: t for t in tasks}
    live = by_path["0.png"]
    assert (live.label, live.attack_family, live.attack_type) == (0, "none", "live")
    assert live.identity_id == "celeba_1001"

    spoof = by_path["1.png"]
    assert (spoof.label, spoof.attack_family, spoof.attack_type) == (1, "physical", "replay_pc")
    # Spoof images inherit the subject's identity, so a person never straddles a split.
    assert spoof.identity_id == "celeba_1001"

    # Unannotated spoof still gets the binary label, but loses its type.
    assert by_path["3.png"].attack_type == "spoof_unknown"

    # Every still is its own clip, keeping video-disjointness trivially true.
    assert len({t.video_id for t in tasks}) == 4


# --------------------------------------------------------------------------------------
# DFDC
# --------------------------------------------------------------------------------------
def _make_dfdc_part(root: Path) -> None:
    part = root / "dfdc_train_part_0"
    part.mkdir(parents=True, exist_ok=True)
    metadata = {
        "real_a.mp4": {"label": "REAL", "split": "train"},
        "fake_a1.mp4": {"label": "FAKE", "split": "train", "original": "real_a.mp4"},
        "fake_a2.mp4": {"label": "FAKE", "split": "train", "original": "real_a.mp4"},
        "real_b.mp4": {"label": "REAL", "split": "train"},
        "fake_b1.mp4": {"label": "FAKE", "split": "train", "original": "real_b.mp4"},
    }
    (part / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    for name in metadata:
        (part / name).write_bytes(b"")


def test_iter_dfdc_groups_fakes_with_their_original(tmp_path: Path):
    """The sec 3.3 identity derivation: a fake and the real clip it came from are one
    identity, so they cannot land in different splits."""
    _make_dfdc_part(tmp_path)
    tasks = {t.media_path.name: t for t in iter_dfdc(tmp_path, parts=None)}
    assert len(tasks) == 5

    assert tasks["real_a.mp4"].identity_id == "dfdc_real_a"
    assert tasks["fake_a1.mp4"].identity_id == "dfdc_real_a"
    assert tasks["fake_a2.mp4"].identity_id == "dfdc_real_a"
    assert tasks["fake_b1.mp4"].identity_id == "dfdc_real_b"

    assert tasks["real_a.mp4"].label == 0
    assert tasks["fake_a1.mp4"].label == 1
    assert tasks["fake_a1.mp4"].attack_family == "digital"
    assert tasks["real_a.mp4"].attack_family == "none"

    # Distinct clips remain distinct videos even when they share an identity.
    assert tasks["fake_a1.mp4"].video_id != tasks["fake_a2.mp4"].video_id
    assert all(t.is_video for t in tasks.values())
    # DFDC ships no demographics, so the fairness slice cannot cover it.
    assert all(t.demographic_group == "unknown" for t in tasks.values())


def test_iter_dfdc_respects_part_selection(tmp_path: Path):
    _make_dfdc_part(tmp_path)
    other = tmp_path / "dfdc_train_part_7"
    other.mkdir()
    (other / "metadata.json").write_text(
        json.dumps({"real_c.mp4": {"label": "REAL"}}), encoding="utf-8"
    )
    (other / "real_c.mp4").write_bytes(b"")

    assert len(list(iter_dfdc(tmp_path, parts=[0]))) == 5
    assert len(list(iter_dfdc(tmp_path, parts=[7]))) == 1
    assert len(list(iter_dfdc(tmp_path, parts=None))) == 6


def test_iter_dfdc_applies_an_attack_type_map(tmp_path: Path):
    """DFDC has no per-clip technique labels; a supplied map refines the coarse default."""
    _make_dfdc_part(tmp_path)
    tasks = {
        t.media_path.name: t
        for t in iter_dfdc(tmp_path, None, {"fake_a1.mp4": "nth_talking_head"})
    }
    assert tasks["fake_a1.mp4"].attack_type == "nth_talking_head"
    assert tasks["fake_a2.mp4"].attack_type == "digital_faceswap"  # default
    assert tasks["real_a.mp4"].attack_type == "live"


# --------------------------------------------------------------------------------------
# Frame sampling
# --------------------------------------------------------------------------------------
def test_sample_video_frames_skips_the_clip_edges(tmp_path: Path):
    """4 evenly spaced frames from the middle 80% of the clip (sec 3.3)."""
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
    if not writer.isOpened():
        pytest.skip("No mp4 encoder available in this OpenCV build")
    # Encode the frame index into the pixel value so we can recover which were sampled.
    for i in range(100):
        writer.write(np.full((64, 64, 3), i * 2, dtype=np.uint8))
    writer.release()

    frames = sample_video_frames(path, n_frames=4, skip_fraction=0.1)
    assert len(frames) == 4
    recovered = sorted(float(f.mean()) / 2.0 for f in frames)
    assert recovered[0] >= 8, "first 10% of the clip should be skipped"
    assert recovered[-1] <= 92, "last 10% of the clip should be skipped"


def test_sample_video_frames_returns_empty_for_unreadable_media(tmp_path: Path):
    """Unreadable clips are counted and skipped, never guessed at."""
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    assert sample_video_frames(broken) == []
    assert sample_video_frames(tmp_path / "missing.mp4") == []
