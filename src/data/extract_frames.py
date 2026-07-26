"""Video/image corpora -> aligned 224x224 face crops + unified manifest (spec sec 3.3).

Handles the two build-set corpora behind one identical pipeline:

  celeba_spoof  still images, physical attacks + live
  dfdc          10-second clips, digital attacks + live

WHY THE PIPELINE IS DELIBERATELY IDENTICAL ACROSS SOURCES (sec 3.2, mitigation 2)
--------------------------------------------------------------------------------
Same detector, same 5-point alignment, same 1.4x expansion, same 224x224 resize, same
lossless PNG re-encode -- regardless of origin. Any asymmetry here becomes a source cue
that the model can exploit instead of learning about spoofing, which is exactly what
src/data/source_probe.py is built to detect. Notably, CelebA-Spoof ships its own
bounding boxes and we deliberately DO NOT use them: running the same detector over both
corpora matters more than using the tighter provided box.

CROPPING (sec 3.3)
------------------
The crop is expanded 1.4x beyond the tight face box. Border regions carry the easiest
evidence in the dataset: screen bezels, paper edges, hands holding the spoof, and
background blur discontinuities at deepfake blend boundaries. Ablation A7 quantifies
what a tight crop throws away (``--crop-scale 1.0``).

FACE-DETECTION FAILURE POLICY (sec 3.3)
---------------------------------------
Frames with no detection are DROPPED. There is deliberately no centre-crop fallback: an
undetected face is usually a degenerate frame, and centre crops would inject a
systematically different image distribution. Multiple detections keep the largest face.
Drop rates are logged per source and per class to data/extraction_report.json, because
a differential drop rate (say 2% for CelebA-Spoof, 11% for DFDC) is itself a source cue
and a potential bias that belongs in the README.

CACHING (sec 5.3)
-----------------
Crops are written as PNG, never JPEG. JPEG caching would bake compression artifacts into
the data before augmentation, corrupting the frequency branch's training signal.

Usage::

    python -m src.data.extract_frames --source celeba_spoof --root /data/CelebA_Spoof
    python -m src.data.extract_frames --source dfdc --root /data/dfdc --parts 0 1 2 3
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data.schema import (
    CELEBA_ATTR_MALE,
    CELEBA_ATTR_YOUNG,
    CELEBA_SPOOF_TYPES,
    DFDC_DEFAULT_ATTACK_TYPE,
    MANIFEST_COLUMNS,
)
from src.utils import get_logger, set_seed, write_json

LOGGER = get_logger()

# ArcFace canonical 5-point template, defined on a 112x112 crop.
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],  # right eye
        [73.5318, 51.5014],  # left eye
        [56.0252, 71.7366],  # nose
        [41.5493, 92.3655],  # right mouth corner
        [70.7299, 92.2041],  # left mouth corner
    ],
    dtype=np.float32,
)


# --------------------------------------------------------------------------------------
# Face detection
# --------------------------------------------------------------------------------------
@dataclass
class Detection:
    bbox: np.ndarray  # (4,) x1 y1 x2 y2
    kps: np.ndarray  # (5, 2)
    score: float

    @property
    def area(self) -> float:
        return float(
            max(0.0, self.bbox[2] - self.bbox[0]) * max(0.0, self.bbox[3] - self.bbox[1])
        )


class FaceDetector:
    """RetinaFace/SCRFD via insightface (default), or MTCNN via facenet-pytorch.

    Both return 5-point landmarks, which is what the alignment needs. Whichever you
    pick, use the SAME one for every corpus in a given manifest.
    """

    def __init__(self, backend: str = "insightface", det_size: int = 640, gpu: int = -1):
        self.backend = backend
        if backend == "insightface":
            from insightface.app import FaceAnalysis

            self.app = FaceAnalysis(
                name="buffalo_l", allowed_modules=["detection"]
            )
            self.app.prepare(ctx_id=gpu, det_size=(det_size, det_size))
        elif backend == "mtcnn":
            import torch
            from facenet_pytorch import MTCNN

            device = "cuda" if gpu >= 0 and torch.cuda.is_available() else "cpu"
            self.mtcnn = MTCNN(keep_all=True, device=device)
        else:
            raise ValueError(
                f"Unknown detector backend {backend!r}. Use 'insightface' or 'mtcnn'. "
                "There is no non-detector fallback by design (sec 3.3)."
            )

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        if self.backend == "insightface":
            return [
                Detection(np.asarray(f.bbox), np.asarray(f.kps), float(f.det_score))
                for f in self.app.get(image_bgr)
            ]

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        boxes, probs, landmarks = self.mtcnn.detect(rgb, landmarks=True)
        if boxes is None:
            return []
        return [
            Detection(np.asarray(b), np.asarray(lm), float(p))
            for b, p, lm in zip(boxes, probs, landmarks)
            if p is not None
        ]

    def best(self, image_bgr: np.ndarray) -> Detection | None:
        """Largest detected face, or None. DFDC is mostly but not exclusively single-subject."""
        detections = self.detect(image_bgr)
        return max(detections, key=lambda d: d.area) if detections else None


# --------------------------------------------------------------------------------------
# Alignment
# --------------------------------------------------------------------------------------
def align_and_crop(
    image_bgr: np.ndarray,
    kps: np.ndarray,
    size: int = 224,
    crop_scale: float = 1.4,
) -> np.ndarray:
    """Similarity-align to the ArcFace template, with the field of view widened.

    The destination template is built as::

        dst = (TEMPLATE - 56) * (size / 112) / crop_scale + size / 2

    At ``crop_scale=1.0`` this is exactly the standard tight ArcFace crop scaled to
    ``size``. At 1.4 the face occupies 1/1.4 of that, leaving the border context the
    spec asks for. Ablation A7 compares the two directly.
    """
    dst = (ARCFACE_TEMPLATE - 56.0) * (size / 112.0) / float(crop_scale) + size / 2.0
    matrix, _ = cv2.estimateAffinePartial2D(
        kps.astype(np.float32), dst.astype(np.float32), method=cv2.LMEDS
    )
    if matrix is None:
        raise ValueError("Could not estimate the alignment transform.")
    return cv2.warpAffine(
        image_bgr, matrix, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )


# --------------------------------------------------------------------------------------
# Work items
# --------------------------------------------------------------------------------------
@dataclass
class Task:
    """One image or clip to extract crops from."""

    media_path: Path
    source: str
    identity_id: str
    video_id: str
    label: int
    attack_family: str
    attack_type: str
    demographic_group: str = "unknown"
    is_video: bool = False


@dataclass
class ExtractionStats:
    """Per-source, per-class drop accounting -- reported, never silently discarded."""

    attempted: Counter = field(default_factory=Counter)
    detected: Counter = field(default_factory=Counter)
    unreadable: Counter = field(default_factory=Counter)

    def record(self, key: str, *, ok: bool, unreadable: bool = False) -> None:
        self.attempted[key] += 1
        if unreadable:
            self.unreadable[key] += 1
        elif ok:
            self.detected[key] += 1

    def report(self) -> dict:
        out = {}
        for key, n in sorted(self.attempted.items()):
            kept = self.detected[key]
            out[key] = {
                "frames_attempted": n,
                "frames_kept": kept,
                "frames_dropped": n - kept,
                "drop_rate": round(1.0 - kept / n, 4) if n else 0.0,
                "unreadable": self.unreadable[key],
            }
        return out


# --------------------------------------------------------------------------------------
# CelebA-Spoof
# --------------------------------------------------------------------------------------
def load_celeba_annotations(path: Path | None) -> dict[str, list[int]]:
    """Load the 43-value-per-image CelebA-Spoof annotations, if provided.

    Accepts either a JSON mapping ``{relative/image/path: [43 ints]}`` or a whitespace
    delimited text file whose first field is the path and remaining fields the values.

    Without this file the extractor still works, but every spoof image gets the generic
    type ``spoof_unknown``: per-attack-type APCER (sec 7.1) and protocol P2 (sec 7.4)
    then cannot be computed on the physical side. The script says so loudly.
    """
    if path is None:
        return {}
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CelebA-Spoof annotation file not found: {path}")

    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {str(k): [int(v) for v in vals] for k, vals in raw.items()}

    table: dict[str, list[int]] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 2:
                continue
            table[parts[0]] = [int(float(v)) for v in parts[1:]]
    return table


def _celeba_metadata(values: Sequence[int]) -> tuple[str, str, str]:
    """(attack_family, attack_type, demographic_group) from a 43-value annotation.

    Indices 0-39 are the standard CelebA face attributes, 40 is the spoof type.
    VERIFY THIS AGAINST YOUR DOWNLOAD -- the layout is taken from the official repo
    documentation and the constants live in src/data/schema.py so they are easy to fix.
    """
    if len(values) <= 40:
        return "", "", "unknown"

    spoof_type = int(values[40])
    attack_type, family = CELEBA_SPOOF_TYPES.get(
        spoof_type, (f"spoof_type_{spoof_type}", "physical")
    )

    group = "unknown"
    if len(values) >= 40:
        male = int(values[CELEBA_ATTR_MALE]) > 0
        young = int(values[CELEBA_ATTR_YOUNG]) > 0
        group = f"{'male' if male else 'female'}_{'young' if young else 'old'}"
    return family, attack_type, group


def iter_celeba_spoof(
    root: Path, annotations: dict[str, list[int]]
) -> Iterator[Task]:
    """Walk ``Data/{train,test}/<subject>/{live,spoof}/*.png``.

    identity_id is the CelebA subject id, prefixed ``celeba_``. Spoof images of a
    subject inherit that subject's id, so a person never straddles a split.

    Each still is its own "video": one frame, one clip. That keeps the video-disjoint
    invariant trivially true for this corpus.
    """
    data_root = root / "Data" if (root / "Data").is_dir() else root
    subject_dirs = sorted(
        d for split in ("train", "test") for d in (data_root / split).glob("*") if d.is_dir()
    )
    if not subject_dirs:
        subject_dirs = sorted(d for d in data_root.glob("*") if d.is_dir())

    for subject_dir in subject_dirs:
        identity = f"celeba_{subject_dir.name}"
        for kind in ("live", "spoof"):
            for image_path in sorted((subject_dir / kind).glob("*")):
                if image_path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                    continue
                if image_path.stem.endswith("_BB"):
                    continue

                key = str(image_path.relative_to(data_root)).replace("\\", "/")
                values = annotations.get(key) or annotations.get(image_path.name) or []
                family, attack_type, group = _celeba_metadata(values)

                if kind == "live":
                    family, attack_type = "none", "live"
                elif not family:
                    # No annotation available: binary label survives, type does not.
                    family, attack_type = "physical", "spoof_unknown"

                yield Task(
                    media_path=image_path,
                    source="celeba_spoof",
                    identity_id=identity,
                    video_id=f"{identity}_{image_path.stem}",
                    label=0 if kind == "live" else 1,
                    attack_family=family,
                    attack_type=attack_type,
                    demographic_group=group,
                )


# --------------------------------------------------------------------------------------
# DFDC
# --------------------------------------------------------------------------------------
def iter_dfdc(
    root: Path,
    parts: Sequence[int] | None,
    attack_type_map: dict[str, str] | None = None,
) -> Iterator[Task]:
    """Walk ``dfdc_train_part_XX/metadata.json`` + clips.

    IDENTITY DERIVATION (sec 3.3): DFDC has no actor id field. Every fake clip names
    the real clip it was derived from via metadata's ``original`` mapping, so each fake
    is grouped with its original and that group is treated as one identity
    (``dfdc_<original_stem>``).

    This is a CONSERVATIVE APPROXIMATION, not ground truth: one actor appears across
    several originals, so real identity leakage across splits remains possible. It is
    stated in the README. Clustering DFDC real clips by ArcFace embedding and splitting
    on cluster id would be a genuine improvement.
    """
    attack_type_map = attack_type_map or {}
    part_dirs = sorted(d for d in root.glob("dfdc_train_part_*") if d.is_dir())
    if parts is not None:
        wanted = {int(p) for p in parts}
        part_dirs = [
            d for d in part_dirs if int(d.name.rsplit("_", 1)[-1]) in wanted
        ]
    if not part_dirs and (root / "metadata.json").exists():
        part_dirs = [root]

    for part_dir in part_dirs:
        metadata_path = part_dir / "metadata.json"
        if not metadata_path.exists():
            LOGGER.warning("No metadata.json in %s -- skipping", part_dir)
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        for filename, entry in sorted(metadata.items()):
            clip = part_dir / filename
            if not clip.exists():
                continue
            is_fake = str(entry.get("label", "")).upper() == "FAKE"
            original = entry.get("original") or filename
            identity = f"dfdc_{Path(original).stem}"

            yield Task(
                media_path=clip,
                source="dfdc",
                identity_id=identity,
                video_id=f"dfdc_{Path(filename).stem}",
                label=1 if is_fake else 0,
                attack_family="digital" if is_fake else "none",
                attack_type=(
                    attack_type_map.get(filename, DFDC_DEFAULT_ATTACK_TYPE)
                    if is_fake
                    else "live"
                ),
                demographic_group="unknown",  # DFDC ships no per-clip demographics
                is_video=True,
            )


# --------------------------------------------------------------------------------------
# Frame sampling
# --------------------------------------------------------------------------------------
def sample_video_frames(
    path: Path, n_frames: int = 4, skip_fraction: float = 0.1
) -> list[np.ndarray]:
    """``n_frames`` evenly spaced frames, skipping the first and last 10% of the clip."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return []
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            return []
        lo, hi = int(total * skip_fraction), int(total * (1.0 - skip_fraction))
        if hi <= lo:
            lo, hi = 0, max(total - 1, 1)
        indices = np.linspace(lo, max(hi - 1, lo), num=n_frames).astype(int)

        frames = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if ok and frame is not None:
                frames.append(frame)
        return frames
    finally:
        capture.release()


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------
def extract(
    tasks: Sequence[Task],
    detector: FaceDetector,
    crops_root: Path,
    image_size: int = 224,
    crop_scale: float = 1.4,
    frames_per_video: int = 4,
    max_per_attack_type: int | None = None,
    seed: int = 1337,
) -> tuple[pd.DataFrame, dict]:
    """Run detection + alignment over tasks, writing PNG crops and manifest rows."""
    set_seed(seed)
    crops_root.mkdir(parents=True, exist_ok=True)
    stats = ExtractionStats()
    rows: list[dict] = []
    kept_per_type: Counter = Counter()

    for task in tqdm(list(tasks), desc="extracting", unit="item"):
        key = f"{task.source}/{task.attack_family}"

        # Sample evenly across attack types rather than proportionally to raw
        # availability (sec 3.4), or per-type APCER for rare types becomes noise.
        if (
            max_per_attack_type is not None
            and kept_per_type[task.attack_type] >= max_per_attack_type
        ):
            continue

        if task.is_video:
            frames = sample_video_frames(task.media_path, frames_per_video)
        else:
            image = cv2.imread(str(task.media_path), cv2.IMREAD_COLOR)
            frames = [image] if image is not None else []

        if not frames:
            stats.record(key, ok=False, unreadable=True)
            continue

        for frame_index, frame in enumerate(frames):
            detection = detector.best(frame)
            if detection is None:
                # Dropped. No centre-crop fallback, by design.
                stats.record(key, ok=False)
                continue
            try:
                crop = align_and_crop(frame, detection.kps, image_size, crop_scale)
            except ValueError:
                stats.record(key, ok=False)
                continue

            rel = f"{task.source}/{task.identity_id}/{task.video_id}_f{frame_index}.png"
            dest = crops_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dest), crop)  # PNG, lossless (sec 5.3)

            stats.record(key, ok=True)
            kept_per_type[task.attack_type] += 1
            rows.append(
                {
                    "path": rel,
                    "source": task.source,
                    "identity_id": task.identity_id,
                    "video_id": task.video_id,
                    "label": task.label,
                    "attack_family": task.attack_family,
                    "attack_type": task.attack_type,
                    "demographic_group": task.demographic_group,
                    "split": "",
                }
            )

    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS), stats.report()


def merge_manifest(new_rows: pd.DataFrame, manifest_path: Path) -> pd.DataFrame:
    """Append to an existing manifest, replacing any rows from the same source."""
    if manifest_path.exists() and manifest_path.stat().st_size > 0:
        existing = pd.read_csv(manifest_path)
        sources = set(new_rows["source"].unique())
        existing = existing[~existing["source"].isin(sources)]
        combined = pd.concat([existing, new_rows], ignore_index=True)
    else:
        combined = new_rows
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(manifest_path, index=False)
    return combined


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", required=True, choices=["celeba_spoof", "dfdc"])
    parser.add_argument("--root", required=True, help="Corpus root directory")
    parser.add_argument("--crops-root", default="data/crops")
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--report", default="data/extraction_report.json")
    parser.add_argument("--detector", default="insightface", choices=["insightface", "mtcnn"])
    parser.add_argument("--gpu", type=int, default=-1, help="-1 = CPU")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument(
        "--crop-scale",
        type=float,
        default=1.4,
        help="1.4 keeps border evidence; 1.0 is the tight-crop arm of ablation A7.",
    )
    parser.add_argument("--frames-per-video", type=int, default=4)
    parser.add_argument("--parts", type=int, nargs="*", default=None, help="DFDC part indices")
    parser.add_argument("--celeba-annotations", default=None)
    parser.add_argument("--attack-type-map", default=None, help="JSON: clip -> technique")
    parser.add_argument("--max-per-attack-type", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Debug: cap task count")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args(argv)

    root = Path(args.root)
    if not root.exists():
        raise FileNotFoundError(f"Corpus root does not exist: {root}")

    if args.source == "celeba_spoof":
        annotations = load_celeba_annotations(
            Path(args.celeba_annotations) if args.celeba_annotations else None
        )
        if not annotations:
            LOGGER.warning(
                "No CelebA-Spoof annotations supplied. Spoof images will all get "
                "attack_type='spoof_unknown': per-type APCER and protocol P2 will not "
                "be computable on the physical side. Pass --celeba-annotations."
            )
        tasks = list(iter_celeba_spoof(root, annotations))
    else:
        type_map = (
            json.loads(Path(args.attack_type_map).read_text(encoding="utf-8"))
            if args.attack_type_map
            else None
        )
        if type_map is None:
            LOGGER.warning(
                "DFDC ships no per-clip manipulation-technique labels, so every fake "
                "clip gets attack_type='%s'. The P2 breakdown is therefore coarse on "
                "the digital side -- state this in the README.",
                DFDC_DEFAULT_ATTACK_TYPE,
            )
        tasks = list(iter_dfdc(root, args.parts, type_map))

    if args.limit:
        tasks = tasks[: args.limit]
    if not tasks:
        raise SystemExit(f"No tasks found under {root} for source {args.source}.")
    LOGGER.info("Found %d task(s) for %s", len(tasks), args.source)

    detector = FaceDetector(args.detector, gpu=args.gpu)
    rows, report = extract(
        tasks,
        detector=detector,
        crops_root=Path(args.crops_root),
        image_size=args.image_size,
        crop_scale=args.crop_scale,
        frames_per_video=args.frames_per_video,
        max_per_attack_type=args.max_per_attack_type,
        seed=args.seed,
    )
    if rows.empty:
        raise SystemExit("Extraction produced no crops -- check the detector and paths.")

    combined = merge_manifest(rows, Path(args.manifest))

    report_path = Path(args.report)
    full_report = {}
    if report_path.exists():
        try:
            full_report = json.loads(report_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            full_report = {}
    full_report[args.source] = {
        "detector": args.detector,
        "crop_scale": args.crop_scale,
        "image_size": args.image_size,
        "frames_per_video": args.frames_per_video,
        "n_tasks": len(tasks),
        "n_crops": int(len(rows)),
        "per_class": report,
    }
    write_json(full_report, report_path)

    LOGGER.info("Manifest now holds %d rows -> %s", len(combined), args.manifest)
    for key, entry in report.items():
        LOGGER.info(
            "  %-28s kept %6d / %6d  (drop rate %.2f%%)",
            key,
            entry["frames_kept"],
            entry["frames_attempted"],
            entry["drop_rate"] * 100,
        )
    LOGGER.info(
        "Differential drop rates across sources are themselves a source cue -- report "
        "them in the README (see %s).",
        report_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
