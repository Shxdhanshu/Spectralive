"""Synthetic smoke corpus -- PIPELINE VERIFICATION ONLY. NEVER FOR RESULTS.

=======================================================================================
THIS IS NOT TRAINING DATA. No number produced from this corpus belongs in the README,
in results/*.csv, or in any claim about detection performance. Its only job is to prove
that every stage of the pipeline executes end to end -- manifest, splits, leakage tests,
source probe, training loop, evaluation, ablations, interpretability, ONNX/INT8 export --
on a machine that has no dataset and no GPU.

The spec is explicit (sec 3.2c): "Do not skip the sec 3.1 datasets in favour of
self-generated data. Training must run entirely on published, human-collected
benchmarks." Real runs use CelebA-Spoof + DFDC via src/data/extract_frames.py.
=======================================================================================

What it fabricates, and why those choices:

* Two "sources" mirroring the real build set -- ``celeba_spoof`` carries live +
  physical rows, ``dfdc`` carries live + digital rows -- so protocols P3-a..d and the
  source probe have the same shape of data they will see for real.
* Live rows come from BOTH sources (sec 3.2, mitigation 1). If every live sample came
  from one corpus, "live" itself would become a source cue.
* Class signal is planted so a smoke run produces non-degenerate numbers rather than
  chance: physical attacks get moire banding and glare with suppressed fine texture
  (a spatial/texture cue); digital attacks get a periodic high-frequency checkerboard
  (a spectral cue). That is a caricature of the real phenomenon, not a model of it.
* ``--source-shortcut`` deliberately tints the two sources differently. Use it to
  confirm that src/data/source_probe.py actually *detects* a shortcut -- a gate that
  cannot fail is not a gate. Off by default.

Usage::

    python -m src.data.make_synthetic --n-identities 24 --out data/crops_synth \\
        --manifest data/manifest_synth.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pandas as pd

from src.data.schema import MANIFEST_COLUMNS
from src.utils import get_logger, set_seed

LOGGER = get_logger()

PHYSICAL_TYPES = ("print_a4", "replay_phone", "mask_3d")
DIGITAL_TYPES = ("digital_faceswap", "digital_gan")
GROUPS = ("male_young", "male_old", "female_young", "female_old")


# --------------------------------------------------------------------------------------
# Image synthesis
# --------------------------------------------------------------------------------------
def _base_face(rng: np.random.Generator, size: int) -> np.ndarray:
    """An identity-specific smooth blob field -- stands in for a face."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    image = np.zeros((size, size, 3), dtype=np.float32)
    skin = rng.uniform(0.45, 0.75, size=3)

    for channel in range(3):
        field = np.full((size, size), skin[channel], dtype=np.float32)
        for _ in range(4):
            cy, cx = rng.uniform(0.25, 0.75, size=2)
            radius = rng.uniform(0.10, 0.30)
            amplitude = rng.uniform(-0.18, 0.18)
            field += amplitude * np.exp(
                -(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * radius**2))
            )
        image[..., channel] = field

    # Vignette, so the 1.4x border region carries structure worth cropping (sec 3.3).
    vignette = 1.0 - 0.35 * (((yy - 0.5) ** 2 + (xx - 0.5) ** 2) ** 0.5)
    return image * vignette[..., None]


def _add_skin_microtexture(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Fine broadband noise -- the high-frequency detail a reproduction loses."""
    return image + rng.normal(0.0, 0.030, size=image.shape).astype(np.float32)


def _apply_physical_artifacts(
    image: np.ndarray, rng: np.random.Generator, attack_type: str
) -> np.ndarray:
    """Moire banding, glare and lost fine texture -- a TEXTURE cue (spatial branch)."""
    size = image.shape[0]
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

    # Reproduction destroys micro-detail.
    image = cv2.GaussianBlur(image, (0, 0), sigmaX=rng.uniform(0.8, 1.6))

    if attack_type in ("replay_phone", "print_a4"):
        freq = rng.uniform(0.06, 0.16)
        angle = rng.uniform(0, np.pi)
        phase = rng.uniform(0, 2 * np.pi)
        moire = 0.05 * np.sin(
            2 * np.pi * freq * (xx * np.cos(angle) + yy * np.sin(angle)) + phase
        )
        image = image + moire[..., None]

    if attack_type == "replay_phone":  # specular screen glare
        cy, cx = rng.uniform(0.2, 0.8, size=2) * size
        glare = 0.25 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * (size * 0.12) ** 2)))
        image = image + glare[..., None]

    if attack_type == "mask_3d":  # flat, low-contrast silicone
        image = (image - image.mean()) * 0.75 + image.mean()

    return image


def _apply_digital_artifacts(
    image: np.ndarray, rng: np.random.Generator, attack_type: str
) -> np.ndarray:
    """Periodic upsampling checkerboard and a blend seam -- a SPECTRAL cue.

    The checkerboard sits near Nyquist, exactly where the level-1 DWT detail bands
    look, and leaves no glare, paper grain or bezel for the spatial branch to find.
    """
    size = image.shape[0]
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

    period = 2 if attack_type == "digital_gan" else 4
    checker = 0.020 * np.sin(np.pi * xx / period * 2) * np.sin(np.pi * yy / period * 2)
    image = image + checker[..., None]

    # Blend boundary: a faint discontinuity around the swapped face region.
    cy, cx = size * 0.5, size * 0.5
    radius = size * rng.uniform(0.28, 0.34)
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    seam = 0.05 * np.exp(-((dist - radius) ** 2) / (2 * 2.0**2))
    image = image + seam[..., None]
    return image


def synth_image(
    size: int,
    seed: int,
    family: str,
    attack_type: str,
    source: str,
    source_shortcut: bool,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = _base_face(rng, size)

    if family == "none":
        image = _add_skin_microtexture(image, rng)
    elif family == "physical":
        image = _apply_physical_artifacts(image, rng, attack_type)
    else:
        image = _add_skin_microtexture(image, rng)
        image = _apply_digital_artifacts(image, rng, attack_type)

    if source_shortcut:
        # A deliberate, detectable source cue -- used to prove the probe can fail.
        tint = np.array([0.06, -0.03, -0.03] if source == "celeba_spoof" else [-0.03, -0.03, 0.06])
        image = image + tint[None, None, :].astype(np.float32)

    image = np.clip(image, 0.0, 1.0) * 255.0
    return image.astype(np.uint8)


# --------------------------------------------------------------------------------------
# Corpus construction
# --------------------------------------------------------------------------------------
def build_corpus(
    out_dir: Path,
    manifest_path: Path,
    n_identities: int = 40,
    frames_per_video: int = 4,
    image_size: int = 224,
    seed: int = 1337,
    source_shortcut: bool = False,
) -> pd.DataFrame:
    """Write PNG crops and a manifest with exactly the real schema."""
    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    counter = 0

    plan = [
        ("celeba_spoof", "physical", PHYSICAL_TYPES),
        ("dfdc", "digital", DIGITAL_TYPES),
    ]

    for source, family, attack_types in plan:
        for i in range(n_identities):
            identity = f"{'celeba' if source == 'celeba_spoof' else 'dfdc'}_{i:04d}"
            group = GROUPS[i % len(GROUPS)] if source == "celeba_spoof" else "unknown"

            # One live clip + one clip per attack type. Live is ~33% of rows, matching
            # the sec 3.4 target of 30-35%.
            clips: list[tuple[str, str, int]] = [("none", "live", 0)]
            clips += [(family, t, k + 1) for k, t in enumerate(attack_types)]

            for clip_family, attack_type, clip_idx in clips:
                video_id = f"{identity}_v{clip_idx}"
                for frame_idx in range(frames_per_video):
                    counter += 1
                    image = synth_image(
                        size=image_size,
                        seed=seed + counter,
                        family=clip_family,
                        attack_type=attack_type,
                        source=source,
                        source_shortcut=source_shortcut,
                    )
                    rel = f"{source}/{identity}/{video_id}_f{frame_idx}.png"
                    dest = out_dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    # PNG, never JPEG (sec 5.3).
                    cv2.imwrite(str(dest), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

                    rows.append(
                        {
                            "path": rel,
                            "source": source,
                            "identity_id": identity,
                            "video_id": video_id,
                            "label": 0 if clip_family == "none" else 1,
                            "attack_family": clip_family,
                            "attack_type": attack_type,
                            "demographic_group": group,
                            "split": "",
                        }
                    )

    frame = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(manifest_path, index=False)
    LOGGER.info(
        "SYNTHETIC corpus (SMOKE TEST ONLY): %d images, %d identities, %d videos -> %s",
        len(frame),
        frame["identity_id"].nunique(),
        frame["video_id"].nunique(),
        manifest_path,
    )
    LOGGER.warning(
        "These images are procedurally generated. Do NOT report any metric computed "
        "from them. Real runs use CelebA-Spoof + DFDC via extract_frames.py."
    )
    return frame


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="data/crops_synth")
    parser.add_argument("--manifest", default="data/manifest_synth.csv")
    parser.add_argument("--n-identities", type=int, default=40)
    parser.add_argument("--frames-per-video", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--source-shortcut",
        action="store_true",
        help="Inject a source-specific colour tint so source_probe.py should hit ~100%%. "
        "Use to verify the sec 3.2 gate can actually fail.",
    )
    args = parser.parse_args(argv)

    build_corpus(
        out_dir=Path(args.out),
        manifest_path=Path(args.manifest),
        n_identities=args.n_identities,
        frames_per_video=args.frames_per_video,
        image_size=args.image_size,
        seed=args.seed,
        source_shortcut=args.source_shortcut,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
