"""Augmentation pipeline (sec 5.2) and evaluation preprocessing.

TWO RULES THAT ARE EASY TO GET WRONG, AND HOW THEY ARE ENFORCED HERE
--------------------------------------------------------------------
Rule 1 -- Augment BEFORE the frequency transform. These transforms run in the Dataset;
the DWT runs inside the model's ``forward()`` on the already-augmented tensor. The
model therefore never sees a spectral signature that would vanish the moment a real
compressed image arrives. Nothing in this module computes a wavelet.

Rule 2 -- NEVER augment class-conditionally. ``build_transforms`` takes a split, an
image size and a config. It does not take a label, a class, an attack family or a
source, so a class-conditional pipeline cannot be expressed. If live images were
compressed more often than attacks, the model would learn "compressed => live" and the
result would be manufactured. tests/test_augmentation.py asserts the signature and
asserts that the produced pixel distribution is class-independent.

Production selfies arrive from cheap phones over bad networks, so the degradation
transforms (compression, downscale, blur) are not decoration -- a model that only works
on pristine images is useless. See sec 5.4 and ablation A5 for the genuine tension
between compression augmentation and the frequency branch.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2

# ImageNet statistics (sec 5.1).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

TRAIN_SPLITS = ("train",)


def _area_to_side(fraction: float) -> float:
    """CoarseDropout takes side fractions; the spec states erasing in *area* terms."""
    return math.sqrt(max(fraction, 0.0))


def build_transforms(
    split: str,
    image_size: int = 224,
    augment_cfg: Mapping[str, Any] | None = None,
    eval_jpeg_quality: int | None = None,
    seed: int | None = None,
) -> A.Compose:
    """Build the transform pipeline for a split.

    Args:
        split: ``'train'`` enables augmentation; anything else is deterministic.
        image_size: Network input size. Cached crops are already this size; the resize
            is a defensive no-op that also lets you re-run on differently-sized cache.
        augment_cfg: The ``augment`` section of the config.
        eval_jpeg_quality: Fixed JPEG quality applied to NON-train splits only, used to
            build the robustness curve of sec 7.6. ``None`` leaves images untouched.
        seed: Seed for the pipeline's own RNG. REQUIRED for reproducibility --
            albumentations >= 2.0 maintains a private RNG per Compose and **ignores**
            ``random.seed`` / ``np.random.seed`` entirely, so a globally-seeded run is
            still non-reproducible unless the seed is threaded through here. Verified
            empirically against albumentations 2.0.8. A seeded Compose advances its own
            stream per call, so epochs still differ -- the whole run just replays.

    Returns:
        An albumentations ``Compose`` producing a normalised CHW float tensor.

    Note:
        There is deliberately no ``label`` / ``attack_family`` / ``source`` parameter.
        See the module docstring, Rule 2. ``seed`` is derived from the run config and
        the worker id, never from the sample.
    """
    cfg = dict(augment_cfg or {})
    enabled = bool(cfg.get("enabled", True)) and split in TRAIN_SPLITS

    stages: list[A.BasicTransform] = [
        A.Resize(image_size, image_size, interpolation=cv2.INTER_AREA)
    ]

    if enabled:
        stages += _augmentation_stages(cfg)
    elif eval_jpeg_quality is not None:
        # Robustness curve only. Applied with p=1.0 so the whole eval set is degraded
        # to exactly the stated quality.
        stages.append(
            A.ImageCompression(
                quality_range=(int(eval_jpeg_quality), int(eval_jpeg_quality)),
                compression_type="jpeg",
                p=1.0,
            )
        )

    stages += [
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
        ToTensorV2(),
    ]
    return A.Compose(stages, seed=seed)


def _augmentation_stages(cfg: Mapping[str, Any]) -> list[A.BasicTransform]:
    """The sec 5.2 table, in a physically sensible order.

    Geometry first, then photometrics, then the capture/transmission degradation chain
    (optical blur -> resolution loss -> JPEG encode), then occlusion. Compressing before
    blurring would model a camera that blurs its own JPEGs, which no camera does.
    """
    def g(name: str, key: str, default):
        return cfg.get(name, {}).get(key, default)

    return [
        # -- geometry ------------------------------------------------------------
        A.HorizontalFlip(p=g("hflip", "p", 0.5)),
        A.Rotate(
            limit=(-g("rotate", "degrees", 10), g("rotate", "degrees", 10)),
            border_mode=cv2.BORDER_REFLECT_101,
            p=g("rotate", "p", 0.3),
        ),
        # -- photometrics --------------------------------------------------------
        A.RandomBrightnessContrast(
            brightness_limit=g("color", "brightness", 0.2),
            contrast_limit=g("color", "contrast", 0.2),
            p=g("color", "p", 0.5),
        ),
        A.HueSaturationValue(
            hue_shift_limit=g("hue_sat", "hue", 10),
            sat_shift_limit=g("hue_sat", "sat", 20),
            val_shift_limit=0,
            p=g("hue_sat", "p", 0.3),
        ),
        # -- capture / transmission degradation -----------------------------------
        A.GaussianBlur(
            blur_limit=0,  # 0 => kernel size derived from sigma
            sigma_limit=(g("blur", "sigma_min", 0.1), g("blur", "sigma_max", 1.5)),
            p=g("blur", "p", 0.2),
        ),
        A.Downscale(
            scale_range=(g("downscale", "scale_min", 0.5), g("downscale", "scale_max", 1.0)),
            interpolation_pair={
                "downscale": cv2.INTER_AREA,
                "upscale": cv2.INTER_LINEAR,
            },
            p=g("downscale", "p", 0.3),
        ),
        A.ImageCompression(
            quality_range=(g("jpeg", "quality_min", 40), g("jpeg", "quality_max", 95)),
            compression_type="jpeg",
            p=g("jpeg", "p", 0.5),
        ),
        # -- occlusion -------------------------------------------------------------
        A.CoarseDropout(
            num_holes_range=(1, 1),
            hole_height_range=(
                _area_to_side(g("erasing", "scale_min", 0.02)),
                _area_to_side(g("erasing", "scale_max", 0.1)),
            ),
            hole_width_range=(
                _area_to_side(g("erasing", "scale_min", 0.02)),
                _area_to_side(g("erasing", "scale_max", 0.1)),
            ),
            fill=0,
            p=g("erasing", "p", 0.2),
        ),
    ]


def denormalize(tensor):
    """Undo ImageNet normalisation for visualisation (Grad-CAM overlays, galleries)."""
    import torch

    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(-1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor.device).view(-1, 1, 1)
    return (tensor * std + mean).clamp(0, 1)
