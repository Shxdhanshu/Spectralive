"""SPECTRALIVE demo: one image in, a liveness decision out.

    $ python demo.py --image selfie.jpg --checkpoint models/checkpoints/p1_both_seed1337.pt

    LIVE      confidence 0.94   P(attack) = 0.061
    family    live            (live 0.94 | physical 0.04 | digital 0.02)
    threshold 0.5148  (eer, fitted on validation)

The image goes through exactly the pipeline the model was trained on: detect the face,
align on 5 landmarks, expand the box 1.4x, resize to 224x224, ImageNet-normalise. The
DWT happens inside the model, on the tensor that comes out of that.

The decision threshold is NOT 0.5. It is whatever was fitted on the validation split
(see src/evaluate.py); pass --threshold to override, or point --thresholds at the JSON
that src/evaluate.py writes.

SCOPE, so the output is not over-read: this is a single-frame PIXEL-layer decision. It
does not attest the device, detect a virtual camera driver, or verify that the frame
came from a real sensor. A determined injection attack is defeated at the session
layer, not here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from src.data.extract_frames import FaceDetector, align_and_crop
from src.data.transforms import build_transforms
from src.evaluate import load_checkpoint
from src.utils import get_device

FAMILY_NAMES = ("live", "physical", "digital")
FAMILY_BLURB = {
    "live": "a genuine capture",
    "physical": "a presentation attack (print, screen replay, or mask)",
    "digital": "a digital injection attack (deepfake / GAN-generated)",
}


def preprocess(
    image_path: Path, detector: FaceDetector, image_size: int, crop_scale: float
) -> tuple[torch.Tensor, np.ndarray]:
    """Detect, align, crop and normalise -- identical to the training pipeline."""
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Could not read image: {image_path}")

    detection = detector.best(image)
    if detection is None:
        raise SystemExit(
            f"No face detected in {image_path}. The model is not asked to guess: "
            "an undetected face is refused rather than centre-cropped."
        )

    crop = align_and_crop(image, detection.kps, image_size, crop_scale)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    # split='test' -> deterministic pipeline, no augmentation.
    tensor = build_transforms("test", image_size)(image=rgb)["image"]
    return tensor.unsqueeze(0), crop


def load_threshold(args) -> tuple[float, str]:
    if args.threshold is not None:
        return float(args.threshold), "supplied on the command line"
    if args.thresholds:
        payload = json.loads(Path(args.thresholds).read_text(encoding="utf-8"))
        criterion = args.criterion
        value = payload["thresholds"][criterion]
        return float(value), f"{criterion}, fitted on validation"
    return 0.5, "DEFAULT 0.5 -- not calibrated; pass --thresholds for a real operating point"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--image", required=True, help="Path to a single image")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--thresholds", default=None, help="*_thresholds.json from evaluate")
    parser.add_argument("--criterion", default="eer", choices=["eer", "bpcer1"])
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--detector", default="insightface", choices=["insightface", "mtcnn"])
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--crop-scale", type=float, default=1.4)
    parser.add_argument("--save-crop", default=None, help="Write the aligned crop here")
    args = parser.parse_args()

    device = get_device()
    model, payload = load_checkpoint(Path(args.checkpoint), None, device)
    threshold, threshold_note = load_threshold(args)

    detector = FaceDetector(args.detector, gpu=0 if device.type == "cuda" else -1)
    tensor, crop = preprocess(Path(args.image), detector, args.image_size, args.crop_scale)
    if args.save_crop:
        cv2.imwrite(args.save_crop, crop)

    with torch.no_grad():
        out = model(tensor.to(device))
        p_attack = float(torch.sigmoid(out["logit"])[0])
        family_probs = (
            torch.softmax(out["aux_logits"], dim=1)[0].cpu().numpy()
            if out.get("aux_logits") is not None
            else None
        )

    is_attack = p_attack >= threshold
    verdict = "ATTACK" if is_attack else "LIVE"
    confidence = p_attack if is_attack else 1.0 - p_attack

    print()
    print(f"{verdict:9s} confidence {confidence:.2f}   P(attack) = {p_attack:.3f}")

    if family_probs is not None:
        predicted = FAMILY_NAMES[int(family_probs.argmax())]
        breakdown = " | ".join(
            f"{name} {prob:.2f}" for name, prob in zip(FAMILY_NAMES, family_probs)
        )
        print(f"{'family':9s} {predicted:<15s} ({breakdown})")
        if is_attack and predicted != "live":
            print(f"{'':9s} -> looks like {FAMILY_BLURB[predicted]}")

    print(f"{'threshold':9s} {threshold:.4f}  ({threshold_note})")
    print(
        f"{'model':9s} {payload.get('protocol', '?')} / "
        f"{payload.get('config', {}).get('model', {}).get('variant', '?')}, "
        f"val ACER {payload.get('val_acer', '?')}%"
    )
    print()
    print(
        "Single-frame, pixel-layer decision only: no device attestation, no "
        "virtual-camera detection. See README, Limitations."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
