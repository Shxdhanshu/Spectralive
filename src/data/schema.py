"""The manifest schema -- the single contract between extraction and everything else.

One row per cached face crop. Written by src/data/extract_frames.py, consumed by
src/data/build_splits.py, dataset.py and source_probe.py.

Columns
-------
path              Path to the cached 224x224 PNG, relative to ``paths.crops_root``.
source            ``celeba_spoof`` | ``dfdc`` | (any future corpus).
identity_id       Subject identifier, prefixed by source. **Splits partition on this.**
video_id          Clip identifier. All frames of one clip share it and must land in
                  the same split (they are near-duplicates).
label             0 = live / bona fide, 1 = attack. Matches src/metrics.py.
attack_family     ``none`` (live) | ``physical`` | ``digital``.
attack_type       Fine-grained type, e.g. ``print_a4``, ``replay_phone``,
                  ``digital_faceswap``. ``live`` for bona-fide rows. APCER is broken
                  down over this column.
demographic_group Fairness slice label, or ``unknown``. See sec 7.5 -- neither build
                  dataset ships ethnicity annotations, so this is gender/age from
                  CelebA attributes, and ``unknown`` for DFDC.
split             Convenience copy of the P1 split. NOT authoritative: the split files
                  under data/splits/ are.

PNG, not JPEG (sec 5.3): JPEG caching bakes compression artifacts into the data before
augmentation, which corrupts the frequency branch's training signal.
"""

from __future__ import annotations

MANIFEST_COLUMNS = [
    "path",
    "source",
    "identity_id",
    "video_id",
    "label",
    "attack_family",
    "attack_type",
    "demographic_group",
    "split",
]

# Attack families. 'none' is bona fide; it is a family value rather than a null so that
# split filters can name it explicitly.
ATTACK_FAMILIES = ("none", "physical", "digital")

# Auxiliary head classes (sec 6.4): 3-way over {live, physical, digital}.
AUX_CLASS_INDEX = {"none": 0, "physical": 1, "digital": 2}

SOURCES = ("celeba_spoof", "dfdc")

LIVE_LABEL = 0
ATTACK_LABEL = 1
LIVE_TYPE = "live"


# --------------------------------------------------------------------------------------
# CelebA-Spoof spoof-type codes.
#
# CelebA-Spoof annotations are 43 values per image: indices 0-39 are the standard
# CelebA face attributes, 40 is the spoof type, 41 illumination, 42 environment.
# Spoof type 0 means live. The 10 spoof types group into the families below.
#
# VERIFY THIS AGAINST YOUR DOWNLOAD before trusting per-type APCER: the indices are
# taken from the official ZhangYuanhan-AI/CelebA-Spoof repository documentation and
# are configurable in configs/base.yaml rather than hardcoded at the call site.
# --------------------------------------------------------------------------------------
CELEBA_SPOOF_TYPES: dict[int, tuple[str, str]] = {
    0: ("live", "none"),
    1: ("print_photo", "physical"),
    2: ("print_poster", "physical"),
    3: ("print_a4", "physical"),
    4: ("papercut_face_mask", "physical"),
    5: ("papercut_upper_body", "physical"),
    6: ("papercut_region", "physical"),
    7: ("replay_pc", "physical"),
    8: ("replay_pad", "physical"),
    9: ("replay_phone", "physical"),
    10: ("mask_3d", "physical"),
}

# Indices into the 40 CelebA attributes used for the fairness slice (sec 7.5 option 2).
CELEBA_ATTR_MALE = 20
CELEBA_ATTR_YOUNG = 39

# DFDC ships no per-clip manipulation-technique label in metadata.json (the 8
# techniques are described in the paper, not the release), so every fake clip gets one
# generic type unless a mapping file is supplied via --attack-type-map. This makes the
# P2 per-type breakdown coarse on the digital side; it is stated in the README.
DFDC_DEFAULT_ATTACK_TYPE = "digital_faceswap"
