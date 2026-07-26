"""Augmentation guards (failure modes 4 and 6, spec sec 12).

Failure mode 4 -- CLASS-CONDITIONAL AUGMENTATION. "The single most common way
frequency-domain forensics projects fool themselves." If live images were compressed
more often than attacks, the model would learn "compressed => live" and every headline
number would be manufactured. Guarded three ways here: by signature (no label can
reach the pipeline), by AST (no branch on class inside __getitem__), and empirically
(identical RNG + identical pixels => byte-identical output regardless of label).

Failure mode 6 -- AUGMENTATION APPLIED AFTER THE FREQUENCY TRANSFORM. The DWT must see
the augmented image. Guarded by asserting that nothing in the data pipeline computes a
wavelet or an FFT, and that the model's forward pass does.
"""

from __future__ import annotations

import ast
import inspect
import random
import textwrap
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from src.data import dataset as dataset_module
from src.data import transforms as transforms_module
from src.data.dataset import SpectraliveDataset
from src.data.schema import MANIFEST_COLUMNS
from src.data.transforms import build_transforms

AUGMENT_CFG = {
    "enabled": True,
    "jpeg": {"p": 0.5, "quality_min": 40, "quality_max": 95},
    "downscale": {"p": 0.3, "scale_min": 0.5, "scale_max": 1.0},
    "blur": {"p": 0.2, "sigma_min": 0.1, "sigma_max": 1.5},
    "color": {"p": 0.5, "brightness": 0.2, "contrast": 0.2},
    "hue_sat": {"p": 0.3, "hue": 10, "sat": 20},
    "hflip": {"p": 0.5},
    "rotate": {"p": 0.3, "degrees": 10},
    "erasing": {"p": 0.2, "scale_min": 0.02, "scale_max": 0.1},
}


@pytest.fixture
def corpus(tmp_path: Path) -> tuple[Path, pd.DataFrame]:
    """A handful of real PNGs plus a manifest frame over them."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(8):
        image = rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
        rel = f"img_{i}.png"
        cv2.imwrite(str(tmp_path / rel), image)
        rows.append(
            {
                "path": rel,
                "source": "celeba_spoof",
                "identity_id": f"celeba_{i}",
                "video_id": f"celeba_{i}_v0",
                "label": i % 2,
                "attack_family": "physical" if i % 2 else "none",
                "attack_type": "print_a4" if i % 2 else "live",
                "demographic_group": "male_young",
                "split": "train",
            }
        )
    return tmp_path, pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def _seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------------------
# Guard 1: no label can reach the pipeline
# --------------------------------------------------------------------------------------
def test_build_transforms_cannot_see_the_class():
    params = set(inspect.signature(build_transforms).parameters)
    assert params == {
        "split",
        "image_size",
        "augment_cfg",
        "eval_jpeg_quality",
        "seed",
    }
    forbidden = {"label", "y", "target", "attack_family", "attack_type", "source", "cls"}
    assert not (params & forbidden)


def test_dataset_builds_exactly_one_pipeline():
    """One Compose per dataset, constructed in __init__ from the split name only."""
    source = inspect.getsource(SpectraliveDataset.__init__)
    assert source.count("build_transforms(") == 1

    tree = ast.parse(textwrap.dedent(inspect.getsource(SpectraliveDataset.__getitem__)))
    assert not [n for n in ast.walk(tree) if isinstance(n, (ast.If, ast.IfExp))], (
        "__getitem__ must contain no conditional -- any branch there risks becoming "
        "class-conditional"
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "transform":
            assert len(node.args) == 0, "transform must be called with image= only"


# --------------------------------------------------------------------------------------
# Guard 2: empirically identical distributions across classes
# --------------------------------------------------------------------------------------
def test_identical_pixels_augment_identically_regardless_of_label(corpus):
    """Same image, same RNG, opposite labels -> byte-identical tensors."""
    root, frame = corpus

    as_live = frame.copy()
    as_live["label"] = 0
    as_live["attack_family"] = "none"
    as_live["attack_type"] = "live"

    as_attack = frame.copy()
    as_attack["label"] = 1
    as_attack["attack_family"] = "physical"
    as_attack["attack_type"] = "print_a4"

    outputs = []
    for variant in (as_live, as_attack):
        _seed_everything(1234)
        ds = SpectraliveDataset(variant, root, "train", 224, AUGMENT_CFG, seed=1234)
        outputs.append(torch.stack([ds[i]["image"] for i in range(len(ds))]))

    assert torch.equal(outputs[0], outputs[1]), (
        "augmentation differs by label -- the pipeline is class-conditional"
    )


def test_augmentation_statistics_do_not_separate_the_classes(tmp_path):
    """The empirical form of the guard: over many draws, per-class high-frequency
    energy must be indistinguishable.

    High-frequency energy is the statistic that matters here -- it is exactly what the
    wavelet branch reads, and exactly what JPEG destroys. If live images were
    compressed more often than attacks, these two means would separate and the model
    could learn "compressed => live".

    Every row points at the SAME image file, so the pixel content is identical across
    classes by construction and any measured gap is attributable to the pipeline alone.
    Rows are visited in a shuffled order so that a row's position in the (deterministic)
    augmentation stream is uncorrelated with its label.
    """
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "same.png"), image)

    frame = pd.DataFrame(
        [
            {
                "path": "same.png",
                "source": "celeba_spoof",
                "identity_id": f"celeba_{i}",
                "video_id": f"celeba_{i}_v0",
                "label": i % 2,
                "attack_family": "physical" if i % 2 else "none",
                "attack_type": "print_a4" if i % 2 else "live",
                "demographic_group": "male_young",
                "split": "train",
            }
            for i in range(8)
        ],
        columns=MANIFEST_COLUMNS,
    )

    ds = SpectraliveDataset(frame, tmp_path, "train", 224, AUGMENT_CFG, seed=7)
    order = np.concatenate([rng.permutation(len(ds)) for _ in range(60)])

    values, labels = [], []
    for i in order:
        item = ds[int(i)]
        pixels = item["image"]
        values.append((pixels[:, 1:, :] - pixels[:, :-1, :]).abs().mean().item())
        labels.append(int(item["label"].item()))
    values, labels = np.asarray(values), np.asarray(labels)

    def gap(mask: np.ndarray) -> float:
        return abs(values[mask].mean() - values[~mask].mean())

    # Permutation test rather than a hand-tuned tolerance. The augmentation output
    # distribution is heavy-tailed (a q40 JPEG draw changes high-frequency energy far
    # more than a pass-through), so a fixed percentage threshold is either flaky or
    # meaningless. Compare the observed class gap against gaps from random relabellings
    # of the very same draws: under the null (pipeline blind to class) the observed gap
    # is an ordinary member of that distribution.
    observed = gap(labels == 0)
    null = np.array(
        [gap(rng.permutation(labels) == 0) for _ in range(400)]
    )
    assert observed <= np.quantile(null, 0.99), (
        f"high-frequency energy separates the classes (gap={observed:.4f}, "
        f"99th pct of null={np.quantile(null, 0.99):.4f}) -- the augmentation "
        "pipeline is class-conditional"
    )


# --------------------------------------------------------------------------------------
# Split-dependent behaviour
# --------------------------------------------------------------------------------------
def test_eval_pipeline_is_deterministic(corpus):
    root, frame = corpus
    ds = SpectraliveDataset(frame, root, "test", 224, AUGMENT_CFG)
    first = torch.stack([ds[i]["image"] for i in range(len(ds))])
    second = torch.stack([ds[i]["image"] for i in range(len(ds))])
    assert torch.equal(first, second)


def test_train_pipeline_is_stochastic(corpus):
    root, frame = corpus
    ds = SpectraliveDataset(frame, root, "train", 224, AUGMENT_CFG, seed=1)
    first = torch.stack([ds[i]["image"] for i in range(len(ds))])
    second = torch.stack([ds[i]["image"] for i in range(len(ds))])
    assert not torch.equal(first, second), "successive epochs must differ"


def test_augmentation_is_reproducible_from_the_config_seed(corpus):
    """albumentations >= 2.0 keeps a private RNG per Compose and IGNORES
    random.seed / np.random.seed. Verified against 2.0.8: without threading the seed
    into Compose, two identically-seeded runs diverge, so every training run and every
    ablation comparison would be irreproducible. This pins the fix."""
    root, frame = corpus

    def draw(seed: int) -> torch.Tensor:
        _seed_everything(0)  # deliberately identical globals in both runs
        ds = SpectraliveDataset(frame, root, "train", 224, AUGMENT_CFG, seed=seed)
        return torch.stack([ds[i]["image"] for i in range(len(ds))])

    assert torch.equal(draw(1337), draw(1337))
    assert not torch.equal(draw(1337), draw(2024))


def test_worker_reseeding_gives_independent_streams(corpus):
    """Every DataLoader worker holds its own Dataset copy. Sharing one Compose seed
    would replay identical augmentations in each worker.

    Compared over a sequence of draws, not a single one: ~6% of draws are pass-through
    (every transform declined, or fired with near-identity parameters), so any two
    streams agree on the occasional individual sample by chance.
    """
    root, frame = corpus
    a = SpectraliveDataset(frame, root, "train", 224, AUGMENT_CFG, seed=1337)
    b = SpectraliveDataset(frame, root, "train", 224, AUGMENT_CFG, seed=1337)
    b.reseed(1337 + 1)

    stream_a = torch.stack([a[i % len(a)]["image"] for i in range(12)])
    stream_b = torch.stack([b[i % len(b)]["image"] for i in range(12)])
    assert not torch.equal(stream_a, stream_b)


def test_augment_disabled_flag_is_respected(corpus):
    root, frame = corpus
    cfg = dict(AUGMENT_CFG, enabled=False)
    ds = SpectraliveDataset(frame, root, "train", 224, cfg)
    assert torch.equal(ds[0]["image"], ds[0]["image"])


def test_eval_jpeg_quality_degrades_only_non_train_splits(corpus):
    """Robustness curve (sec 7.6) must never leak into training."""
    root, frame = corpus

    clean = SpectraliveDataset(frame, root, "test", 224, AUGMENT_CFG)
    degraded = SpectraliveDataset(
        frame, root, "test", 224, AUGMENT_CFG, eval_jpeg_quality=30
    )
    assert not torch.equal(clean[0]["image"], degraded[0]["image"])

    # The train pipeline ignores the eval knob entirely.
    train_pipeline = build_transforms("train", 224, AUGMENT_CFG, eval_jpeg_quality=30)
    names = [type(t).__name__ for t in train_pipeline.transforms]
    assert names.count("ImageCompression") == 1  # the augmentation one, not the eval one


def test_train_pipeline_contains_the_specified_augmentations():
    names = {
        type(t).__name__ for t in build_transforms("train", 224, AUGMENT_CFG).transforms
    }
    assert {
        "HorizontalFlip",
        "Rotate",
        "RandomBrightnessContrast",
        "HueSaturationValue",
        "GaussianBlur",
        "Downscale",
        "ImageCompression",
        "CoarseDropout",
        "Normalize",
    } <= names


def test_degradation_order_is_blur_then_downscale_then_compress():
    """A camera does not blur its own JPEGs; the chain must model optical -> resolution
    -> encoding, in that order."""
    names = [type(t).__name__ for t in build_transforms("train", 224, AUGMENT_CFG).transforms]
    assert names.index("GaussianBlur") < names.index("Downscale") < names.index(
        "ImageCompression"
    )


def test_normalisation_is_last_before_tensor_conversion():
    names = [type(t).__name__ for t in build_transforms("test", 224).transforms]
    assert names[-2:] == ["Normalize", "ToTensorV2"]


# --------------------------------------------------------------------------------------
# Guard 3: the frequency transform lives in the model, not the data pipeline
# --------------------------------------------------------------------------------------
def _strip_docstrings(source: str) -> str:
    """Executable code only, so prose about the DWT does not trip a code check."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def test_data_pipeline_computes_no_frequency_transform():
    """Failure mode 6: if the DWT ran here, it would see pristine cached pixels and the
    model would learn spectral signatures that vanish under real compression."""
    for module in (transforms_module, dataset_module):
        code = _strip_docstrings(inspect.getsource(module))
        for banned in ("dwt", "DWT", "rfft", "fft2", "dct"):
            assert banned not in code, f"{banned} must not appear in {module.__name__}"


def test_model_applies_the_dwt_inside_forward():
    from src.models.frequency_branch import FrequencyBranch

    branch = FrequencyBranch()
    forward_src = inspect.getsource(branch.forward) + inspect.getsource(
        branch._level_inputs
    )
    assert "dwt" in forward_src.lower()

    # And it is genuinely differentiable w.r.t. the augmented input tensor.
    x = torch.randn(1, 3, 224, 224, requires_grad=True)
    branch(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
