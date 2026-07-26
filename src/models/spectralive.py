"""Fusion and heads -- the assembled SPECTRALIVE model.

                    input 224x224x3 (augmented)
                              |
        +---------------------+---------------------+
        |                                           |
  SPATIAL BRANCH                              FREQUENCY BRANCH
  CDC-MobileNetV3-Small                       2D DWT (Haar/db2, 2 levels)
  (texture / physical cues)                   drop LL, keep LH/HL/HH
        |                                     -> 9-channel input per level
        |                                     small CNN (4 conv blocks) per level
   GAP -> 576-d                                     |
        |                                      GAP -> 256-d
        +---------------------+---------------------+
                              |
                    concat -> 832-d
                    FC 832->256, BN, ReLU, Dropout(0.3)
                              |
        +---------------------+---------------------+
        |                                           |
   BINARY HEAD                              AUXILIARY HEAD
   256 -> 1  (live vs attack)               256 -> 3 (live/physical/digital)
   PRIMARY METRIC                           regulariser + interpretability

Output contract (every model in this package obeys it, including the baseline)::

    {"logit": (B,), "aux_logits": (B, 3) | None, "features": (B, D), "gate": (B,) | None}

``logit`` is the raw pre-sigmoid score for the ATTACK class, matching the convention
fixed in src/metrics.py (1 = attack, 0 = live).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.frequency_branch import FrequencyBranch
from src.models.spatial_branch import SpatialBranch

VARIANTS = ("spatial_only", "freq_only", "both")


class GatedFusion(nn.Module):
    """``g = sigmoid(W[h_spatial; h_freq])``, then ``h = g*h_s + (1-g)*h_f``.

    Both branches are first projected to a common width, since they arrive at 576-d
    and 256-d. The gate is element-wise (more expressive than a scalar); the mean gate
    value per sample is exposed as ``gate`` so it can be inspected per attack family --
    that is what shows which branch drives which decision.
    """

    def __init__(self, spatial_dim: int, freq_dim: int, dim: int) -> None:
        super().__init__()
        self.proj_s = nn.Linear(spatial_dim, dim)
        self.proj_f = nn.Linear(freq_dim, dim)
        self.gate = nn.Linear(dim * 2, dim)
        self.out_dim = dim

    def forward(
        self, h_s: torch.Tensor, h_f: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_s, h_f = self.proj_s(h_s), self.proj_f(h_f)
        g = torch.sigmoid(self.gate(torch.cat([h_s, h_f], dim=1)))
        return g * h_s + (1.0 - g) * h_f, g.mean(dim=1)


class Spectralive(nn.Module):
    """Two-branch single-frame liveness model.

    Args:
        variant: ``'spatial_only'`` | ``'freq_only'`` | ``'both'`` (ablation A1).
        fusion: ``'concat'`` (default, strong and easy to ablate) or ``'gated'``.
    """

    def __init__(
        self,
        variant: str = "both",
        fusion: str = "concat",
        dropout: float = 0.3,
        fusion_dim: int = 256,
        num_aux_classes: int = 3,
        spatial_cfg: dict | None = None,
        frequency_cfg: dict | None = None,
        image_size: int = 224,
    ) -> None:
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if fusion not in ("concat", "gated"):
            raise ValueError(f"fusion must be 'concat' or 'gated', got {fusion!r}")

        self.variant = variant
        self.fusion_mode = fusion
        spatial_cfg = dict(spatial_cfg or {})
        frequency_cfg = dict(frequency_cfg or {})
        spatial_cfg.pop("backbone", None)  # only mobilenet_v3_small is implemented

        self.spatial: SpatialBranch | None = None
        self.frequency: FrequencyBranch | None = None
        if variant in ("spatial_only", "both"):
            self.spatial = SpatialBranch(**spatial_cfg)
        if variant in ("freq_only", "both"):
            self.frequency = FrequencyBranch(image_size=image_size, **frequency_cfg)

        self.gated: GatedFusion | None = None
        if variant == "both" and fusion == "gated":
            self.gated = GatedFusion(
                self.spatial.out_dim, self.frequency.out_dim, fusion_dim
            )
            concat_dim = fusion_dim
        else:
            concat_dim = sum(
                b.out_dim for b in (self.spatial, self.frequency) if b is not None
            )

        self.neck = nn.Sequential(
            nn.Linear(concat_dim, fusion_dim),
            nn.BatchNorm1d(fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.binary_head = nn.Linear(fusion_dim, 1)
        self.aux_head = nn.Linear(fusion_dim, num_aux_classes)
        self.feature_dim = fusion_dim

    # ----------------------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor | None]:
        gate = None
        if self.variant == "both":
            h_s, h_f = self.spatial(x), self.frequency(x)
            if self.gated is not None:
                fused, gate = self.gated(h_s, h_f)
            else:
                fused = torch.cat([h_s, h_f], dim=1)
        elif self.variant == "spatial_only":
            fused = self.spatial(x)
        else:
            fused = self.frequency(x)

        features = self.neck(fused)
        return {
            "logit": self.binary_head(features).squeeze(1),
            "aux_logits": self.aux_head(features),
            "features": features,
            "gate": gate,
        }

    # ----------------------------------------------------------------------------------
    @property
    def gradcam_target(self) -> nn.Module:
        """Grad-CAM hooks the spatial branch (sec 9.1); undefined without one."""
        if self.spatial is None:
            raise RuntimeError(
                "Grad-CAM targets the spatial branch, which this variant does not have."
            )
        return self.spatial.gradcam_target


class EfficientNetBaseline(nn.Module):
    """Plain EfficientNet-B0 binary classifier -- the reference floor (sec 7.1).

    ImageNet-init, no CDC, no frequency branch. Trained on identical data,
    augmentation, schedule and splits. It is the first row of every table: if the
    two-branch model does not beat it, that is the finding.

    It carries an auxiliary head for interface compatibility only; run it with
    ``loss.aux_lambda=0.0`` to keep it a genuinely plain binary classifier.
    """

    def __init__(
        self, pretrained: bool = True, dropout: float = 0.3, num_aux_classes: int = 3
    ) -> None:
        super().__init__()
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

        from src.utils import get_logger

        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            net = efficientnet_b0(weights=weights)
        except Exception as exc:
            get_logger().warning(
                "Could not load ImageNet weights for efficientnet_b0 (%s); random init.",
                exc,
            )
            net = efficientnet_b0(weights=None)

        self.features = net.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.binary_head = nn.Linear(1280, 1)
        self.aux_head = nn.Linear(1280, num_aux_classes)
        self.feature_dim = 1280
        self.variant = "baseline_efficientnet_b0"

    @property
    def gradcam_target(self) -> nn.Module:
        return self.features[-1]

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor | None]:
        feat = self.dropout(torch.flatten(self.pool(self.features(x)), 1))
        return {
            "logit": self.binary_head(feat).squeeze(1),
            "aux_logits": self.aux_head(feat),
            "features": feat,
            "gate": None,
        }


class LogitWrapper(nn.Module):
    """Single-tensor wrapper used for ONNX export and latency benchmarking.

    The dict output above is convenient in Python and awkward in ONNX. This returns
    the attack probability directly, which is also what demo.py wants.
    """

    def __init__(self, model: nn.Module, apply_sigmoid: bool = True) -> None:
        super().__init__()
        self.model = model
        self.apply_sigmoid = apply_sigmoid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logit = self.model(x)["logit"]
        return torch.sigmoid(logit) if self.apply_sigmoid else logit


def build_model(cfg: dict) -> nn.Module:
    """Instantiate a model from the ``model`` section of a config dict."""
    mcfg = dict(cfg["model"])
    arch = mcfg.get("arch", "spectralive")
    image_size = int(cfg.get("data", {}).get("image_size", 224))
    heads = dict(mcfg.get("heads", {}))

    if arch == "efficientnet_b0":
        return EfficientNetBaseline(
            pretrained=bool(mcfg.get("spatial", {}).get("pretrained", True)),
            dropout=float(mcfg.get("dropout", 0.3)),
            num_aux_classes=int(heads.get("num_aux_classes", 3)),
        )
    if arch != "spectralive":
        raise ValueError(f"Unknown model.arch {arch!r}")

    return Spectralive(
        variant=mcfg.get("variant", "both"),
        fusion=mcfg.get("fusion", "concat"),
        dropout=float(mcfg.get("dropout", 0.3)),
        fusion_dim=int(heads.get("fusion_dim", 256)),
        num_aux_classes=int(heads.get("num_aux_classes", 3)),
        spatial_cfg=mcfg.get("spatial", {}),
        frequency_cfg=mcfg.get("frequency", {}),
        image_size=image_size,
    )
