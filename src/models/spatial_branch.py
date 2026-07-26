"""Spatial branch: CDC-MobileNetV3-Small.

Reads texture: screen moire, glare, paper grain, flat lighting, absent skin
micro-detail. This is the branch that catches *physical* presentation attacks.

Which layers become CDC (sec 6.1):
  * CONVERT   the 3x3 stem convolution, and the depthwise convolutions in the first
              ``cdc_depth`` inverted-residual blocks. Texture and micro-detail
              evidence lives in early, high-resolution layers.
  * DO NOT    convert any 1x1 pointwise convolution (mathematically degenerate -- see
              the assert in CDConv2d), including the 1x1 convs inside squeeze-excite
              blocks, and do not convert the deep blocks (semantic, low-resolution,
              slower and less stable to train).

Note on kernel sizes: torchvision's MobileNetV3-Small uses 3x3 depthwise convolutions
in inverted-residual blocks 1-3 and 5x5 from block 4 onward. The spec says "the 3x3
depthwise convs in the first 4 blocks"; CDC is well-defined for any kernel >= 3, so
block 4's 5x5 depthwise is converted too. Every converted layer is recorded in
``self.converted_layers`` so the choice is inspectable rather than implied.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from src.models.cdc import convert_conv_to_cdc
from src.utils import get_logger

LOGGER = get_logger()


class SpatialBranch(nn.Module):
    """CDC-MobileNetV3-Small trunk producing a 576-d pooled descriptor.

    Args:
        pretrained: Initialise from ImageNet weights. Falls back to random init with
            a warning if the weights cannot be downloaded (offline environments).
        cdc_theta: CDC interpolation factor. 0.0 leaves the backbone as plain
            MobileNetV3 (ablation A2's control).
        cdc_depth: Number of leading inverted-residual blocks to convert. 0 disables
            CDC entirely, including on the stem.
    """

    out_dim = 576

    def __init__(
        self,
        pretrained: bool = True,
        cdc_theta: float = 0.7,
        cdc_depth: int = 4,
    ) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            backbone = mobilenet_v3_small(weights=weights)
        except Exception as exc:  # offline / no cached weights
            LOGGER.warning(
                "Could not load ImageNet weights for mobilenet_v3_small (%s). "
                "Falling back to random init -- results will NOT match a pretrained run.",
                exc,
            )
            backbone = mobilenet_v3_small(weights=None)

        self.features = backbone.features
        self.cdc_theta = float(cdc_theta)
        self.cdc_depth = int(cdc_depth)
        self.converted_layers: list[str] = []

        if self.cdc_depth > 0:
            self._convert_to_cdc()
            LOGGER.info(
                "SpatialBranch: converted %d convs to CDC (theta=%.2f, depth=%d): %s",
                len(self.converted_layers),
                self.cdc_theta,
                self.cdc_depth,
                ", ".join(self.converted_layers),
            )

        self.pool = nn.AdaptiveAvgPool2d(1)

    # ----------------------------------------------------------------------------------
    def _convert_to_cdc(self) -> None:
        """Replace the stem 3x3 and early depthwise convs in place."""
        # Stem: features[0] is a Conv2dNormActivation whose [0] is a 3x3 conv.
        stem = self.features[0]
        if isinstance(stem[0], nn.Conv2d) and min(stem[0].kernel_size) >= 3:
            stem[0] = convert_conv_to_cdc(stem[0], self.cdc_theta)
            self.converted_layers.append("features.0.0")

        # Inverted-residual blocks 1 .. cdc_depth (features[0] is the stem).
        last = min(self.cdc_depth, len(self.features) - 2)
        for idx in range(1, last + 1):
            block = self.features[idx]
            for name, module in list(block.named_modules()):
                for child_name, child in list(module.named_children()):
                    if not isinstance(child, nn.Conv2d):
                        continue
                    is_depthwise = child.groups == child.in_channels and child.groups > 1
                    if not is_depthwise or min(child.kernel_size) < 3:
                        continue  # skips every 1x1 pointwise and squeeze-excite conv
                    setattr(module, child_name, convert_conv_to_cdc(child, self.cdc_theta))
                    path = f"features.{idx}.{name}.{child_name}".replace("..", ".")
                    self.converted_layers.append(path)

    # ----------------------------------------------------------------------------------
    @property
    def gradcam_target(self) -> nn.Module:
        """Layer whose activations Grad-CAM hooks (last spatial feature map, 7x7)."""
        return self.features[-1]

    def feature_map(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 576, H/32, W/32) convolutional feature map, before pooling."""
        return self.features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) -> (B, 576)."""
        feat = self.features(x)
        return torch.flatten(self.pool(feat), 1)
