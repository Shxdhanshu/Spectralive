"""Central Difference Convolution (Yu et al., CVPR 2020).

The operator interpolates between a vanilla convolution and a central-difference
convolution::

    y(p0) = theta * SUM_pn[ w(pn) * (x(p0+pn) - x(p0)) ]
          + (1 - theta) * SUM_pn[ w(pn) * x(p0+pn) ]
          = SUM_pn[ w(pn) * x(p0+pn) ] - theta * x(p0) * SUM_pn[ w(pn) ]

The second line is the identity that makes this cheap: the difference term collapses
to a 1x1 convolution whose kernel is the spatial sum of the original weights. We never
materialise the per-offset differences.

Why it belongs in a face anti-spoofing model: CDC responds to local intensity
*gradients* rather than intensity itself, which is precisely what separates real skin
micro-texture from a flat reproduction of it (print, screen, mask).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _pair(value) -> Tuple[int, int]:
    if isinstance(value, (tuple, list)):
        return (int(value[0]), int(value[1]))
    return (int(value), int(value))


class CDConv2d(nn.Module):
    """Central Difference Convolution. ``theta=0`` reduces exactly to ``nn.Conv2d``.

    Only meaningful for ``kernel_size >= 3``. For a 1x1 kernel the difference term
    degenerates to a rescaling of the output (``sum_pn w(pn)`` is just ``w``), so this
    module refuses to wrap pointwise convolutions rather than silently doing nothing
    useful.

    The centre-tap shortcut is only valid when the convolution is 'same'-aligned, i.e.
    ``padding == dilation * (kernel_size - 1) // 2``. Under any other padding the 1x1
    difference term would read a different input pixel than the kernel centre, so the
    constructor asserts it.

    Args:
        theta: Interpolation factor. 0 = vanilla convolution, 1 = pure central
            difference. Default 0.7 (swept in ablation A2).
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
        theta: float = 0.7,
    ) -> None:
        super().__init__()
        kh, kw = _pair(kernel_size)
        assert kh >= 3 and kw >= 3, "CDC is meaningless for 1x1 convolutions"

        ph, pw = _pair(padding)
        dh, dw = _pair(dilation)
        expected = (dh * (kh - 1) // 2, dw * (kw - 1) // 2)
        assert (ph, pw) == expected, (
            f"CDConv2d requires 'same'-aligned padding {expected}, got {(ph, pw)}. "
            "With other padding the central-difference shortcut misaligns."
        )

        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size, stride, padding, dilation, groups, bias
        )
        self.theta = float(theta)

    # -- properties mirroring nn.Conv2d, so callers can introspect either type ------
    @property
    def weight(self) -> nn.Parameter:
        return self.conv.weight

    @property
    def bias(self):
        return self.conv.bias

    @property
    def in_channels(self) -> int:
        return self.conv.in_channels

    @property
    def out_channels(self) -> int:
        return self.conv.out_channels

    @property
    def kernel_size(self):
        return self.conv.kernel_size

    @property
    def groups(self) -> int:
        return self.conv.groups

    def extra_repr(self) -> str:
        return f"theta={self.theta}"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_normal = self.conv(x)
        if abs(self.theta) < 1e-8:
            return out_normal

        # Sum the kernel weights over the spatial dims -> an equivalent 1x1 conv on x.
        # bias=None here: the bias is already inside out_normal. Passing it again would
        # leave (1 - theta) * bias in the output, which is wrong.
        kernel_diff = self.conv.weight.sum(dim=(2, 3))[:, :, None, None]
        out_diff = F.conv2d(
            x,
            kernel_diff,
            bias=None,
            stride=self.conv.stride,
            padding=0,
            groups=self.conv.groups,
        )
        return out_normal - self.theta * out_diff


def convert_conv_to_cdc(conv: nn.Conv2d, theta: float) -> CDConv2d:
    """Wrap an existing ``nn.Conv2d`` in CDC, **reusing its weights in place**.

    Reusing the module (rather than copying the tensor) preserves ImageNet
    initialisation exactly, including the bias if present.
    """
    cdc = CDConv2d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        conv.stride,
        conv.padding,
        conv.dilation,
        conv.groups,
        bias=conv.bias is not None,
        theta=theta,
    )
    cdc.conv = conv
    return cdc


def set_cdc_theta(module: nn.Module, theta: float) -> int:
    """Set ``theta`` on every CDConv2d in a tree. Returns how many were touched."""
    n = 0
    for m in module.modules():
        if isinstance(m, CDConv2d):
            m.theta = float(theta)
            n += 1
    return n
