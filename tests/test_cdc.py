"""Central Difference Convolution correctness (spec sec 6.1).

The two assertions the spec names explicitly:
  (a) with theta=0, output matches nn.Conv2d with identical weights to within 1e-6;
  (b) with bias=True and theta=0.5, the bias is not double-counted -- compared against
      an explicit reference implementation.

The reference is deliberately built a *different* way from the module under test: it
materialises a full-size kernel that is zero everywhere except the centre tap, and
convolves it with the same padding. The module instead uses a 1x1 kernel with zero
padding. If the centre-tap alignment shortcut were wrong, the two would disagree.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.cdc import CDConv2d, convert_conv_to_cdc, set_cdc_theta


def reference_cdc(
    x: torch.Tensor,
    conv: nn.Conv2d,
    theta: float,
) -> torch.Tensor:
    """Independent CDC: subtract theta * (sum of kernel weights) * centre pixel.

    Implemented with a full-size centre-tap kernel so it shares no code path with
    CDConv2d.forward.
    """
    out_normal = F.conv2d(
        x, conv.weight, conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups
    )
    kh, kw = conv.kernel_size
    centre = torch.zeros_like(conv.weight)
    centre[:, :, kh // 2, kw // 2] = conv.weight.sum(dim=(2, 3))
    out_diff = F.conv2d(
        x, centre, None, conv.stride, conv.padding, conv.dilation, conv.groups
    )
    return out_normal - theta * out_diff


# --------------------------------------------------------------------------------------
# (a) theta = 0 must be exactly a vanilla convolution
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("kernel_size,padding", [(3, 1), (5, 2), (7, 3)])
def test_theta_zero_equals_vanilla_conv(kernel_size, padding):
    torch.manual_seed(0)
    x = torch.randn(2, 4, 16, 16)

    cdc = CDConv2d(4, 8, kernel_size, stride=1, padding=padding, bias=False, theta=0.0)
    plain = nn.Conv2d(4, 8, kernel_size, stride=1, padding=padding, bias=False)
    plain.weight.data.copy_(cdc.conv.weight.data)

    assert torch.allclose(cdc(x), plain(x), atol=1e-6)


def test_theta_zero_equals_vanilla_conv_with_stride_and_bias():
    torch.manual_seed(1)
    x = torch.randn(2, 3, 32, 32)
    cdc = CDConv2d(3, 6, 3, stride=2, padding=1, bias=True, theta=0.0)
    plain = nn.Conv2d(3, 6, 3, stride=2, padding=1, bias=True)
    plain.weight.data.copy_(cdc.conv.weight.data)
    plain.bias.data.copy_(cdc.conv.bias.data)
    assert torch.allclose(cdc(x), plain(x), atol=1e-6)


# --------------------------------------------------------------------------------------
# (b) bias must not be double-counted
# --------------------------------------------------------------------------------------
def test_bias_is_not_double_counted():
    """The regression this guards: passing conv.bias into the difference term leaves
    (1 - theta) * bias in the output instead of bias."""
    torch.manual_seed(2)
    x = torch.randn(2, 3, 16, 16)
    cdc = CDConv2d(3, 5, 3, stride=1, padding=1, bias=True, theta=0.5)
    nn.init.normal_(cdc.conv.bias, mean=2.0, std=0.5)  # a bias large enough to notice

    got = cdc(x)
    expected = reference_cdc(x, cdc.conv, theta=0.5)
    assert torch.allclose(got, expected, atol=1e-6)

    # And explicitly: the buggy version differs by theta * bias, which is not tiny.
    buggy = F.conv2d(x, cdc.conv.weight, cdc.conv.bias, 1, 1) - 0.5 * F.conv2d(
        x, cdc.conv.weight.sum(dim=(2, 3))[:, :, None, None], cdc.conv.bias, 1, 0
    )
    assert not torch.allclose(got, buggy, atol=1e-4)


@pytest.mark.parametrize("theta", [0.0, 0.3, 0.7, 1.0])
@pytest.mark.parametrize("bias", [False, True])
def test_matches_reference_across_theta_sweep(theta, bias):
    """Ablation A2 sweeps theta over exactly these values."""
    torch.manual_seed(3)
    x = torch.randn(2, 6, 16, 16)
    cdc = CDConv2d(6, 6, 3, stride=1, padding=1, bias=bias, theta=theta)
    assert torch.allclose(cdc(x), reference_cdc(x, cdc.conv, theta), atol=1e-6)


def test_matches_reference_for_depthwise_and_dilated():
    """MobileNetV3's converted layers are depthwise; dilation must stay aligned too."""
    torch.manual_seed(4)
    x = torch.randn(2, 8, 20, 20)

    depthwise = CDConv2d(8, 8, 3, stride=2, padding=1, groups=8, theta=0.7)
    assert torch.allclose(
        depthwise(x), reference_cdc(x, depthwise.conv, 0.7), atol=1e-6
    )

    dilated = CDConv2d(8, 8, 3, stride=1, padding=2, dilation=2, groups=8, theta=0.7)
    assert torch.allclose(dilated(x), reference_cdc(x, dilated.conv, 0.7), atol=1e-6)


# --------------------------------------------------------------------------------------
# Guard rails
# --------------------------------------------------------------------------------------
def test_pointwise_conv_is_rejected():
    """CDC is degenerate for 1x1 kernels: sum_pn w(pn) is just w, so the difference
    term only rescales the output. Refuse rather than silently do nothing useful."""
    with pytest.raises(AssertionError):
        CDConv2d(4, 4, kernel_size=1, padding=0)


def test_misaligned_padding_is_rejected():
    """The centre-tap shortcut is only valid under 'same'-aligned padding."""
    with pytest.raises(AssertionError):
        CDConv2d(4, 4, kernel_size=3, padding=0)
    with pytest.raises(AssertionError):
        CDConv2d(4, 4, kernel_size=3, padding=2, dilation=1)


def test_convert_conv_reuses_weights_in_place():
    """ImageNet initialisation must survive conversion untouched."""
    conv = nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=True)
    weight_ref, bias_ref = conv.weight.data.clone(), conv.bias.data.clone()

    cdc = convert_conv_to_cdc(conv, theta=0.7)
    assert cdc.conv is conv
    assert torch.equal(cdc.conv.weight.data, weight_ref)
    assert torch.equal(cdc.conv.bias.data, bias_ref)
    assert cdc.theta == 0.7


def test_set_cdc_theta_touches_every_module():
    net = nn.Sequential(
        CDConv2d(3, 4, 3, padding=1, theta=0.7),
        nn.ReLU(),
        CDConv2d(4, 4, 3, padding=1, theta=0.7),
    )
    assert set_cdc_theta(net, 0.3) == 2
    assert all(m.theta == 0.3 for m in net if isinstance(m, CDConv2d))


def test_gradients_flow_through_both_terms():
    torch.manual_seed(5)
    x = torch.randn(1, 3, 8, 8, requires_grad=True)
    cdc = CDConv2d(3, 3, 3, padding=1, theta=0.7)
    cdc(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert cdc.conv.weight.grad is not None
    assert cdc.conv.weight.grad.abs().sum() > 0


# --------------------------------------------------------------------------------------
# Integration with the spatial branch
# --------------------------------------------------------------------------------------
def test_spatial_branch_converts_only_early_depthwise_convs():
    from src.models.spatial_branch import SpatialBranch

    branch = SpatialBranch(pretrained=False, cdc_theta=0.7, cdc_depth=4)
    converted = branch.converted_layers

    assert "features.0.0" in converted, "the 3x3 stem must be converted"
    # Blocks 1-4 only; nothing deeper.
    block_ids = {int(name.split(".")[1]) for name in converted if name != "features.0.0"}
    assert block_ids <= {1, 2, 3, 4}
    # No squeeze-excite 1x1 convs (they live under a '.fc1'/'.fc2' path).
    assert not any("fc1" in n or "fc2" in n for n in converted)
    # Every converted conv really is depthwise with kernel >= 3.
    for module in branch.modules():
        if isinstance(module, CDConv2d) and module.in_channels > 3:
            assert min(module.kernel_size) >= 3

    out = branch(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, SpatialBranch.out_dim)


def test_cdc_depth_zero_leaves_backbone_vanilla():
    from src.models.spatial_branch import SpatialBranch

    branch = SpatialBranch(pretrained=False, cdc_theta=0.7, cdc_depth=0)
    assert branch.converted_layers == []
    assert not any(isinstance(m, CDConv2d) for m in branch.modules())
