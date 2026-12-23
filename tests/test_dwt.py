"""DWT-as-frozen-convolution correctness, and the early ONNX export gate.

Spec stage 3c says the ONNX smoke test happens *now*, not at stage 12: a late export
failure would invalidate the architecture after everything else is finished. The DWT
is the one component at real risk, which is why it is written as F.conv2d with frozen
weights instead of via pytorch_wavelets.

The Haar reference below is written out by hand from the 2x2 block algebra, so it
shares no code with the module under test.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
import torch

from src.models.frequency_branch import (
    DWT2d,
    FrequencyBranch,
    SubbandNorm,
    dwt_filter_bank,
)


def reference_haar(img: np.ndarray) -> dict[str, np.ndarray]:
    """Single-level Haar DWT of one (H, W) plane, from the 2x2 block algebra.

    With lo = [1, 1]/sqrt(2) and hi = [1, -1]/sqrt(2), the four 2D filters are the
    outer products, each entry +/-0.5, applied to disjoint 2x2 blocks.
    """
    a, b = img[0::2, 0::2], img[0::2, 1::2]
    c, d = img[1::2, 0::2], img[1::2, 1::2]
    return {
        "LL": (a + b + c + d) / 2.0,
        "LH": (a - b + c - d) / 2.0,
        "HL": (a + b - c - d) / 2.0,
        "HH": (a - b - c + d) / 2.0,
    }


# --------------------------------------------------------------------------------------
# Filter bank
# --------------------------------------------------------------------------------------
def test_haar_filter_bank_is_orthonormal():
    bank = dwt_filter_bank("haar").reshape(4, -1)
    assert np.allclose(bank @ bank.T, np.eye(4), atol=1e-12)


def test_db2_filter_bank_is_orthonormal():
    bank = dwt_filter_bank("db2").reshape(4, -1)
    assert np.allclose(bank @ bank.T, np.eye(4), atol=1e-10)


def test_unknown_wavelet_rejected():
    with pytest.raises(ValueError):
        dwt_filter_bank("morlet")


# --------------------------------------------------------------------------------------
# Transform correctness
# --------------------------------------------------------------------------------------
def test_haar_matches_hand_written_reference():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 16, 16)
    dwt = DWT2d(channels=3, wave="haar")
    bands = dwt.all_subbands(x)

    for b in range(2):
        for c in range(3):
            ref = reference_haar(x[b, c].numpy())
            for name, expected in ref.items():
                got = bands[name][b, c].numpy()
                assert np.allclose(got, expected, atol=1e-5), f"{name} mismatch"


def test_haar_preserves_energy():
    """Haar is orthonormal and the 2x2 blocks are disjoint, so the four subbands
    together carry exactly the input's energy. This catches a wrong normalisation
    constant, which would otherwise only show up as a badly-trained branch."""
    torch.manual_seed(1)
    x = torch.randn(4, 3, 32, 32)
    bands = DWT2d(3, "haar").all_subbands(x)
    total = sum(b.pow(2).sum() for b in bands.values())
    assert torch.allclose(total, x.pow(2).sum(), rtol=1e-5)


def test_constant_image_has_no_detail_energy():
    x = torch.full((1, 3, 16, 16), 0.37)
    bands = DWT2d(3, "haar").all_subbands(x)
    assert torch.allclose(bands["LL"], torch.full_like(bands["LL"], 0.37 * 2.0), atol=1e-5)
    for name in ("LH", "HL", "HH"):
        assert bands[name].abs().max() < 1e-6, f"{name} should vanish on a constant image"


def test_db2_details_vanish_on_constant_interior():
    """db2's highpass sums to zero, so a constant image has no interior detail. The
    boundary is affected by zero padding, hence the interior-only slice."""
    x = torch.full((1, 3, 32, 32), 0.5)
    _, details = DWT2d(3, "db2")(x)
    assert details[:, :, 2:-2, 2:-2].abs().max() < 1e-6


def test_shapes_for_both_wavelets():
    x = torch.randn(2, 3, 224, 224)
    for wave in ("haar", "db2"):
        ll, details = DWT2d(3, wave)(x)
        assert ll.shape == (2, 3, 112, 112)
        assert details.shape == (2, 9, 112, 112)
        ll2, details2 = DWT2d(3, wave)(ll)
        assert ll2.shape == (2, 3, 56, 56)
        assert details2.shape == (2, 9, 56, 56)


def test_channels_do_not_mix():
    """Grouped convolution: zeroing one input channel must leave the others intact."""
    torch.manual_seed(2)
    x = torch.randn(1, 3, 16, 16)
    dwt = DWT2d(3, "haar")
    _, full = dwt(x)
    x2 = x.clone()
    x2[:, 0] = 0
    _, masked = dwt(x2)
    # Channel ordering is (c0_LH, c0_HL, c0_HH, c1_LH, ...).
    assert masked[:, :3].abs().max() < 1e-6
    assert torch.allclose(masked[:, 3:], full[:, 3:], atol=1e-6)


def test_channel_count_mismatch_is_rejected():
    with pytest.raises(ValueError):
        DWT2d(3, "haar")(torch.randn(1, 4, 16, 16))


# --------------------------------------------------------------------------------------
# The weights are fixed, not learned
# --------------------------------------------------------------------------------------
def test_dwt_weights_are_frozen_and_not_parameters():
    dwt = DWT2d(3, "haar")
    assert list(dwt.parameters()) == []
    assert not dwt.weight.requires_grad


def test_dwt_weight_is_not_persisted_in_state_dict():
    """The filter bank is reconstructed deterministically at build time, so keeping it
    out of the checkpoint avoids stale-buffer surprises on load."""
    assert "weight" not in DWT2d(3, "haar").state_dict()


def test_gradients_flow_through_the_dwt():
    x = torch.randn(1, 3, 16, 16, requires_grad=True)
    _, details = DWT2d(3, "haar")(x)
    details.pow(2).sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


# --------------------------------------------------------------------------------------
# Optional cross-check against an external reference
# --------------------------------------------------------------------------------------
def test_matches_pytorch_wavelets_if_available():
    """pytorch_wavelets is not a runtime dependency -- only an independent reference."""
    pytest.importorskip("pytorch_wavelets")
    from pytorch_wavelets import DWTForward

    torch.manual_seed(3)
    x = torch.randn(1, 3, 32, 32)
    ll_ref, highs = DWTForward(J=1, wave="haar", mode="zero")(x)
    ll, _ = DWT2d(3, "haar")(x)
    assert torch.allclose(ll, ll_ref, atol=1e-4)
    # Detail bands agree up to the library's subband ordering and sign convention.
    ours = DWT2d(3, "haar").all_subbands(x)
    theirs = {k: highs[0][:, :, i] for i, k in enumerate(("LH", "HL", "HH"))}
    for name in ("LH", "HL", "HH"):
        assert torch.allclose(ours[name].abs(), theirs[name].abs(), atol=1e-4)


# --------------------------------------------------------------------------------------
# Subband normalisation
# --------------------------------------------------------------------------------------
def test_log1p_norm_compresses_tails_and_keeps_sign():
    x = torch.tensor([[[[-100.0, -1.0], [0.0, 100.0]]]])
    out = SubbandNorm("log1p", 1)(x)
    assert torch.sign(out).equal(torch.sign(x))
    assert out.abs().max() < 5.0
    assert torch.allclose(out[0, 0, 1, 0], torch.tensor(0.0))


def test_unknown_subband_norm_rejected():
    with pytest.raises(ValueError):
        SubbandNorm("batchnorm", 3)


# --------------------------------------------------------------------------------------
# Branch wiring
# --------------------------------------------------------------------------------------
def test_frequency_branch_output_dim_and_ll_handling():
    x = torch.randn(2, 3, 224, 224)

    dropped = FrequencyBranch(drop_ll=True)
    assert dropped.out_dim == 256
    assert dropped(x).shape == (2, 256)
    # 9 detail channels per level when LL is dropped.
    assert [t.shape[1] for t in dropped._level_inputs(x)] == [9, 9]

    kept = FrequencyBranch(drop_ll=False)
    # LL is appended at the deepest level only; the earlier LL is fully represented
    # by the deeper decomposition.
    assert [t.shape[1] for t in kept._level_inputs(x)] == [9, 12]
    assert kept(x).shape == (2, 256)


def test_levels_are_processed_separately_not_upsampled():
    """Upsampling level 2 to level 1's size would reintroduce interpolation artifacts
    into exactly the band being measured. The two stems must see different sizes."""
    branch = FrequencyBranch(levels=2)
    sizes = [t.shape[-1] for t in branch._level_inputs(torch.randn(1, 3, 224, 224))]
    assert sizes == [112, 56]


@pytest.mark.parametrize("transform", ["dwt", "fft", "pixel"])
def test_a3_transform_arms_share_an_output_width(transform):
    """Ablation A3 must compare transforms, not capacities."""
    branch = FrequencyBranch(transform=transform)
    assert branch.out_dim == 256
    assert branch(torch.randn(2, 3, 224, 224)).shape == (2, 256)


def test_subband_energy_reports_every_band():
    branch = FrequencyBranch(levels=2)
    energies = branch.subband_energy(torch.randn(4, 3, 224, 224))
    assert set(energies) == {
        f"L{lvl}_{band}" for lvl in (1, 2) for band in ("LL", "LH", "HL", "HH")
    }
    assert all(v.shape == (4,) for v in energies.values())


def test_subband_energy_rejects_non_dwt_transforms():
    with pytest.raises(RuntimeError):
        FrequencyBranch(transform="pixel").subband_energy(torch.randn(1, 3, 224, 224))


def test_optional_radial_descriptor_widens_the_branch():
    branch = FrequencyBranch(use_fft_descriptor=True, fft_bins=128)
    assert branch.out_dim == 256 + 128
    assert branch(torch.randn(2, 3, 224, 224)).shape == (2, 384)


# --------------------------------------------------------------------------------------
# STAGE 3c GATE: ONNX export must work now, not at stage 12
# --------------------------------------------------------------------------------------
def test_dwt_exports_to_onnx_and_matches_torch():
    onnxruntime = pytest.importorskip("onnxruntime")

    class Wrapper(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dwt = DWT2d(3, "haar")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.dwt(x)[1]

    model = Wrapper().eval()
    x = torch.randn(1, 3, 64, 64)
    buffer = io.BytesIO()
    torch.onnx.export(
        model,
        (x,),
        buffer,
        opset_version=18,
        input_names=["image"],
        output_names=["details"],
        dynamic_axes={"image": {0: "batch"}, "details": {0: "batch"}},
    )
    buffer.seek(0)
    session = onnxruntime.InferenceSession(
        buffer.read(), providers=["CPUExecutionProvider"]
    )
    got = session.run(None, {"image": x.numpy()})[0]
    assert np.abs(got - model(x).detach().numpy()).max() < 1e-4


def test_frequency_branch_exports_to_onnx():
    """The whole branch, not just the transform -- this is the stage 3c gate."""
    onnxruntime = pytest.importorskip("onnxruntime")

    branch = FrequencyBranch(image_size=64).eval()
    x = torch.randn(2, 3, 64, 64)
    buffer = io.BytesIO()
    torch.onnx.export(
        branch,
        (x,),
        buffer,
        opset_version=18,
        input_names=["image"],
        output_names=["features"],
        dynamic_axes={"image": {0: "batch"}, "features": {0: "batch"}},
    )
    buffer.seek(0)
    session = onnxruntime.InferenceSession(
        buffer.read(), providers=["CPUExecutionProvider"]
    )
    got = session.run(None, {"image": x.numpy()})[0]
    with torch.no_grad():
        expected = branch(x).numpy()
    assert np.abs(got - expected).max() < 1e-4
