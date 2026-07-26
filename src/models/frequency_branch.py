"""Frequency branch: 2D DWT as a frozen strided convolution, plus small CNN stems.

This is the differentiating component. GAN/diffusion generators leave statistical
fingerprints in the frequency domain, and this branch is what catches *digital*
injection attacks -- which leave no paper, no screen and no glare for the spatial
branch to find.

Why a wavelet rather than a plain FFT (sec 6.2), in order of importance:
  1. Wavelets are jointly localised in space and frequency. Generator artifacts are
     often spatially localised -- blend boundaries, eyes, hair. A global FFT averages
     that away.
  2. Multi-resolution decomposition naturally separates artifact scales.
  3. It can be explained and defended from first principles.

Why the DWT is written as ``F.conv2d`` with frozen weights rather than via
``pytorch_wavelets``: a single-level 2D DWT *is* a stride-2 grouped convolution with
four fixed filter banks. Writing it that way means it exports to ONNX cleanly and
quantises with the rest of the graph. ``pytorch_wavelets`` is convenient in a notebook
but frequently fails ONNX export, and that wall would be hit at stage 12 with
everything else already finished. It is used only in tests/test_dwt.py as a reference.

Two design decisions that are tested rather than assumed:
  * LL is DISCARDED at every level. LL is low-frequency image content carrying
    identity and semantics, which invites the model to memorise faces instead of
    detecting artifacts. Ablation A4 flips this.
  * Levels are processed SEPARATELY, never upsampled to a common size. Upsampling the
    level-2 bands would reintroduce interpolation artifacts into exactly the frequency
    range being measured. Each level gets its own stem; the pooled vectors concatenate.

Subband values are small and heavy-tailed, so they are normalised (log-magnitude
and/or instance norm) before the CNN. Skipping this makes the branch train badly and
invites the wrong conclusion that the frequency idea does not work.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Analysis filter banks. Applied as cross-correlation with stride 2, i.e. the usual
# "filter then downsample by 2" analysis stage.
#
# Haar is exactly orthonormal, so the four subbands preserve total energy (asserted in
# tests/test_dwt.py). db2 coefficients are the standard Daubechies-2 decomposition
# filters; with zero padding they are orthonormal in the interior but not across the
# boundary. Subband sign/ordering conventions may differ from pywt's -- irrelevant
# here, since a CNN consumes the result.
_FILTERS: dict[str, tuple[list[float], list[float]]] = {
    "haar": (
        [1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)],
        [1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)],
    ),
    "db2": (
        [
            -0.12940952255092145,
            0.22414386804185735,
            0.836516303737469,
            0.48296291314469025,
        ],
        [
            -0.48296291314469025,
            0.836516303737469,
            -0.22414386804185735,
            -0.12940952255092145,
        ],
    ),
}

SUBBAND_NAMES = ("LL", "LH", "HL", "HH")


def dwt_filter_bank(wave: str) -> np.ndarray:
    """Build the four 2D analysis filters for ``wave``.

    Returns:
        Array of shape (4, k, k) ordered (LL, LH, HL, HH), where the first index of
        the outer product runs along image rows (height) and the second along columns.
    """
    if wave not in _FILTERS:
        raise ValueError(f"Unknown wavelet {wave!r}; expected one of {sorted(_FILTERS)}")
    lo, hi = (np.asarray(f, dtype=np.float64) for f in _FILTERS[wave])
    return np.stack(
        [
            np.outer(lo, lo),  # LL
            np.outer(lo, hi),  # LH  lowpass down rows, highpass across columns
            np.outer(hi, lo),  # HL
            np.outer(hi, hi),  # HH
        ]
    )


class DWT2d(nn.Module):
    """One level of 2D DWT, implemented as a frozen stride-2 grouped convolution.

    Args:
        channels: Number of input channels. The filter bank is replicated per channel
            and applied groupwise, so channels never mix.
        wave: ``'haar'`` (2-tap) or ``'db2'`` (4-tap).

    Shape:
        input  (B, C, H, W)  with H, W even
        output ll      (B, C,     H/2, W/2)
               details (B, 3C,    H/2, W/2)   ordered LH, HL, HH within each channel
    """

    def __init__(self, channels: int, wave: str = "haar") -> None:
        super().__init__()
        self.channels = int(channels)
        self.wave = wave

        bank = dwt_filter_bank(wave)  # (4, k, k)
        k = bank.shape[-1]
        # 'same'-length output for stride 2: floor((H + 2p - k) / 2) + 1 == H / 2.
        self.pad = (k - 2) // 2
        self.kernel_size = k

        weight = np.tile(bank[None], (self.channels, 1, 1, 1))  # (C, 4, k, k)
        weight = weight.reshape(self.channels * 4, 1, k, k)
        self.register_buffer(
            "weight", torch.tensor(weight, dtype=torch.float32), persistent=False
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        if c != self.channels:
            raise ValueError(f"DWT2d built for {self.channels} channels, got {c}.")
        out = F.conv2d(
            x, self.weight.to(x.dtype), stride=2, padding=self.pad, groups=self.channels
        )
        out = out.reshape(b, c, 4, out.shape[-2], out.shape[-1])
        ll = out[:, :, 0]
        details = out[:, :, 1:].reshape(b, c * 3, out.shape[-2], out.shape[-1])
        return ll, details

    def all_subbands(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Named subbands, for the interpretability figure (sec 9.2)."""
        b, c, _, _ = x.shape
        out = F.conv2d(
            x, self.weight.to(x.dtype), stride=2, padding=self.pad, groups=self.channels
        )
        out = out.reshape(b, c, 4, out.shape[-2], out.shape[-1])
        return {name: out[:, :, i] for i, name in enumerate(SUBBAND_NAMES)}


class SubbandNorm(nn.Module):
    """Tame the heavy-tailed, small-magnitude subband distribution.

    ``log1p``  : ``sign(x) * log1p(|x|)`` -- compresses the tail, keeps the sign.
    ``instance``: per-subband instance normalisation (affine).
    ``log1p_instance``: both, in that order.
    """

    def __init__(self, mode: str, channels: int) -> None:
        super().__init__()
        if mode not in ("log1p", "instance", "log1p_instance", "none"):
            raise ValueError(f"Unknown subband_norm {mode!r}")
        self.mode = mode
        self.inorm = (
            nn.InstanceNorm2d(channels, affine=True)
            if "instance" in mode
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if "log1p" in self.mode:
            x = torch.sign(x) * torch.log1p(torch.abs(x))
        return self.inorm(x)


def _stem(in_ch: int, widths: Sequence[int]) -> nn.Sequential:
    """4 blocks of Conv3x3 -> BN -> ReLU -> MaxPool, then global average pool."""
    layers: list[nn.Module] = []
    prev = in_ch
    for width in widths:
        layers += [
            nn.Conv2d(prev, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, ceil_mode=True),
        ]
        prev = width
    layers.append(nn.AdaptiveAvgPool2d(1))
    layers.append(nn.Flatten(1))
    return nn.Sequential(*layers)


class RadialSpectrumDescriptor(nn.Module):
    """Azimuthally-averaged log power spectrum -> 2-layer MLP (optional, sec 6.2).

    Captures the global periodic upsampling artifacts characteristic of GAN
    generators, which a spatially-localised wavelet can miss.

    ONNX CAVEAT: this uses ``torch.fft.rfft2``. FFT export support is version and
    opset dependent; the descriptor is OFF by default and src/export.py reports a
    clear error if export fails with it enabled.
    """

    def __init__(self, image_size: int = 224, n_bins: int = 128, out_dim: int = 128):
        super().__init__()
        self.n_bins = int(n_bins)
        h, w = image_size, image_size // 2 + 1
        fy = np.fft.fftfreq(image_size)[:, None]
        fx = np.fft.rfftfreq(image_size)[None, :]
        radius = np.sqrt(fy**2 + fx**2)
        idx = np.floor(radius / radius.max() * (self.n_bins - 1)).astype(np.int64)
        counts = np.bincount(idx.ravel(), minlength=self.n_bins).clip(min=1)

        self.register_buffer("bin_idx", torch.tensor(idx.ravel()), persistent=False)
        self.register_buffer(
            "bin_counts", torch.tensor(counts, dtype=torch.float32), persistent=False
        )
        self.mlp = nn.Sequential(
            nn.Linear(self.n_bins, 256), nn.ReLU(inplace=True), nn.Linear(256, out_dim)
        )
        self.out_dim = out_dim
        self._expected = (h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gray = x.mean(dim=1)
        spec = torch.fft.rfft2(gray)
        power = torch.log1p(torch.abs(spec)).flatten(1)
        pooled = torch.zeros(
            power.shape[0], self.n_bins, device=power.device, dtype=power.dtype
        )
        pooled = pooled.index_add(1, self.bin_idx, power) / self.bin_counts
        return self.mlp(pooled)


class FrequencyBranch(nn.Module):
    """Second branch: multi-level DWT details -> per-level CNN stems -> pooled vector.

    Ablation A3 swaps the transform via ``transform``:
      ``dwt``   the real thing;
      ``fft``   a single stem over the log-magnitude 2D spectrum (no spatial locality);
      ``pixel`` the same two-stem structure fed downsampled RGB instead of subbands --
                the control that asks whether *any* second branch would do.

    All three arms are projected to the same output width so the fusion layer is
    identical across the ablation and only the transform differs.
    """

    def __init__(
        self,
        transform: str = "dwt",
        wave: str = "haar",
        levels: int = 2,
        drop_ll: bool = True,
        subband_norm: str = "log1p",
        stem_widths: Sequence[int] = (32, 64, 96, 128),
        in_channels: int = 3,
        image_size: int = 224,
        use_fft_descriptor: bool = False,
        fft_bins: int = 128,
    ) -> None:
        super().__init__()
        if transform not in ("dwt", "fft", "pixel"):
            raise ValueError(f"Unknown frequency transform {transform!r}")
        self.transform = transform
        self.levels = int(levels)
        self.drop_ll = bool(drop_ll)
        self.in_channels = int(in_channels)
        self.image_size = int(image_size)
        stem_widths = list(stem_widths)

        # The reference width every arm is projected to, so A3 compares transforms and
        # not capacities.
        self.base_dim = self.levels * stem_widths[-1]

        if transform == "dwt":
            self.dwts = nn.ModuleList(
                [DWT2d(self.in_channels, wave) for _ in range(self.levels)]
            )
            self.norms = nn.ModuleList()
            self.stems = nn.ModuleList()
            for level in range(self.levels):
                ch = self.in_channels * 3
                # When LL is kept it is appended at the final level only: the earlier
                # LLs are fully represented by the deeper decomposition.
                if not self.drop_ll and level == self.levels - 1:
                    ch += self.in_channels
                self.norms.append(SubbandNorm(subband_norm, ch))
                self.stems.append(_stem(ch, stem_widths))
            self.project = nn.Identity()

        elif transform == "pixel":
            self.stems = nn.ModuleList(
                [_stem(self.in_channels, stem_widths) for _ in range(self.levels)]
            )
            self.norms = nn.ModuleList(
                [SubbandNorm("none", self.in_channels) for _ in range(self.levels)]
            )
            self.project = nn.Identity()

        else:  # fft
            self.norms = nn.ModuleList([SubbandNorm(subband_norm, self.in_channels)])
            self.stems = nn.ModuleList([_stem(self.in_channels, stem_widths)])
            self.project = nn.Linear(stem_widths[-1], self.base_dim)

        self.descriptor = (
            RadialSpectrumDescriptor(self.image_size, fft_bins)
            if use_fft_descriptor
            else None
        )
        self.out_dim = self.base_dim + (self.descriptor.out_dim if self.descriptor else 0)

    # ----------------------------------------------------------------------------------
    def _level_inputs(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Per-level tensors fed to the stems, before normalisation."""
        if self.transform == "dwt":
            outputs: list[torch.Tensor] = []
            current = x
            for level, dwt in enumerate(self.dwts):
                ll, details = dwt(current)
                if not self.drop_ll and level == self.levels - 1:
                    details = torch.cat([details, ll], dim=1)
                outputs.append(details)
                current = ll
            return outputs

        if self.transform == "pixel":
            outputs = []
            current = x
            for _ in range(self.levels):
                current = F.avg_pool2d(current, 2)
                outputs.append(current)
            return outputs

        # fft: log-magnitude half-spectrum as a single "image".
        spec = torch.fft.rfft2(x)
        return [torch.log1p(torch.abs(spec))]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [
            stem(norm(inp))
            for stem, norm, inp in zip(self.stems, self.norms, self._level_inputs(x))
        ]
        out = self.project(torch.cat(feats, dim=1) if len(feats) > 1 else feats[0])
        if self.descriptor is not None:
            out = torch.cat([out, self.descriptor(x)], dim=1)
        return out

    # ----------------------------------------------------------------------------------
    @torch.no_grad()
    def subband_energy(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Mean energy per named subband per sample -- the sec 9.2 figure.

        Returns a dict like ``{'L1_LH': (B,), 'L1_HL': (B,), ..., 'L2_HH': (B,)}``.
        Only meaningful for ``transform='dwt'``.
        """
        if self.transform != "dwt":
            raise RuntimeError("subband_energy is only defined for the DWT transform.")
        energies: dict[str, torch.Tensor] = {}
        current = x
        for level, dwt in enumerate(self.dwts, start=1):
            bands = dwt.all_subbands(current)
            for name, band in bands.items():
                energies[f"L{level}_{name}"] = band.pow(2).mean(dim=(1, 2, 3))
            current = bands["LL"]
        return energies
