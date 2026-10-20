"""SNLSR as of commit 538baa9, kept to load the checkpoints trained with it.

The only architectural difference with the current `SNLSR` (`snlsr.py`) is the upsampling of each
stage: sub-pixel convolution (`PixelShuffleUpsample`, ICNR-initialized and followed by a learned
`Blur2d`) instead of the bilinear interpolation of `BilinearUpsample`. That change was introduced in
commit e772f1b, because the sub-pixel convolution produced a checkerboard pattern in the
super-resolved abundance maps when trained against a real PAN.
"""

import math

import torch
import torch.nn as nn

from cubert_pansharp.models.snlsr import SNLSR


def _icnr_init(conv: nn.Conv2d, upscale_factor: int) -> None:
    """ICNR initialization (Aitken et al., "Checkerboard artifact free sub-pixel convolution,"
    2017) for a conv layer that feeds a `nn.PixelShuffle(upscale_factor)`.

    By default, the `upscale_factor**2` output-channel groups that `PixelShuffle` interleaves
    into one upsampled block start out as independently-random filters, so every sub-pixel
    position in that block computes an uncorrelated value from the start: a bias gradient
    descent rarely fully irons out, and the classic root cause of PixelShuffle's periodic
    "checkerboard" artifact. Here, one filter set is initialized the same way `nn.Conv2d` does by
    default (Kaiming-uniform, matching `Conv2d.reset_parameters`) and then tiled across all
    `upscale_factor**2` groups (with the bias zeroed), so the layer starts out exactly equivalent
    to nearest-neighbor upsampling: every sub-pixel position in a shuffled block is identical
    until training gives the network a reason to differentiate them.
    """
    out_channels, in_channels, kh, kw = conv.weight.shape
    r2 = upscale_factor ** 2
    if out_channels % r2 != 0:
        raise ValueError(f"ICNR init needs out_channels ({out_channels}) divisible by upscale_factor**2 ({r2}).")

    base = torch.empty(out_channels // r2, in_channels, kh, kw)
    nn.init.kaiming_uniform_(base, a=math.sqrt(5))

    with torch.no_grad():
        conv.weight.copy_(base.repeat_interleave(r2, dim=0))
        if conv.bias is not None:
            nn.init.zeros_(conv.bias)


class Blur2d(nn.Module):
    """A learned depthwise low-pass filter, initialized to a fixed 3x3 binomial blur kernel (the
    standard anti-aliasing FIR filter used after upsampling in e.g. StyleGAN2) instead of noise.

    Placed immediately after each `nn.PixelShuffle` in `PixelShuffleUpsample`, as a second,
    complementary safety net to `_icnr_init`: it mops up whatever periodic, sub-pixel-position-
    dependent structure survives ICNR init and training drift. Starting from a genuine low-pass
    rather than random weights means training can relax it toward identity if it turns out to be
    unnecessary for a given channel, instead of first having to fight its way out of noise.
    """

    def __init__(self, n_features: int):
        super().__init__()
        self.conv = nn.Conv2d(n_features, n_features, kernel_size=3, padding=1, groups=n_features, bias=False)
        kernel = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]])
        kernel = kernel / kernel.sum()
        with torch.no_grad():
            self.conv.weight.copy_(kernel.expand(n_features, 1, 3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class PixelShuffleUpsample(nn.Sequential):
    """Sub-pixel convolution upsampling, supporting any power-of-two scale or a scale of 3.

    Each stage is ICNR-initialized (`_icnr_init`) and followed by a `Blur2d`, two complementary
    mitigations for the periodic "checkerboard" artifact sub-pixel convolution is prone to (see
    their docstrings) -- introduced after observing exactly this kind of fine, high-frequency
    grid pattern in the super-resolved abundance maps downstream of these layers.
    """

    def __init__(self, scale: int, n_features: int):
        layers = []
        if scale & (scale - 1) == 0:  # power of two (scale == 1 yields an empty/identity module)
            for _ in range(int(math.log2(scale))):
                conv = nn.Conv2d(n_features, 4 * n_features, kernel_size=3, padding=1)
                _icnr_init(conv, upscale_factor=2)
                layers.append(conv)
                layers.append(nn.PixelShuffle(2))
                layers.append(Blur2d(n_features))
        elif scale == 3:
            conv = nn.Conv2d(n_features, 9 * n_features, kernel_size=3, padding=1)
            _icnr_init(conv, upscale_factor=3)
            layers.append(conv)
            layers.append(nn.PixelShuffle(3))
            layers.append(Blur2d(n_features))
        else:
            raise NotImplementedError(f"Unsupported upsampling scale: {scale}. Must be a power of two, or 3.")
        super().__init__(*layers)


class SNLSRv1(SNLSR):
    """`SNLSR` with the sub-pixel convolution upsampling of commit 538baa9."""

    upsample_cls = PixelShuffleUpsample
