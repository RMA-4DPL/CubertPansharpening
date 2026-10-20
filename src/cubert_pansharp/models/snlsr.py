"""Single-HSI super-resolution model proposed in:

Qian Hu, Xinya Wang, Junjun Jiang, Xiao-Ping Zhang, and Jiayi Ma, "Exploring the
spectral prior for hyperspectral image super-resolution," IEEE Transactions on
Image Processing, vol. 33, pp. 5260-5272, 2024.

Reference implementation: https://github.com/HuQ1an/SNLSR/

The model estimates a HR-HSI from a LR-HSI, relying on the "spectral prior" that a scene's
endmember spectra are scale-invariant: a shared 1x1 conv (`endmember`) decodes both the LR
abundances (for a self-supervised unmixing reconstruction) and the super-resolved HR abundances
(for the SR output) back into radiance. Only the per-pixel abundance maps are super-resolved
spatially, progressively, via `scale`'s power-of-two/3 factors (e.g. scale=4 -> two x2 stages,
matching the original paper; scale=2 -> a single x2 stage).

Unlike the published model's plain CNN unmixing encoder, the LR-HSI -> abundances step here
(`SpatialSpectralTNTEncoder`) is a spatial-spectral Transformer-in-Transformer: pixel-level
self-attention within local patches plus patch-level self-attention across the whole image,
in place of convolutions and channel/spatial attention (CBAM). The shared 1x1-conv `endmember`
decoder itself is unchanged and stays deliberately lightweight (a single linear layer): across
the unmixing literature, essentially all architectural effort goes into the encoder, not the
decoder, so this asymmetry is intentional rather than a simplification worth revisiting.

Unlike the published model (single-image, no auxiliary guidance), this port fuses in a HR-MSI/PAN
at every upsampling stage, using the progressive pixel-unshuffle technique from
`RCAMFusionNetwork` (`fusion.py`): at each stage, the HR-MSI is space-to-depth ("pixel-unshuffled")
down to that stage's current spatial resolution and concatenated into the feature map before the
stage's blocks run, so the auxiliary image's high-frequency detail is injected progressively as
the abundance map is upsampled, plus a final same-resolution fusion refinement once the abundance
map reaches full HR resolution.

Also unlike the published model, training is unsupervised (no HR-HSI ground truth required),
following the same degradation-consistency pattern as `RCAMUnsupervisedFusionNetwork` (`fusion.py`)
and `UnsupervisedUnmixingINRNet` (`inr.py`): the HR-HSI output is degraded back down through a
(learned) PSF/SRF pair and compared against the observed LR-HSI and HR-MSI/PAN it was built from.
"""

from pathlib import Path
import math
from collections import defaultdict
from typing import override

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from cubert_pansharp.models import SuperResolutionModel
from cubert_pansharp.models.metrics import compute_metrics_torch, compute_sam_torch, compute_psnr_torch, compute_ssim_torch
from cubert_pansharp.models.degradation import SRFModel, AnisotropicPSFKernel
from cubert_pansharp.models.calibration import BandAlignmentModel, EdgeExtractor, edge_ncc_loss, IndependentBandAlignmentModel
from cubert_pansharp.logging import get_logger

logger = get_logger()

class SpectralAttention(nn.Module):
    """Spectral non-local attention (SANL): self-attention over spectral vectors, treating each
    spatial position as a token so distant pixels sharing the same material can reinforce
    each other's spectral signature."""

    def __init__(self, n_features: int):
        super().__init__()

        self.embedding = nn.Sequential(
            nn.Conv2d(n_features, n_features, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_features, n_features, kernel_size=3, padding=1),
        )
        self.to_q = nn.Linear(n_features, n_features, bias=False)
        self.to_k = nn.Linear(n_features, n_features, bias=False)
        self.to_v = nn.Linear(n_features, n_features, bias=False)
        self.to_out = nn.Linear(n_features, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)

        B, C, H, W = x.shape
        tokens = x.view(B, C, H * W).permute(0, 2, 1)

        q = F.normalize(self.to_q(tokens), dim=-1, p=2)
        k = F.normalize(self.to_k(tokens), dim=-1, p=2)
        v = self.to_v(tokens)

        attention = F.softmax(q.unsqueeze(3) @ k.unsqueeze(2), dim=3)
        out = (attention @ v.unsqueeze(3)).squeeze(3)
        out = self.to_out(out)

        out = out.permute(0, 2, 1).view(B, C, H, W)
        return out + x


class EfficientSpatialAttention(nn.Module):
    """Efficient Spatial Attention (ESA): a lightweight spatial-gating branch that highlights
    salient structures at a coarser scale before upsampling the gate back to full resolution."""

    def __init__(self, n_features: int):
        super().__init__()
        f = n_features // 4
        self.conv1 = nn.Conv2d(n_features, f, kernel_size=1)
        self.conv_f = nn.Conv2d(f, f, kernel_size=1)
        self.conv_max = nn.Conv2d(f, f, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(f, f, kernel_size=3, stride=2, padding=0)
        self.conv3 = nn.Conv2d(f, f, kernel_size=3, padding=1)
        self.conv3_ = nn.Conv2d(f, f, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(f, n_features, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c1_ = self.conv1(x)
        c1 = self.conv2(c1_)
        v_max = F.max_pool2d(c1, kernel_size=7, stride=3)
        v_range = self.relu(self.conv_max(v_max))
        c3 = self.relu(self.conv3(v_range))
        c3 = self.conv3_(c3)
        c3 = F.interpolate(c3, size=(x.size(2), x.size(3)), mode="bilinear", align_corners=False)
        gate = torch.sigmoid(self.conv4(c3 + self.conv_f(c1_)))
        return x * gate


class DualDomainFusion(nn.Module):
    """Fuses the spectral-attention and spatial-attention branches back into the shared feature
    map via their (learned) residual difference from it, rather than a plain concatenation."""

    def __init__(self, n_features: int):
        super().__init__()
        self.spectral_gate = nn.Conv2d(n_features, n_features, kernel_size=1)
        self.spatial_gate = nn.Conv2d(n_features, n_features, kernel_size=3, padding=1, groups=n_features)

    def forward(self, x: torch.Tensor, spectral_branch: torch.Tensor, spatial_branch: torch.Tensor) -> torch.Tensor:
        return x + self.spectral_gate(spectral_branch - x) + self.spatial_gate(spatial_branch - x)


class SSAM(nn.Module):
    """Spectral-Spatial Attention Module: combines `SpectralAttention` and
    `EfficientSpatialAttention` on the same feature map, fused by `DualDomainFusion`.

    `num_inputs` is the number of prior block outputs concatenated on the channel axis
    before being fed in; when `num_inputs > 1`, a 1x1 bottleneck first squeezes the
    concatenated features back down to `n_features`.
    """

    def __init__(self, n_features: int, num_inputs: int = 1):
        super().__init__()
        self.bottleneck = nn.Conv2d(n_features * num_inputs, n_features, kernel_size=1) if num_inputs > 1 else None
        self.spectral_attention = SpectralAttention(n_features)
        self.spatial_attention = EfficientSpatialAttention(n_features)
        self.fusion = DualDomainFusion(n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.bottleneck is not None:
            x = self.bottleneck(x)
        spectral_branch = self.spectral_attention(x)
        spatial_branch = self.spatial_attention(x)
        return self.fusion(x, spectral_branch, spatial_branch)


class BilinearUpsample(nn.Module):
    """Bilinear-interpolation upsampling followed by a refinement conv -- the same upsampling
    style `RCAMFusionNetwork`'s `FusionSubnet` uses (`fusion.py`), in place of the sub-pixel
    convolution (`nn.PixelShuffle`) this module used previously.

    That prior PixelShuffle-based upsampling produced a periodic checkerboard/grid pattern in the
    super-resolved abundance maps once trained against a real (not Wald-simulated) auxiliary PAN;
    ICNR initialization and a learned low-pass filter after each shuffle (both standard mitigations
    for that exact artifact) were tried directly on it but didn't fully eliminate the pattern.
    Bilinear interpolation has no periodic sub-pixel-position structure to begin with, so it can't
    reproduce that failure mode the same way.
    """

    def __init__(self, scale: int, n_features: int):
        super().__init__()
        self.scale = scale
        self.refine = nn.Conv2d(n_features, n_features, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale > 1:
            x = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        return self.refine(x)


def _upsampling_stage_factors(scale: int) -> list[int]:
    """Decomposes `scale` into a list of per-stage upsampling factors (each a power of two, or 3):
    one progressive-upsampling stage per factor. E.g. scale=4 -> [2, 2] (two x2 stages, matching
    the original SNLSR architecture), scale=2 -> [2] (a single x2 stage), scale=8 -> [2, 2, 2].
    """
    if scale == 1:
        return [1]

    remaining = scale
    factors = []
    for base in (2, 3):
        while remaining % base == 0:
            factors.append(base)
            remaining //= base
    if remaining != 1:
        raise ValueError(
            f"SNLSR only supports scale factors composed of powers of 2 and/or 3, got scale={scale}."
        )
    return sorted(factors)


def _sinusoidal_position_encoding_2d(nh: int, nw: int, dim: int, device: torch.device) -> torch.Tensor:
    """Fixed (non-learned) 2D sin/cos positional encoding over an `nh` x `nw` grid of tokens.

    Used for the outer (patch-level) tokens below: the number of patches varies with the input
    HSI's spatial size (different tile sizes across datasets/crops), so a fixed-shape learned
    positional embedding wouldn't generalize across inputs the way a formula-based one does.
    """
    if dim % 4 != 0:
        raise ValueError(f"Positional encoding dim must be divisible by 4, got {dim}.")

    dim_quarter = dim // 4
    div_term = torch.exp(torch.arange(dim_quarter, device=device).float() * (-math.log(10000.0) / dim_quarter))

    rows = torch.arange(nh, device=device).float()
    cols = torch.arange(nw, device=device).float()

    pe_row = torch.zeros(nh, dim // 2, device=device)
    pe_row[:, 0::2] = torch.sin(rows[:, None] * div_term)
    pe_row[:, 1::2] = torch.cos(rows[:, None] * div_term)

    pe_col = torch.zeros(nw, dim // 2, device=device)
    pe_col[:, 0::2] = torch.sin(cols[:, None] * div_term)
    pe_col[:, 1::2] = torch.cos(cols[:, None] * div_term)

    pe = torch.cat(
        [pe_row.unsqueeze(1).expand(nh, nw, dim // 2), pe_col.unsqueeze(0).expand(nh, nw, dim // 2)],
        dim=-1,
    )  # (nh, nw, dim)
    return pe.reshape(1, nh * nw, dim)


class TNTBlock(nn.Module):
    """One Transformer-in-Transformer block (Han et al., "Transformer in Transformer," NeurIPS
    2021), adapted here for dense per-pixel unmixing rather than the original's single
    classification token.

    - The *inner* transformer runs self-attention across the `patch_tokens` pixels of one
      spatial patch, i.e. it models local spatial-spectral correlation between nearby pixels
      (which pixels likely share a material, based on both their spectra and their proximity).
    - Each patch's inner tokens are then flattened and linearly projected into that patch's
      *outer* token, which is added into a running outer-token sequence (one token per patch).
    - The outer transformer runs self-attention across *all* patches in the image, i.e. it models
      long-range material distribution across the whole scene (the same motivation as this
      file's pixel-level `SpectralAttention`, but far cheaper: attention cost scales with the
      number of patches, not the number of pixels).
    - Unlike vanilla TNT (which only needs the final outer/class token), a dense abundance map
      needs every pixel to see the global context too, so each updated outer token is projected
      back down and added to all of its patch's inner tokens before the next block.
    """

    def __init__(self, inner_dim: int, outer_dim: int, patch_tokens: int, inner_heads: int, outer_heads: int, mlp_ratio: float):
        super().__init__()
        self.inner_layer = nn.TransformerEncoderLayer(
            d_model=inner_dim, nhead=inner_heads, dim_feedforward=int(inner_dim * mlp_ratio),
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.inner_to_outer = nn.Linear(patch_tokens * inner_dim, outer_dim)
        self.outer_layer = nn.TransformerEncoderLayer(
            d_model=outer_dim, nhead=outer_heads, dim_feedforward=int(outer_dim * mlp_ratio),
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.outer_to_inner = nn.Linear(outer_dim, inner_dim)

    def forward(self, inner_tokens: torch.Tensor, outer_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # inner_tokens: (B*N, patch_tokens, inner_dim); outer_tokens: (B, N, outer_dim)
        B, N, _ = outer_tokens.shape

        inner_tokens = self.inner_layer(inner_tokens)

        patch_summary = self.inner_to_outer(inner_tokens.reshape(B, N, -1))
        outer_tokens = self.outer_layer(outer_tokens + patch_summary)

        inner_tokens = inner_tokens + self.outer_to_inner(outer_tokens).reshape(B * N, 1, -1)
        return inner_tokens, outer_tokens


class SpatialSpectralTNTEncoder(nn.Module):
    """Encodes a HSI into per-pixel material abundances (the "spectral prior"): a non-negative,
    sum-to-one decomposition of each spectrum over `n_materials` latent endmembers.

    Replaces the original plain CNN+CBAM encoder with a spatial-spectral Transformer-in-Transformer
    (`TNTBlock`): pixel-level (inner) self-attention within each `patch_size` x `patch_size` patch
    captures local material boundaries, patch-level (outer) self-attention across the whole image
    captures long-range consistency of the same material's spectrum across the scene, at a fraction
    of the cost of full pixel-to-pixel attention (`SpectralAttention` above) since attention there
    scales with the number of patches rather than the number of pixels.

    Input spatial size need not be a multiple of `patch_size`; it's replicate-padded internally and
    the padding is cropped back off before returning.
    """

    def __init__(
        self,
        hsi_bands: int,
        n_materials: int = 16,
        patch_size: int = 4,
        inner_dim: int = 32,
        outer_dim: int = 128,
        depth: int = 2,
        inner_heads: int = 2,
        outer_heads: int = 4,
        mlp_ratio: float = 2.0,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.inner_dim = inner_dim
        self.outer_dim = outer_dim
        patch_tokens = patch_size * patch_size

        # Conv stem: a cheap 3x3 spatial-spectral embedding of each pixel's spectrum, so inner
        # tokens start with some local neighbourhood context rather than being raw per-pixel
        # spectra when the inner transformer first attends over them.
        self.stem = nn.Sequential(nn.Conv2d(hsi_bands, inner_dim, kernel_size=3, padding=1), nn.GELU())

        # Learned positional embedding for the (fixed-size) patch_size x patch_size inner grid.
        self.inner_pos = nn.Parameter(torch.zeros(1, patch_tokens, inner_dim))
        nn.init.trunc_normal_(self.inner_pos, std=0.02)

        self.outer_token_init = nn.Linear(patch_tokens * inner_dim, outer_dim)

        self.blocks = nn.ModuleList(
            [TNTBlock(inner_dim, outer_dim, patch_tokens, inner_heads, outer_heads, mlp_ratio) for _ in range(depth)]
        )

        self.head = nn.Sequential(
            nn.Conv2d(inner_dim, n_materials, kernel_size=1),
            nn.ReLU(),  # abundances cannot be negative
            nn.Softmax(dim=1),  # abundances must sum to 1 per pixel
        )

    def _patchify(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple]:
        B, D, H, W = x.shape
        P = self.patch_size
        pad_h, pad_w = (P - H % P) % P, (P - W % P) % P
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        Hp, Wp = H + pad_h, W + pad_w
        nh, nw = Hp // P, Wp // P

        x = x.view(B, D, nh, P, nw, P).permute(0, 2, 4, 3, 5, 1).reshape(B, nh * nw, P * P, D)
        return x, (H, W, nh, nw, pad_h, pad_w)

    def _unpatchify(self, x: torch.Tensor, meta: tuple) -> torch.Tensor:
        H, W, nh, nw, pad_h, pad_w = meta
        B, N, T, D = x.shape
        P = self.patch_size

        x = x.view(B, nh, nw, P, P, D).permute(0, 5, 1, 3, 2, 4).reshape(B, D, nh * P, nw * P)
        if pad_h or pad_w:
            x = x[:, :, :H, :W]
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        inner_tokens, meta = self._patchify(x)  # (B, N, patch_tokens, inner_dim)
        B, N, T, D = inner_tokens.shape
        _, _, nh, nw, _, _ = meta

        inner_tokens = (inner_tokens + self.inner_pos).reshape(B * N, T, D)
        outer_tokens = self.outer_token_init(inner_tokens.reshape(B, N, T * D))
        outer_tokens = outer_tokens + _sinusoidal_position_encoding_2d(nh, nw, self.outer_dim, x.device)

        for block in self.blocks:
            inner_tokens, outer_tokens = block(inner_tokens, outer_tokens)

        inner_tokens = inner_tokens.view(B, N, T, D)
        x = self._unpatchify(inner_tokens, meta)
        return self.head(x)


class SNLSR(SuperResolutionModel):
    """Spectral-prior-based HSI super-resolution model, fused progressively with a HR-MSI/PAN.
    """

    # Upsampling module of each stage, overridden by `SNLSRv1` (`snlsr_v1.py`) for older checkpoints
    upsample_cls = BilinearUpsample

    def __init__(
        self,
        hsi_bands: int,
        msi_bands: int,
        scale: int = 4,
        n_features: int = 64,
        n_materials: int = 16,
        weight_spectral_loss: float = 0.1,
        bicubic_skip: bool = True,
        freeze_unmixing: bool = False,
        psf_model_path: Path = None,
        srf_model_path: Path = None,
        freeze_psf: bool = False,
        freeze_srf: bool = False,
        encoder_patch_size: int = 4,
        encoder_inner_dim: int = 32,
        encoder_outer_dim: int = 128,
        encoder_depth: int = 2,
        encoder_inner_heads: int = 2,
        encoder_outer_heads: int = 4,
        pretrained_snlsr_path: Path = None,
    ):
        super().__init__()
        self.hsi_bands = hsi_bands
        self.msi_bands = msi_bands
        self.scale = scale
        self.n_features = n_features
        self.n_materials = n_materials
        self.weight_spectral_loss = weight_spectral_loss
        self.bicubic_skip = bicubic_skip
        self.psf_model_path = psf_model_path
        self.srf_model_path = srf_model_path
        self.freeze_psf = freeze_psf
        self.freeze_srf = freeze_srf

        # Initialize the psf and srf models with the provided weights, and freeze them for training.
        if srf_model_path is not None:
            self.srf_model = SRFModel.from_weights(srf_model_path, n_bands=hsi_bands)
        else:
            self.srf_model = SRFModel(n_bands=hsi_bands)
        
        if psf_model_path is not None:
            self.psf_model = AnisotropicPSFKernel.from_weights(psf_model_path)
        else:
            kernel_size = 7  # Common size for PSF kernels, but can be tuned.
            self.psf_model = AnisotropicPSFKernel(kernel_size=kernel_size)

        if freeze_srf:
            for param in self.srf_model.parameters():
                param.requires_grad = False
        if freeze_psf:
            for param in self.psf_model.parameters():
                param.requires_grad = False

        stage_factors = _upsampling_stage_factors(scale)

        pretrained_snlsr = torch.load(pretrained_snlsr_path, map_location="cpu", weights_only=False) if pretrained_snlsr_path is not None else None
        if pretrained_snlsr is not None:
            logger.info(f"Loading pretrained SNLSR weights from {pretrained_snlsr_path}.")
            self.load_state_dict(pretrained_snlsr, strict=False)

        self.spdn = SpatialSpectralTNTEncoder(
            hsi_bands=hsi_bands,
            n_materials=n_materials,
            patch_size=encoder_patch_size,
            inner_dim=encoder_inner_dim,
            outer_dim=encoder_outer_dim,
            depth=encoder_depth,
            inner_heads=encoder_inner_heads,
            outer_heads=encoder_outer_heads,
        )
        # Shared endmember decoder: reused both to reconstruct the input LR-HSI from its
        # abundances (unmixing self-supervision) and to decode the super-resolved HR abundances
        # into the HR-HSI output, embodying the paper's scale-invariant-spectra assumption.
        self.endmember = nn.Conv2d(n_materials, hsi_bands, kernel_size=1, bias=False)

        if freeze_unmixing:
            self.spdn.requires_grad_(False)
            self.endmember.requires_grad_(False)

        self.sr_head = nn.Conv2d(n_materials, n_features, kernel_size=3, padding=1)

        # One progressive-upsampling stage per factor in `stage_factors`: each stage runs 3 SSAM
        # blocks (with the same growing-concatenation pattern as the original architecture) at its
        # current resolution, then upsamples by that stage's factor. Only the last stage's upsample
        # also projects the features down to `n_materials` (the final HR abundance map).
        self.stage_shuffle_factors = []  # pixel-unshuffle factor needed to match each stage's resolution
        self.stage_msi_fusions = nn.ModuleList()
        self.stage_blocks = nn.ModuleList()
        self.stage_upsamples = nn.ModuleList()

        cumulative_scale = 1
        for stage_idx, stage_scale in enumerate(stage_factors):
            shuffle_factor = scale // cumulative_scale
            self.stage_shuffle_factors.append(shuffle_factor)
            self.stage_msi_fusions.append(
                nn.Conv2d(n_features + msi_bands * shuffle_factor**2, n_features, kernel_size=1)
            )
            self.stage_blocks.append(
                nn.ModuleList(
                    [
                        SSAM(n_features, num_inputs=1),
                        SSAM(n_features, num_inputs=2),
                        SSAM(n_features, num_inputs=3),
                    ]
                )
            )

            is_last_stage = stage_idx == len(stage_factors) - 1
            upsample_layers = [
                nn.Conv2d(n_features * 4, n_features, kernel_size=1),
                self.upsample_cls(scale=stage_scale, n_features=n_features),
            ]
            if is_last_stage:
                upsample_layers.append(nn.Conv2d(n_features, n_materials, kernel_size=3, padding=1))
            self.stage_upsamples.append(nn.Sequential(*upsample_layers))

            cumulative_scale *= stage_scale

        # Final same-resolution fusion refinement, once the abundance map has reached full HR
        # resolution and the HR-MSI no longer needs unshuffling (mirrors `RCAMFusionNetwork`'s
        # `final_subnet`, which likewise runs one more no-upsample fusion pass at the end).
        self.final_fusion = nn.Conv2d(n_materials + msi_bands, n_materials, kernel_size=3, padding=1)

    def forward(
        self,
        hsi: torch.Tensor,
        msi: torch.Tensor | None = None,
        return_abundance: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        if msi is None:
            raise ValueError("SNLSR requires an auxiliary HR-MSI/PAN image for fusion, got msi=None.")

        abundances = self.spdn(hsi)
        reconstructed_hsi = self.endmember(abundances)

        features = self.sr_head(abundances)

        for stage_idx, (blocks, upsample) in enumerate(zip(self.stage_blocks, self.stage_upsamples)):
            shuffle_factor = self.stage_shuffle_factors[stage_idx]
            shuffled_msi = F.pixel_unshuffle(msi, shuffle_factor) if shuffle_factor > 1 else msi
            features = self.stage_msi_fusions[stage_idx](torch.cat([features, shuffled_msi], dim=1))

            feat1 = blocks[0](features)
            feat2 = blocks[1](torch.cat([features, feat1], dim=1))
            feat3 = blocks[2](torch.cat([features, feat1, feat2], dim=1))

            features = upsample(torch.cat([features, feat1, feat2, feat3], dim=1))

        hr_abundances = features + self.final_fusion(torch.cat([features, msi], dim=1))

        hr_hsi = self.endmember(hr_abundances)

        if self.bicubic_skip:
            hr_hsi = hr_hsi + F.interpolate(hsi, scale_factor=self.scale, mode="bicubic", align_corners=False)

        if return_abundance:
            return hr_hsi, reconstructed_hsi, abundances, hr_abundances
        return hr_hsi, reconstructed_hsi

    def _compute_val_statistics(self, dataloader: torch.utils.data.DataLoader):
        if self._val_dataset_statistics is not None:
            return

        min_value = torch.inf
        max_value = -torch.inf

        for batch in tqdm(dataloader, total=len(dataloader), desc="Computing stats on val dataset..."):
            if "hr_hsi" in batch:
                target = batch["hr_hsi"]
            else:
                target = batch["lr_hsi"]
            min_value = min(min_value, target.min().item())
            max_value = max(max_value, target.max().item())

        self._val_dataset_statistics = {"min": min_value, "max": max_value}

    def loss(
        self,
        outputs: torch.Tensor,
        inputs: torch.Tensor,
        reconstructed_inputs: torch.Tensor,
        input_msi: torch.Tensor,
        targets: torch.Tensor | None = None,
        epoch: int = 0,
        **kwargs,
    ) -> tuple[torch.Tensor, dict]:
        """Unsupervised loss: never uses `targets` (HR-HSI ground truth) for training, only
        (optionally) for validation metrics if the dataset happens to provide it.
        """
        loss_dict = {}

        # Self-supervised unmixing reconstruction (spectral-prior consistency): the LR-HSI must be
        # recoverable from its own abundances through the shared endmember decoder.
        spatial_loss_unmixing = F.l1_loss(reconstructed_inputs, inputs)
        spectral_loss_unmixing = compute_sam_torch(reconstructed_inputs, inputs)

        # Degradation consistency (unsupervised): the HR-HSI output, degraded back down through
        # the (learned) PSF/SRF, must match the observed LR-HSI and HR-MSI it was built from.
        degraded_hsi = self.psf_model(outputs, target_size=inputs.shape[-2:])
        degraded_msi = self.srf_model(outputs)

        spatial_loss_degradation = F.l1_loss(degraded_hsi, inputs)
        spectral_loss_degradation = compute_sam_torch(degraded_hsi, inputs)
        msi_loss_degradation = F.l1_loss(degraded_msi, input_msi)

        loss = (
            spatial_loss_unmixing
            + spatial_loss_degradation
            + msi_loss_degradation
            + self.weight_spectral_loss * (spectral_loss_unmixing + spectral_loss_degradation)
        )

        loss_dict["Loss"] = loss.item()
        loss_dict["Spatial Loss (Unmixing)"] = spatial_loss_unmixing.item()
        loss_dict["Spectral Loss (Unmixing)"] = spectral_loss_unmixing.item()
        loss_dict["Spatial Loss (Degradation)"] = spatial_loss_degradation.item()
        loss_dict["Spectral Loss (Degradation)"] = spectral_loss_degradation.item()
        loss_dict["MSI Loss (Degradation)"] = msi_loss_degradation.item()

        if not self.training:
            if self._val_dataset_statistics is None:
                raise RuntimeError("Validation dataset statistics weren't computed.")

            if targets is None:
                logger.warning(
                    "No ground truth target provided for validation, we compute the metrics by "
                    "comparing the outputs spatially/spectrally degraded by the PSF/SRF models to "
                    "the input LR-HSI/HR-MSI. The obtained metrics may not be representative of the "
                    "actual performance of the model, since the degradation may not be perfect."
                )
                metrics = {
                    "PSNR(HSI)": compute_psnr_torch(degraded_hsi, inputs, max_value=self._val_dataset_statistics["max"], min_value=self._val_dataset_statistics["min"]).item(),
                    "PSNR(MSI)": compute_psnr_torch(degraded_msi, input_msi, max_value=self._val_dataset_statistics["max"], min_value=self._val_dataset_statistics["min"]).item(),
                    "SSIM(MSI)": compute_ssim_torch(degraded_msi, input_msi, max_value=self._val_dataset_statistics["max"], min_value=self._val_dataset_statistics["min"]).item(),
                    "SAM": spectral_loss_degradation.item(),
                }
            else:
                metrics = compute_metrics_torch(
                    outputs,
                    targets,
                    upsampling_ratio=self.scale,
                    max_value=self._val_dataset_statistics["max"],
                    min_value=self._val_dataset_statistics["min"],
                )
            loss_dict.update(metrics)

        return loss, loss_dict

    def train_epoch(self, optimizer: torch.optim.Optimizer, dataloader: torch.utils.data.DataLoader, epoch: int = 0) -> dict:
        self.train()

        epoch_stats = defaultdict(float)

        for batch in tqdm(dataloader, total=len(dataloader), desc=f"Training on epoch {epoch + 1}"):
            lr_hsi = batch["lr_hsi"].to(self._device)
            hr_msi = batch["hr_msi"].to(self._device)
            hr_hsi = batch["hr_hsi"].to(self._device) if "hr_hsi" in batch else None

            optimizer.zero_grad()

            sr_hsi, reconstructed_hsi = self(lr_hsi, hr_msi)

            loss, loss_dict = self.loss(sr_hsi, lr_hsi, reconstructed_hsi, hr_msi, targets=hr_hsi, epoch=epoch)
            loss.backward()

            for key, val in loss_dict.items():
                epoch_stats[key] += val

            optimizer.step()

        for key, val in epoch_stats.items():
            epoch_stats[key] = val / len(dataloader)

        return epoch_stats

    def validate(self, dataloader: torch.utils.data.DataLoader, epoch: int = 0, **kwargs) -> tuple[float, dict]:
        self.eval()

        self._compute_val_statistics(dataloader)

        epoch_stats = defaultdict(float)

        with torch.no_grad():
            for batch in tqdm(dataloader, total=len(dataloader), desc=f"Validating on epoch {epoch + 1}"):
                lr_hsi = batch["lr_hsi"].to(self._device)
                hr_msi = batch["hr_msi"].to(self._device)
                hr_hsi = batch["hr_hsi"].to(self._device) if "hr_hsi" in batch else None

                sr_hsi, reconstructed_hsi = self(lr_hsi, hr_msi)

                _, loss_dict = self.loss(sr_hsi, lr_hsi, reconstructed_hsi, hr_msi, targets=hr_hsi, epoch=epoch)

                for key, val in loss_dict.items():
                    epoch_stats[key] += val

        for key, val in epoch_stats.items():
            epoch_stats[key] = val / len(dataloader)

        return epoch_stats["Loss"], epoch_stats


class CalibrationSNLSR(SNLSR):

    def __init__(
        self,
        *args,
        band_alignment_poly_degree: int = 3,
        band_alignment_weights_path: Path = None,
        freeze_band_alignment: bool = False,
        weight_edge_ncc_loss: float = 0.1,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        if band_alignment_weights_path is not None:
            self.band_alignment = IndependentBandAlignmentModel.from_weights(
                band_alignment_weights_path, n_bands=self.hsi_bands, spatial_degree=2,
            )
        else:
            self.band_alignment = BandAlignmentModel(n_bands=self.hsi_bands, poly_degree=band_alignment_poly_degree)

        if freeze_band_alignment:
            self.band_alignment.requires_grad_(False)

        self.edge_extractor = EdgeExtractor()
        self.weight_edge_ncc_loss = weight_edge_ncc_loss

        # Only compare bands separated by at least a quarter of the spectrum for the edge-NCC
        # loss: near-neighbor bands are highly spectrally correlated and barely constrain the
        # (smooth, wavelength-polynomial) alignment curve's slope, while a genuine chromatic drift
        # is only clearly visible over a long baseline.
        margin = self.hsi_bands // 4
        self._edge_ncc_lower_end = self.hsi_bands // 2 - margin
        self._edge_ncc_upper_start = self.hsi_bands // 2 + margin

        # Cached by forward(), read by loss() -- same pattern as `_val_dataset_statistics` in the
        # base `SuperResolutionModel`.
        self._hsi_aligned = None

    def forward(
        self,
        hsi: torch.Tensor,
        msi: torch.Tensor | None = None,
        return_abundance: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        hsi_aligned = self.band_alignment(hsi)
        return *super().forward(hsi_aligned, msi, return_abundance=return_abundance), hsi_aligned

    def _compute_edge_ncc_loss(self, hsi_aligned: torch.Tensor) -> torch.Tensor:
        edges = self.edge_extractor(hsi_aligned)
        lower = edges[:, : self._edge_ncc_lower_end]
        upper = edges[:, self._edge_ncc_upper_start :]

        # Resample the long-baseline correspondence every call for stochastic full coverage of
        # the far band-pair space across training, rather than a single fixed pairing.
        perm = torch.randperm(upper.shape[1], device=hsi_aligned.device)[: lower.shape[1]]
        upper_paired = upper[:, perm]

        return edge_ncc_loss(lower, upper_paired)

    def loss(
        self,
        outputs: torch.Tensor,
        inputs: torch.Tensor,
        reconstructed_inputs: torch.Tensor,
        input_msi: torch.Tensor,
        targets: torch.Tensor | None = None,
        epoch: int = 0,
        **kwargs,
    ) -> tuple[torch.Tensor, dict]:
        hsi_aligned = kwargs.get("hsi_aligned", None)
        if hsi_aligned is None:
            raise ValueError(
                ""
            )

        loss, loss_dict = super().loss(
            outputs, hsi_aligned, reconstructed_inputs, input_msi, targets=targets, epoch=epoch, **kwargs,
        )

        edge_loss = self._compute_edge_ncc_loss(hsi_aligned)
        loss = loss + self.weight_edge_ncc_loss * edge_loss

        loss_dict["Loss"] = loss.item()
        loss_dict["Edge NCC Loss (Band Alignment)"] = edge_loss.item()

        return loss, loss_dict


    def train_epoch(self, optimizer: torch.optim.Optimizer, dataloader: torch.utils.data.DataLoader, epoch: int = 0) -> dict:
        self.train()

        epoch_stats = defaultdict(float)

        for batch in tqdm(dataloader, total=len(dataloader), desc=f"Training on epoch {epoch + 1}"):
            lr_hsi = batch["lr_hsi"].to(self._device)
            hr_msi = batch["hr_msi"].to(self._device)
            hr_hsi = batch["hr_hsi"].to(self._device) if "hr_hsi" in batch else None

            optimizer.zero_grad()

            sr_hsi, reconstructed_hsi, hsi_aligned = self(lr_hsi, hr_msi)

            loss, loss_dict = self.loss(sr_hsi, lr_hsi, reconstructed_hsi, hr_msi, targets=hr_hsi, epoch=epoch, hsi_aligned=hsi_aligned)
            loss.backward()

            for key, val in loss_dict.items():
                epoch_stats[key] += val

            optimizer.step()

        for key, val in epoch_stats.items():
            epoch_stats[key] = val / len(dataloader)

        return epoch_stats

    def validate(self, dataloader: torch.utils.data.DataLoader, epoch: int = 0, **kwargs) -> tuple[float, dict]:
        self.eval()

        self._compute_val_statistics(dataloader)

        epoch_stats = defaultdict(float)

        with torch.no_grad():
            for batch in tqdm(dataloader, total=len(dataloader), desc=f"Validating on epoch {epoch + 1}"):
                lr_hsi = batch["lr_hsi"].to(self._device)
                hr_msi = batch["hr_msi"].to(self._device)
                hr_hsi = batch["hr_hsi"].to(self._device) if "hr_hsi" in batch else None

                sr_hsi, reconstructed_hsi, hsi_aligned = self(lr_hsi, hr_msi)

                _, loss_dict = self.loss(sr_hsi, lr_hsi, reconstructed_hsi, hr_msi, targets=hr_hsi, epoch=epoch, hsi_aligned=hsi_aligned)

                for key, val in loss_dict.items():
                    epoch_stats[key] += val

        for key, val in epoch_stats.items():
            epoch_stats[key] = val / len(dataloader)

        return epoch_stats["Loss"], epoch_stats

    @override
    def inference(self, hsi: torch.Tensor, msi: torch.Tensor | None = None) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            hsi = hsi.to(self._device)
            if msi is not None:
                msi = msi.to(self._device)
            output, _, _ = self.forward(hsi, msi)
        return output
