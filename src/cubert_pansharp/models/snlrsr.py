"""Single-HSI super-resolution model proposed in:

Qian Hu, Xinya Wang, Junjun Jiang, Xiao-Ping Zhang, and Jiayi Ma, "Exploring the
spectral prior for hyperspectral image super-resolution," IEEE Transactions on
Image Processing, vol. 33, pp. 5260-5272, 2024.

Reference implementation: https://github.com/HuQ1an/SNLSR/

The model estimates a HR-HSI from a single LR-HSI (no auxiliary MSI/PAN is used),
relying on the "spectral prior" that a scene's endmember spectra are scale-invariant:
a shared 1x1 conv (`endmember`) decodes both the LR abundances (for a self-supervised
unmixing reconstruction) and the super-resolved HR abundances (for the SR output) back
into radiance. Only the per-pixel abundance maps are super-resolved spatially.
"""

from pathlib import Path
import math
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from cubert_pansharp.models import SuperResolutionModel
from cubert_pansharp.models.cbam import CBAMBlock
from cubert_pansharp.models.metrics import compute_metrics_torch, compute_sam_torch
from cubert_pansharp.models.degradation import SRFModel, AnisotropicPSFKernel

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


class PixelShuffleUpsample(nn.Sequential):
    """Sub-pixel convolution upsampling, supporting any power-of-two scale or a scale of 3."""

    def __init__(self, scale: int, n_features: int):
        layers = []
        if scale & (scale - 1) == 0:  # power of two (scale == 1 yields an empty/identity module)
            for _ in range(int(math.log2(scale))):
                layers.append(nn.Conv2d(n_features, 4 * n_features, kernel_size=3, padding=1))
                layers.append(nn.PixelShuffle(2))
        elif scale == 3:
            layers.append(nn.Conv2d(n_features, 9 * n_features, kernel_size=3, padding=1))
            layers.append(nn.PixelShuffle(3))
        else:
            raise NotImplementedError(f"Unsupported upsampling scale: {scale}. Must be a power of two, or 3.")
        super().__init__(*layers)


def _split_scale_for_two_stage_upsampling(scale: int) -> tuple[int, int]:
    """Splits `scale` into two per-stage sub-scales (each a power of two, or 3) for the network's
    two progressive-upsampling stages, balancing them as evenly as possible so the split matches
    the original x4 SNLSR architecture (2x then 2x) when `scale` is a perfect square of one of
    these bases, and otherwise delays as much upsampling as possible to the second stage.
    """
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

    stage1, stage2 = 1, 1
    for factor in sorted(factors, reverse=True):
        if stage2 <= stage1:
            stage2 *= factor
        else:
            stage1 *= factor
    return stage1, stage2


class SpectralPriorEncoder(nn.Module):
    """Encodes a HSI into per-pixel material abundances (the "spectral prior"): a non-negative,
    sum-to-one decomposition of each spectrum over `n_materials` latent endmembers."""

    def __init__(self, hsi_bands: int, n_materials: int = 16):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(hsi_bands, n_materials * 8, kernel_size=3, padding=1),
            CBAMBlock(n_materials * 8, ratio=4),
            nn.Tanh(),
            nn.Conv2d(n_materials * 8, n_materials * 4, kernel_size=3, padding=1),
            CBAMBlock(n_materials * 4, ratio=4),
            nn.Tanh(),
            nn.Conv2d(n_materials * 4, n_materials * 2, kernel_size=3, padding=1),
            CBAMBlock(n_materials * 2, ratio=4),
            nn.Tanh(),
            nn.Conv2d(n_materials * 2, n_materials, kernel_size=1),
            nn.ReLU(),  # abundances cannot be negative
            nn.Softmax(dim=1),  # abundances must sum to 1 per pixel
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class SNLSR(SuperResolutionModel):
    """Spectral-prior-based HSI super-resolution model.
    """

    def __init__(
        self,
        hsi_bands: int,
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
    ):
        super().__init__()
        self.hsi_bands = hsi_bands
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

        stage1_scale, stage2_scale = _split_scale_for_two_stage_upsampling(scale)

        self.spdn = SpectralPriorEncoder(hsi_bands=hsi_bands, n_materials=n_materials)
        # Shared endmember decoder: reused both to reconstruct the input LR-HSI from its
        # abundances (unmixing self-supervision) and to decode the super-resolved HR abundances
        # into the HR-HSI output, embodying the paper's scale-invariant-spectra assumption.
        self.endmember = nn.Conv2d(n_materials, hsi_bands, kernel_size=1, bias=False)

        if freeze_unmixing:
            self.spdn.requires_grad_(False)
            self.endmember.requires_grad_(False)

        self.sr_head = nn.Conv2d(n_materials, n_features, kernel_size=3, padding=1)

        self.block1 = SSAM(n_features, num_inputs=1)
        self.block2 = SSAM(n_features, num_inputs=2)
        self.block3 = SSAM(n_features, num_inputs=3)

        self.block4 = SSAM(n_features, num_inputs=1)
        self.block5 = SSAM(n_features, num_inputs=2)
        self.block6 = SSAM(n_features, num_inputs=3)

        self.upsample_stage1 = nn.Sequential(
            nn.Conv2d(n_features * 4, n_features, kernel_size=1),
            PixelShuffleUpsample(scale=stage1_scale, n_features=n_features),
        )
        self.upsample_stage2 = nn.Sequential(
            nn.Conv2d(n_features * 4, n_features, kernel_size=1),
            PixelShuffleUpsample(scale=stage2_scale, n_features=n_features),
            nn.Conv2d(n_features, n_materials, kernel_size=3, padding=1),
        )

    def forward(
        self,
        hsi: torch.Tensor,
        msi: torch.Tensor | None = None,
        return_abundance: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        abundances = self.spdn(hsi)
        reconstructed_hsi = self.endmember(abundances)

        features = self.sr_head(abundances)
        feat1 = self.block1(features)
        feat2 = self.block2(torch.cat([features, feat1], dim=1))
        feat3 = self.block3(torch.cat([features, feat1, feat2], dim=1))

        intermediate = self.upsample_stage1(torch.cat([features, feat1, feat2, feat3], dim=1))

        feat4 = self.block4(intermediate)
        feat5 = self.block5(torch.cat([intermediate, feat4], dim=1))
        feat6 = self.block6(torch.cat([intermediate, feat4, feat5], dim=1))

        hr_abundances = self.upsample_stage2(torch.cat([intermediate, feat4, feat5, feat6], dim=1))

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
            target = batch["hr_hsi"]
            min_value = min(min_value, target.min().item())
            max_value = max(max_value, target.max().item())

        self._val_dataset_statistics = {"min": min_value, "max": max_value}

    def loss(
        self,
        outputs: torch.Tensor,
        targets: torch.Tensor,
        inputs: torch.Tensor,
        reconstructed_inputs: torch.Tensor,
        epoch: int = 0,
        **kwargs,
    ) -> tuple[torch.Tensor, dict]:
        loss_dict = {}

        spatial_loss_sr = F.l1_loss(outputs, targets)
        spatial_loss_unmixing = F.l1_loss(reconstructed_inputs, inputs)
        spectral_loss_sr = compute_sam_torch(outputs, targets)
        spectral_loss_unmixing = compute_sam_torch(reconstructed_inputs, inputs)

        loss = (spatial_loss_sr + spatial_loss_unmixing) + self.weight_spectral_loss * (
            spectral_loss_sr + spectral_loss_unmixing
        )

        loss_dict["Loss"] = loss.item()
        loss_dict["Spatial Loss (SR)"] = spatial_loss_sr.item()
        loss_dict["Spatial Loss (Unmixing)"] = spatial_loss_unmixing.item()
        loss_dict["Spectral Loss (SR)"] = spectral_loss_sr.item()
        loss_dict["Spectral Loss (Unmixing)"] = spectral_loss_unmixing.item()

        if not self.training:
            if self._val_dataset_statistics is None:
                raise RuntimeError("Validation dataset statistics weren't computed.")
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
            hr_hsi = batch["hr_hsi"].to(self._device)

            optimizer.zero_grad()

            sr_hsi, reconstructed_hsi = self(lr_hsi)

            loss, loss_dict = self.loss(sr_hsi, hr_hsi, lr_hsi, reconstructed_hsi, epoch=epoch)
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
                hr_hsi = batch["hr_hsi"].to(self._device)

                sr_hsi, reconstructed_hsi = self(lr_hsi)

                _, loss_dict = self.loss(sr_hsi, hr_hsi, lr_hsi, reconstructed_hsi, epoch=epoch)

                for key, val in loss_dict.items():
                    epoch_stats[key] += val

        for key, val in epoch_stats.items():
            epoch_stats[key] = val / len(dataloader)

        return epoch_stats["Loss"], epoch_stats
