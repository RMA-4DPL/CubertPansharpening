from collections import defaultdict
from pathlib import Path
from typing import override

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from cubert_pansharp.logging import get_logger
from cubert_pansharp.models import SuperResolutionModel
from cubert_pansharp.models.metrics import compute_metrics_torch, compute_sam_torch

logger = get_logger()


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, activation: nn.Module | None = None):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding),
            activation if activation is not None else nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ZeroShotGuideNet(nn.Module):
    """Predicts an RGB-like spatial guidance image from LR-HSI and MSI."""

    def __init__(self, hsi_bands: int, msi_bands: int, hidden_channels: int = 128, guide_channels: int = 3):
        super().__init__()
        self.hsi_rgb = nn.Conv2d(hsi_bands, guide_channels, kernel_size=1)
        self.msi_rgb = nn.Conv2d(msi_bands, guide_channels, kernel_size=1)
        self.net = nn.Sequential(
            ConvBlock(guide_channels * 2, hidden_channels),
            ResidualBlock(hidden_channels),
            ResidualBlock(hidden_channels),
            ConvBlock(hidden_channels, hidden_channels),
            nn.Conv2d(hidden_channels, guide_channels, kernel_size=3, padding=1),
        )

    def forward(self, hsi_up: torch.Tensor, msi: torch.Tensor) -> torch.Tensor:
        hsi_rgb = self.hsi_rgb(hsi_up)
        msi_rgb = self.msi_rgb(msi)
        guide_input = torch.cat([hsi_rgb, msi_rgb], dim=1)
        return self.net(guide_input)


class SpectralMapper(nn.Module):
    """Per-pixel MLP that maps HSI spectra to a latent spectral embedding."""

    def __init__(self, hsi_bands: int, hidden_channels: int):
        super().__init__()
        mid_channels = max(hidden_channels // 2, 16)
        self.fc1 = nn.Linear(hsi_bands, hidden_channels)
        self.fc2 = nn.Linear(hidden_channels, mid_channels)
        self.fc3 = nn.Linear(mid_channels, hidden_channels)

    def forward(self, hsi_up: torch.Tensor) -> torch.Tensor:
        batch_size, bands, height, width = hsi_up.shape
        spectra = hsi_up.permute(0, 2, 3, 1).reshape(-1, bands)
        spectra = F.gelu(self.fc1(spectra))
        spectra = F.gelu(self.fc2(spectra))
        spectra = F.gelu(self.fc3(spectra))
        return spectra.reshape(batch_size, height, width, -1).permute(0, 3, 1, 2)


class SpatialMapper(nn.Module):
    """Extracts spatial detail features from the zero-shot guidance image."""

    def __init__(self, guide_channels: int, hidden_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock(guide_channels, hidden_channels),
            ResidualBlock(hidden_channels),
            ResidualBlock(hidden_channels),
        )

    def forward(self, guide_rgb: torch.Tensor) -> torch.Tensor:
        return self.net(guide_rgb)


class NSSD(nn.Module):
    """Neural spatial-spectral decomposition inspired by DM-ZS."""

    def __init__(self, hsi_bands: int, msi_bands: int, hidden_channels: int = 64, guide_channels: int = 3):
        super().__init__()
        self.guide_net = ZeroShotGuideNet(hsi_bands, msi_bands, hidden_channels=hidden_channels * 2, guide_channels=guide_channels)
        self.spatial_mapper = SpatialMapper(guide_channels, hidden_channels)
        self.spectral_mapper = SpectralMapper(hsi_bands, hidden_channels)

    def forward(self, hsi_up: torch.Tensor, msi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        guide_rgb = self.guide_net(hsi_up, msi)
        spatial_features = self.spatial_mapper(guide_rgb)
        spectral_features = self.spectral_mapper(hsi_up)
        return guide_rgb, spatial_features, spectral_features


class IterativeFusionBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvBlock(channels, channels),
            ResidualBlock(channels),
            ResidualBlock(channels),
            ConvBlock(channels, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class DMZS(SuperResolutionModel):
    def __init__(
        self,
        hsi_bands: int,
        msi_bands: int,
        scale: int = 4,
        hidden_channels: int = 64,
        num_fusion_blocks: int = 4,
        num_guidance_steps: int = 2,
        guide_channels: int = 3,
    ):
        super().__init__()
        self.scale = scale
        self.hsi_bands = hsi_bands
        self.msi_bands = msi_bands
        self.hidden_channels = hidden_channels
        self.num_fusion_blocks = num_fusion_blocks
        self.num_guidance_steps = num_guidance_steps

        self.input_upsampler = nn.Upsample(scale_factor=scale, mode="bicubic", align_corners=False)
        self.msi_adapter = nn.Conv2d(msi_bands, guide_channels, kernel_size=1)
        self.hsi_adapter = nn.Conv2d(hsi_bands, hidden_channels, kernel_size=1)

        self.nssd = NSSD(hsi_bands=hsi_bands, msi_bands=msi_bands, hidden_channels=hidden_channels, guide_channels=guide_channels)
        fusion_in_channels = hidden_channels + hidden_channels + hidden_channels + guide_channels
        self.fusion_stem = nn.Sequential(
            nn.Conv2d(fusion_in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )
        self.context_proj = nn.Sequential(
            nn.Conv2d(hidden_channels * 3 + guide_channels, hidden_channels, kernel_size=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )
        self.fusion_blocks = nn.ModuleList([IterativeFusionBlock(hidden_channels) for _ in range(num_fusion_blocks)])
        self.guidance_blocks = nn.ModuleList([ResidualBlock(hidden_channels) for _ in range(num_guidance_steps)])
        self.output_head = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels // 2, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(hidden_channels // 2, hsi_bands, kernel_size=3, padding=1),
        )

    def _compute_val_statistics(self, dataloader: torch.utils.data.DataLoader):
        if self._val_dataset_statistics is not None:
            return

        min_value = torch.inf
        max_value = -torch.inf

        for batch in tqdm(dataloader, total=len(dataloader), desc="Computing stats on val dataset..."):
            target = batch["hr_hsi"] if "hr_hsi" in batch else batch["lr_hsi"]
            min_value = min(min_value, target.min().item())
            max_value = max(max_value, target.max().item())

        self._val_dataset_statistics = {"min": min_value, "max": max_value}

    def _forward_impl(self, hsi: torch.Tensor, msi: torch.Tensor) -> torch.Tensor:
        hsi_up = self.input_upsampler(hsi)
        msi_proj = self.msi_adapter(msi)
        hsi_proj = self.hsi_adapter(hsi_up)

        guide_rgb, spatial_features, spectral_features = self.nssd(hsi_up, msi)
        fused = torch.cat([hsi_proj, spatial_features, spectral_features, guide_rgb], dim=1)
        fused = self.fusion_stem(fused)

        for block in self.guidance_blocks:
            fused = block(fused)

        for block in self.fusion_blocks:
            fused = block(fused)

        guided_context = torch.cat([fused, hsi_proj, spatial_features, msi_proj.expand_as(guide_rgb)], dim=1)
        guided_context = self.context_proj(guided_context)
        output = self.output_head(guided_context)
        return output + hsi_up

    def loss(
        self,
        outputs: torch.Tensor,
        inputs: torch.Tensor,
        epoch: int = 0,
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        target = kwargs.get("target")
        if target is None:
            target = kwargs.get("hr_hsi")
        if target is None:
            target = inputs

        l1_loss = F.l1_loss(outputs, target)
        sam_loss = compute_sam_torch(outputs, target)
        loss = l1_loss + 0.1 * sam_loss

        loss_dict = {
            "L1 Loss": l1_loss.item(),
            "SAM Loss": sam_loss.item(),
            "Loss": loss.item(),
        }

        if not self.training:
            if self._val_dataset_statistics is None:
                raise RuntimeError("Validation dataset statistics weren't computed.")
            metrics = compute_metrics_torch(
                outputs,
                target,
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
            input_hsi = batch["lr_hsi"].to(self._device)
            input_msi = batch["hr_msi"].to(self._device)
            target = batch["hr_hsi"].to(self._device) if "hr_hsi" in batch else input_hsi

            optimizer.zero_grad()
            outputs = self._forward_impl(input_hsi, input_msi)
            loss, loss_dict = self.loss(outputs, input_hsi, epoch=epoch, target=target)
            loss.backward()
            optimizer.step()

            for key, val in loss_dict.items():
                epoch_stats[f"Train/{key}"] += val

        for key, val in epoch_stats.items():
            epoch_stats[key] = val / len(dataloader)

        return epoch_stats

    def validate(self, dataloader: torch.utils.data.DataLoader, epoch: int = 0) -> tuple[float, dict]:
        self.eval()
        self._compute_val_statistics(dataloader)

        epoch_stats = defaultdict(float)

        with torch.no_grad():
            for batch in tqdm(dataloader, total=len(dataloader), desc=f"Validating on epoch {epoch + 1}"):
                input_hsi = batch["lr_hsi"].to(self._device)
                input_msi = batch["hr_msi"].to(self._device)
                target = batch["hr_hsi"].to(self._device) if "hr_hsi" in batch else input_hsi

                outputs = self._forward_impl(input_hsi, input_msi)
                _, loss_dict = self.loss(outputs, input_hsi, epoch=epoch, target=target)

                for key, val in loss_dict.items():
                    epoch_stats[f"Val/{key}"] += val

        for key, val in epoch_stats.items():
            epoch_stats[key] = val / len(dataloader)

        return epoch_stats["Val/Loss"], epoch_stats

    def forward(self, hsi: torch.Tensor, msi: torch.Tensor):
        return self._forward_impl(hsi, msi)

    @override
    def inference(self, hsi: torch.Tensor, msi: torch.Tensor | None = None) -> torch.Tensor:
        assert msi is not None, "MSI input is required for inference"
        self.eval()
        hsi = hsi.to(self._device)
        msi = msi.to(self._device)

        with torch.no_grad():
            return self._forward_impl(hsi, msi)