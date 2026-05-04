from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from cubert_pansharp.models import SuperResolutionModel
from cubert_pansharp.models.metrics import compute_metrics_torch, compute_sam_torch
from cubert_pansharp.models.degradation import AnisotropicPSFKernel, SRFModel
from cubert_pansharp.logging import get_logger

logger = get_logger()

class _SimpleCNN(nn.Module):
    """Lightweight port of the CNN from the DM-ZS reference.

    The original implementation expects two inputs and performs a learned
    upsampling followed by a few conv layers. This class keeps the same
    API (forward(hsi_up, msi)).
    """

    def __init__(self, a: int, b: int):
        super().__init__()
        # a: number of HSI bands, b: number of MSI bands
        self.conv1 = nn.Sequential(
            nn.Conv2d(a + b, 128 - b, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(128, 128 - b, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 128 - b, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
        )
        self.conv4 = nn.Sequential(nn.Conv2d(128, a, 3, 1, 1))

        # fixed coeff matrix used by the original repo for learned transposed conv
        basecoeff = torch.Tensor([[-4.63495665e-03, -3.63442646e-03,  3.84904063e-18,
                     5.76678319e-03,  1.08358664e-02,  1.01980790e-02,
                    -9.31747402e-18, -1.75033181e-02, -3.17660068e-02,
                    -2.84531643e-02,  1.85181518e-17,  4.42450253e-02,
                     7.71733386e-02,  6.70554910e-02, -2.85299239e-17,
                    -1.01548683e-01, -1.78708388e-01, -1.60004642e-01,
                     3.61741232e-17,  2.87940558e-01,  6.25431459e-01,
                     8.97067600e-01,  1.00107877e+00,  8.97067600e-01,
                     6.25431459e-01,  2.87940558e-01,  3.61741232e-17,
                    -1.60004642e-01, -1.78708388e-01, -1.01548683e-01,
                    -2.85299239e-17,  6.70554910e-02,  7.71733386e-02,
                     4.42450253e-02,  1.85181518e-17, -2.84531643e-02,
                    -3.17660068e-02, -1.75033181e-02, -9.31747402e-18,
                     1.01980790e-02,  1.08358664e-02,  5.76678319e-03,
                     3.84904063e-18, -3.63442646e-03, -4.63495665e-03]])
        coeff = torch.mm(basecoeff.T, basecoeff)
        coeff = torch.unsqueeze(coeff, 0)
        coeff = torch.unsqueeze(coeff, 0)
        # replicate per output band
        self.register_buffer("coeff", torch.repeat_interleave(coeff, a, 0))

    def _upsample_transpose(self, coeff: torch.Tensor, inputs: torch.Tensor):
        # conv_transpose2d groups over channels to perform per-channel kernel
        return F.conv_transpose2d(inputs, coeff.to(inputs.device), bias=None, stride=2, padding=22, output_padding=1, groups=inputs.shape[1])

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        # x: low-res HSI (C=a,H,W) ; y: HR MSI (C=b,H*scale,W*scale)
        x_up = self._upsample_transpose(self.coeff, x)
        x2 = torch.cat((x_up, y), 1)
        x2 = torch.cat((self.conv1(x2), y), 1)
        x2 = torch.cat((self.conv2(x2), y), 1)
        x2 = torch.cat((self.conv3(x2), y), 1)
        x3 = self.conv4(x2)
        return x3 + x_up


class DMZSGuidance(SuperResolutionModel):
    """Minimal DM-ZS wrapper implementing the simple CNN training step.

    Purpose: provide a `SuperResolutionModel`-compatible model that wraps the
    small CNN used by the DM-ZS repo's `guide_hyperpan.py`. This keeps the
    repo integration minimal while allowing reuse of the existing training
    pipeline in `scripts/train_super_resolution.py`.
    """

    def __init__(
        self,
        hsi_bands: int,
        msi_bands: int,
        scale: int = 4,
        hidden_channels: int = 128,
        num_fusion_blocks: int = 2,
        num_guidance_steps: int = 2,
        guide_channels: int = 3,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.hsi_bands = hsi_bands
        self.msi_bands = msi_bands

        # Simple CNN ported from DM-ZS
        self.cnn = _SimpleCNN(a=hsi_bands, b=msi_bands)

        self.psf = AnisotropicPSFKernel(kernel_size=7)
        self.srf = SRFModel(hsi_bands)

    def forward(self, hsi: torch.Tensor, msi: torch.Tensor):
        # Expect shapes: hsi (B,C_hsi,H,W) at LR, msi (B,C_msi, H*scale, W*scale)
        return self.cnn(hsi, msi)

    def loss(self, outputs: torch.Tensor, inputs: torch.Tensor, epoch: int = 0, **kwargs):
        # inputs here is the LR-HSI; target should be provided via kwargs['hr_hsi']
        targets = kwargs.get("hr_hsi")
        msi = kwargs.get("hr_msi")
        
        loss_dict = {}

        obtained_msi = self.srf(outputs)
        obtained_hsi = self.psf(outputs, target_size=inputs.shape[2:])

        msi_loss = F.l1_loss(obtained_msi, msi, reduction="mean")
        hsi_loss = F.l1_loss(obtained_hsi, inputs, reduction="mean")
        # target_loss = F.l1_loss(outputs, targets, reduction="mean")

        sam_loss = compute_sam_torch(obtained_hsi, inputs)

        loss_dict["MSI Loss"] = msi_loss.item()
        loss_dict["HSI Loss"] = hsi_loss.item()
        loss_dict["SAM Loss"] = sam_loss.item()
        # loss_dict["Target Loss"] = target_loss.item()

        # loss = target_loss + (0.1 * hsi_loss) + msi_loss
        loss = hsi_loss + msi_loss + (0.1 * sam_loss)

        loss_dict["Loss"] = loss.item()

        if not self.training:
            if self._val_dataset_statistics is None:
                raise RuntimeError("Validation dataset statistics weren't computed.")
            if targets is None:
                logger.warning(
                    "No ground truth target provided for validation, we compute the metrics by "
                    "comparing the outputs spatially degraded by the PSF model to the input HSI. "
                    "The obtained metrics may not be representative of the actual performance of "
                    "the model, since the degradation may not be perfect."
                )
            metrics = compute_metrics_torch(
                outputs if targets is not None else obtained_hsi,
                targets if targets is not None else inputs,
                upsampling_ratio=self.scale,
                max_value=self._val_dataset_statistics["max"],
                min_value=self._val_dataset_statistics["min"],
            )
            loss_dict.update(metrics)

        return loss, loss_dict

    def _compute_val_statistics(self, dataloader: DataLoader):
        if self._val_dataset_statistics is not None:
            return

        min_value = torch.inf
        max_value = -torch.inf

        for batch in tqdm(dataloader, total=len(dataloader), desc="Computing stats on val dataset..."):
            target = batch.get("hr_hsi", batch.get("lr_hsi"))
            min_value = min(min_value, target.min().item())
            max_value = max(max_value, target.max().item())

        self._val_dataset_statistics = {"min": min_value, "max": max_value}

    def train_epoch(self, optimizer: torch.optim.Optimizer, dataloader: DataLoader, epoch: int = 0) -> dict:
        self.train()
        epoch_stats = defaultdict(float)

        for batch in tqdm(dataloader, total=len(dataloader), desc=f"Training on epoch {epoch + 1}"):
            input_hsi = batch["lr_hsi"].to(self._device)
            input_msi = batch["hr_msi"].to(self._device)
            
            if "hr_hsi" in batch:
                target = batch.get("hr_hsi", input_hsi).to(self._device)
            else:
                target = None

            optimizer.zero_grad()
            
            outputs = self.forward(input_hsi, input_msi)
            loss, loss_dict = self.loss(outputs, input_hsi, epoch=epoch, hr_hsi=target, hr_msi=input_msi)
            
            loss.backward()
            optimizer.step()

            for key, val in loss_dict.items():
                epoch_stats[f"Train/{key}"] += val

        for key, val in epoch_stats.items():
            epoch_stats[key] = val / len(dataloader)

        return epoch_stats

    def validate(self, dataloader: DataLoader, epoch: int = 0) -> tuple[float, dict]:
        self.eval()
        self._compute_val_statistics(dataloader)

        epoch_stats = defaultdict(float)

        with torch.no_grad():
            for batch in tqdm(dataloader, total=len(dataloader), desc=f"Validating on epoch {epoch + 1}"):
                input_hsi = batch["lr_hsi"].to(self._device)
                input_msi = batch["hr_msi"].to(self._device)

                if "hr_hsi" in batch:
                    target = batch.get("hr_hsi", input_hsi).to(self._device)
                else:
                    target = None

                outputs = self.forward(input_hsi, input_msi)
                _, loss_dict = self.loss(outputs, input_hsi, epoch=epoch, hr_hsi=target, hr_msi=input_msi)

                for key, val in loss_dict.items():
                    epoch_stats[f"Val/{key}"] += val

        for key, val in epoch_stats.items():
            epoch_stats[key] = val / len(dataloader)

        return epoch_stats["Val/Loss"], epoch_stats
