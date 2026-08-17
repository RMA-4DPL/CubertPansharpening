"""Gram-Schmidt hyperspectral image pansharpening model."""

from collections import defaultdict
from typing import override
from omegaconf import DictConfig
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

from cubert_pansharp.models import SuperResolutionModel
from cubert_pansharp.models.metrics import compute_metrics_torch, compute_sam_torch, compute_psnr_torch, compute_ssim_torch
from cubert_pansharp.logging import get_logger

logger = get_logger()

class GramSchmidtModel(SuperResolutionModel):
    """
    Gram-Schmidt (GS) Pansharpening / Fusion method for HSI and MSI/PAN images.
    
    This is a component substitution method that:
    1. Upsamples the Low-Resolution HSI (LR-HSI) to the target HR spatial grid.
    2. Constructs a simulated intensity band (GS1) using a weighted average of HSI channels.
    3. Transforms the HSI bands into orthogonal GS components using Gram-Schmidt projection.
    4. Matches the histogram statistics of the target High-Resolution image (MSI/PAN) to GS1.
    5. Replaces GS1 with the matched HR image and performs the inverse GS transformation.
    """

    def __init__(
        self,
        scale: int = 4,
        eps: float = 1e-8,
    ):
        super(GramSchmidtModel, self).__init__()
        self.model_cfg = DictConfig({
            "name": "gram_schmidt",
            "scale": scale,
            "eps": eps,
        })
        self.scale = scale
        self.eps = eps

        # Dummy parameter to satisfy self.parameters() for device checking
        self._dummy_param = nn.Parameter(torch.empty(0))
        self.val_dataset_statistics = None

    def forward(self, lr_hsi: torch.Tensor, msi: torch.Tensor) -> torch.Tensor:
        """
        Args:
            lr_hsi: Low-Resolution Hyperspectral Image tensor [B, C_hsi, H_lr, W_lr]
            msi: High-Resolution Multispectral/Panchromatic Image tensor [B, C_msi, H_hr, W_hr]
        
        Returns:
            hr_hsi: Fused High-Resolution Hyperspectral Image tensor [B, C_hsi, H_hr, W_hr]
        """
        B, C_hsi, H_lr, W_lr = lr_hsi.shape
        _, C_msi, H_hr, W_hr = msi.shape

        # Step 0: Upsample LR-HSI to High-Resolution spatial dimension
        hsi_up = F.interpolate(
            lr_hsi, size=(H_hr, W_hr), mode="bicubic", align_corners=False
        )  # [B, C_hsi, H_hr, W_hr]

        # Process each item in batch independently
        outputs = []
        for b in range(B):
            hsi_b = hsi_up[b]  # [C_hsi, H_hr, W_hr]
            msi_b = msi[b]      # [C_msi, H_hr, W_hr]

            # Flatten spatial dimensions for vector operations: [C, N] where N = H * W
            N = H_hr * W_hr
            hsi_vec = hsi_b.reshape(C_hsi, N)
            
            # Reduce MSI to a 1-channel PAN-equivalent reference if multi-channel
            if C_msi > 1:
                pan_high = msi_b.mean(dim=0, keepdim=True).reshape(1, N)
            else:
                pan_high = msi_b.reshape(1, N)

            # --- Step 1: Simulate Low-Resolution Intensity (GS1) ---
            # GS1 is the average across all HSI spectral bands
            gs1 = hsi_vec.mean(dim=0, keepdim=True)  # [1, N]

            # Prepend GS1 to the original HSI vectors: matrix V of size [1 + C_hsi, N]
            V = torch.cat([gs1, hsi_vec], dim=0)
            num_vectors = V.shape[0]

            # --- Step 2: Forward Gram-Schmidt Orthogonalization ---
            U = torch.zeros_like(V)
            
            # Projection weights matrix stored for inverse transformation
            # alpha[i, j] stores projection coefficient of V[i] onto U[j]
            alpha = torch.zeros((num_vectors, num_vectors), device=V.device)

            for i in range(num_vectors):
                U[i] = V[i].clone()
                alpha[i, i] = 1.0
                for j in range(i):
                    dot_u_j = torch.sum(U[j] * U[j]) + self.eps
                    proj_coeff = torch.sum(V[i] * U[j]) / dot_u_j
                    alpha[i, j] = proj_coeff
                    U[i] = U[i] - proj_coeff * U[j]

            # --- Step 3: Histogram Matching and Replacement ---
            # Compute mean and standard deviation of original GS1 (U[0]) and pan_high
            mean_gs1 = torch.mean(U[0])
            std_gs1 = torch.std(U[0]) + self.eps

            mean_pan = torch.mean(pan_high)
            std_pan = torch.std(pan_high) + self.eps

            # Match high-res PAN statistics to GS1 statistics
            pan_matched = ((pan_high - mean_pan) / std_pan) * std_gs1 + mean_gs1

            # Replace U[0] (GS1) with the histogram-matched HR PAN band
            U_mod = U.clone()
            U_mod[0] = pan_matched.squeeze(0)

            # --- Step 4: Inverse Gram-Schmidt Transformation ---
            # Reconstruct V_mod = alpha @ U_mod
            V_mod = torch.matmul(alpha, U_mod)

            # Drop the simulated first band (GS1) to recover HR-HSI bands
            hsi_hr_vec = V_mod[1:]  # [C_hsi, N]

            # Reshape back to image format [C_hsi, H_hr, W_hr]
            hsi_hr_b = hsi_hr_vec.reshape(C_hsi, H_hr, W_hr)
            outputs.append(hsi_hr_b)

        # Stack batch back together [B, C_hsi, H_hr, W_hr]
        hr_hsi = torch.stack(outputs, dim=0)
        return hr_hsi

    def loss(self, output: torch.Tensor, targets: torch.Tensor | None, epoch:int = 0, **kwargs) -> tuple[torch.Tensor, dict]:
        """
        Computes the loss for unsupervised training.
        Since targets may not be available, we rely on self-supervised or proxy losses.
        """
        loss_dict = {}

        loss = F.mse_loss(output, targets) if targets is not None else torch.tensor(0.0, device=output.device)
        loss_sam = compute_sam_torch(output, targets) if targets is not None else torch.tensor(0.0, device=output.device)

        main_loss = loss + 0.1 * loss_sam
       
        # If targets are provided, compute supervised loss
        loss_dict.update({
            "Main Loss": main_loss.item(),
            "Loss (MSE)": loss.item(),
            "SAM": loss_sam.item()
        })

        if not self.training:
            if self.val_dataset_statistics is None:
                raise RuntimeError("Validation dataset statistics have not been computed.")
            
            if targets is None:
                raise Exception(
                    "No ground truth target provided for validation."
                    )

            metrics = compute_metrics_torch(targets, output, upsampling_ratio=self.scale, max_value=self.val_dataset_statistics["max"], min_value=self.val_dataset_statistics["min"])
            loss_dict.update(metrics)
        elif not self.training and targets is None:
            if self.val_dataset_statistics is None:
                raise RuntimeError("Validation dataset statistics weren't computed.")

        return loss, loss_dict

    @override
    def train_epoch(self, *args, **kwargs) -> dict:
        raise NotImplementedError("Gram-Schmidt is a non-trainable classical analytical algorithm.")

    @override
    def validate(self, dataloader: torch.utils.data.DataLoader, epoch: int = 0) -> tuple[float, dict]:
        self.eval()

        self._compute_val_statistics(dataloader)
        epoch_stats = defaultdict(float)
        
        for batch in tqdm(dataloader, total=len(dataloader), desc="Validating..."):
            input_hsi = batch["lr_hsi"].to(self._device)
            input_msi = batch["hr_msi"].to(self._device)

            target = None
            if "hr_hsi" in batch:
                target = batch["hr_hsi"].to(self._device)

            with torch.no_grad():
                output = self.forward(input_hsi, input_msi)

            _, loss_dict = self.loss(output, target, epoch=epoch, input_hsi=input_hsi, input_msi=input_msi)

            for key, value in loss_dict.items():
                epoch_stats[key] += value

        for key, val in epoch_stats.items():
            epoch_stats[key] = val / len(dataloader)

        return epoch_stats["Main Loss"], epoch_stats

    def _compute_val_statistics(self, dataloader: torch.utils.data.DataLoader):
        if self.val_dataset_statistics is not None:
            return

        min_value = torch.inf
        max_value = -torch.inf

        for batch in tqdm(
            dataloader, total=len(dataloader), desc="Computing stats on val dataset..."
        ):
            target = batch["hr_hsi"] if "hr_hsi" in batch else batch["lr_hsi"]
            min_value = min(min_value, target.min().item())
            max_value = max(max_value, target.max().item())

        self.val_dataset_statistics = {"min": min_value, "max": max_value}

    def inference(self, hsi: torch.Tensor, msi: torch.Tensor | None = None) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            hsi = hsi.to(self._device)
            if msi is not None:
                msi = msi.to(self._device)
            output = self.forward(hsi, msi)
        return output
