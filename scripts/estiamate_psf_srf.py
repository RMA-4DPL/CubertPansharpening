# # Finding PSF and SRF
# 
# For the Cubert 30m dataset, we need to find the right PSF and SRF, as the pansharpening data is not derived from high-resolution HSI, but instead from a separate sensor.


from pathlib import Path
from datetime import datetime
from cubert_pansharp.io.dataset import get_dataloader
from cubert_pansharp.utils.device import load_device
from cubert_pansharp.models.metrics import compute_psnr_torch, compute_ssim_torch
from cubert_pansharp.logging import get_logger

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

from tqdm import tqdm
import wandb
from skimage.transform import resize

logger = get_logger()

class PSFModel(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super(PSFModel, self).__init__()
        self.kernel_size = kernel_size
        # The PSF should be spatially invariant (one kernel for the whole image)
        # We use a single-channel 2D convolution to represent the blur
        self.psf_layer = nn.Conv2d(
            in_channels=1, 
            out_channels=1, 
            kernel_size=kernel_size, 
            padding=kernel_size // 2, 
            bias=False
        )
        
        # Initialize with a Gaussian-like or Uniform blur
        nn.init.constant_(self.psf_layer.weight, 1.0 / (kernel_size**2))
        
    def forward(self, x, target_size):
        """
        x: High resolution image (N, 1, H, W)
        target_size: (h, w) of the low resolution image
        """
        # 1. Apply physical constraint (Non-negativity + Sum-to-one)
        # PSF kernels must sum to 1 to preserve global illumination
        weight_abs = F.relu(self.psf_layer.weight)
        normalized_kernel = weight_abs / (weight_abs.sum() + 1e-8)
        
        # 2. Convolve (Blurring step)
        blurred = F.conv2d(x, normalized_kernel, padding=self.kernel_size // 2)
        
        # 3. Downsample (Bicubic sampling)
        # This matches the sensor decimation process
        downsampled = F.interpolate(
            blurred, 
            size=target_size, 
            mode='bicubic', 
            align_corners=False
        )
        
        return downsampled

    def get_kernel(self):
        weight_abs = F.relu(self.psf_layer.weight)
        return weight_abs / (weight_abs.sum() + 1e-8)
    

class SRFModel(nn.Module):
    def __init__(self, num_bands: int):
        super(SRFModel, self).__init__()
        # Initialize internal weights (logits)
        self.weights = nn.Parameter(torch.ones(1, num_bands, 1, 1) / num_bands)
    
    def forward(self, x):
        """
        x: HSI image (N, C, h, w)
        """
        # Softmax ensures non-negativity AND sum-to-one across the channel dimension (dim=1)
        normalized_srf = F.softmax(self.weights, dim=1)
        
        # Apply the SRF using 2D convolution logic
        return F.conv2d(x, normalized_srf)

    def get_srf_weights(self):
        # Return the actual physical weights used in the forward pass
        return F.softmax(self.weights, dim=1).view(-1)

if __name__ == "__main__":

    data_dir = Path.home() / "ssd/UniBwM/cubert_scenario_30m/data/"
    output_dir = (
        Path(__file__).resolve().parents[1]
        / "outputs"
        / "psf_srf_estimation"
        / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving PSF/SRF estimation artifacts to {output_dir}")

    N_EPOCHS = 1000
    BATCH_SIZE = 8
    N_BANDS = 164
    KERNEL_SIZE = 7
    LEARNING_RATE = 1e-3
    FINAL_LR = 1e-4
    T_0 = N_EPOCHS // 40


    device = load_device()

    train_loader = get_dataloader(
        root_dir=data_dir,
        batch_size=BATCH_SIZE,
        device=device,
        shuffle=True,
        num_workers=4
    )

    wandb.init(
        project="cubert-pansharp",
        name="PSF-SRF-Estimation",
        config={
            "epochs": N_EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "final_learning_rate": FINAL_LR,
            "kernel_size": KERNEL_SIZE,
            "num_bands": N_BANDS
        }
    )


    srf_model = SRFModel(N_BANDS).to(device)
    psf_model = PSFModel(kernel_size=KERNEL_SIZE).to(device)

    opt_srf = torch.optim.Adam(srf_model.parameters(), lr=LEARNING_RATE)
    opt_psf = torch.optim.Adam(psf_model.parameters(), lr=LEARNING_RATE)

    scheduler_srf = CosineAnnealingWarmRestarts(
        opt_srf, 
        T_0=T_0, 
        T_mult=1,
        eta_min=FINAL_LR
    )
    scheduler_psf = CosineAnnealingWarmRestarts(
        opt_psf,
        T_0=T_0,
        T_mult=1,
        eta_min=FINAL_LR
    )

    best_ssim = -np.inf
    best_psnr = -np.inf

    for epoch in range(N_EPOCHS):
        logger.info(f"Training epoch {epoch + 1}/{N_EPOCHS}...")
        phase = "SRF" if epoch % 2 == 0 else "PSF"
        logger.info(f"Phase: {phase}")
        logger.info(
            "Learning rate: "
            f"{scheduler_srf.get_last_lr()[0]:.6e} (SRF), "
            f"{scheduler_psf.get_last_lr()[0]:.6e} (PSF)"
        )

        active_model = srf_model if phase == "SRF" else psf_model
        active_optimizer = opt_srf if phase == "SRF" else opt_psf

        mse_scores = []
        psnr_scores = []
        ssim_scores = []

        for batch in tqdm(train_loader):
            hsi = batch["lr_hsi"].to(device)  # (N, C, h, w)
            msi = batch["hr_msi"].to(device)   # (N, 1, H, W)

            active_optimizer.zero_grad()

            if phase == "SRF":
                with torch.no_grad():
                    target = psf_model(msi, target_size=hsi.shape[2:])  # (N, 1, h, w)
                pred = srf_model(hsi)  # (N, 1, h, w)
                loss = F.mse_loss(pred, target)

            else:
                with torch.no_grad():
                    target = srf_model(hsi)  # (N, 1, h, w)

                pred = psf_model(msi, target_size=hsi.shape[2:])  # (N, 1, h, w)
                loss = F.mse_loss(pred, target)

            mse_scores.append(loss.item())
            psnr = compute_psnr_torch(pred, target, max_value=1.0, min_value=0.0)
            psnr_scores.append(psnr.item())
            ssim = compute_ssim_torch(pred, target, max_value=1.0, min_value=0.0)
            ssim_scores.append(ssim.item())

            loss.backward()
            active_optimizer.step()

            if phase == "SRF":
                scheduler_srf.step()
            else:
                scheduler_psf.step()

        avg_mse = sum(mse_scores) / len(mse_scores)
        avg_psnr = sum(psnr_scores) / len(psnr_scores)
        avg_ssim = sum(ssim_scores) / len(ssim_scores)

        if avg_ssim > best_ssim:
            best_ssim = avg_ssim
            torch.save(srf_model.state_dict(), output_dir / "best_srf_model_ssim.pth")
            torch.save(psf_model.state_dict(), output_dir / "best_psf_model_ssim.pth")
        if avg_psnr > best_psnr:
            best_psnr = avg_psnr
            torch.save(srf_model.state_dict(), output_dir / "best_srf_model_psnr.pth")
            torch.save(psf_model.state_dict(), output_dir / "best_psf_model_psnr.pth")

        # Save the parameters of the current epoch
        weights_srf = srf_model.get_srf_weights().cpu().detach().numpy().squeeze()
        kernel_psf = psf_model.get_kernel().cpu().detach().numpy().squeeze()
        np.save(output_dir / "srf_weights" / f"srf_weights_epoch_{epoch}.npy", weights_srf)
        np.save(output_dir / "psf_kernels" / f"psf_kernel_epoch_{epoch}.npy", kernel_psf)

        logger.info(
            f"Epoch {epoch + 1} - Average MSE: {avg_mse:.6f}, Average PSNR: {avg_psnr:.6f}, Average SSIM: {avg_ssim:.6f}"
        )
        wandb.log({
            "Train/MSE": avg_mse,
            "Train/PSNR": avg_psnr,
            "Train/SSIM": avg_ssim,
            "Train/Learning_Rate_SRF": scheduler_srf.get_last_lr()[0],
            "Train/Learning_Rate_PSF": scheduler_psf.get_last_lr()[0]
        }, step=epoch + 1)


    wandb.finish()

    srf = srf_model.get_srf_weights().cpu().detach().numpy()
    psf_cpu = psf_model.get_kernel().cpu().detach().numpy().squeeze()

    torch.save(srf_model.state_dict(), output_dir / "srf_model.pth")
    torch.save(psf_model.state_dict(), output_dir / "psf_model.pth")
    np.save(output_dir / "srf_weights.npy", srf)
    np.save(output_dir / "psf_kernel.npy", psf_cpu)

    fig, axis = plt.subplots(figsize=(10, 5))

    axis.plot(srf, label="SRF Weights")
    axis.set_xlabel("Band")
    axis.set_ylabel("Weight")
    axis.set_title("Spectral Response Function")
    axis.legend()
    fig.savefig(output_dir / "srf_weights.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(5, 5))
    axis.imshow(psf_cpu, cmap="viridis")
    axis.set_title("Estimated PSF Kernel")

    fig.colorbar(axis.images[0], ax=axis, fraction=0.046, pad=0.04)
    fig.savefig(output_dir / "psf_kernel.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


    fig, axis = plt.subplots(ncols=2, figsize=(10, 5))

    batch = next(iter(train_loader))

    msi_cpu = batch["hr_msi"].cpu().detach().numpy()[0, 0]  # (H, W)
    hsi_cpu = batch["lr_hsi"].cpu().detach().numpy()[0]

    msi_cpu_downsampled = resize(msi_cpu, (100, 100), order=3)

    with torch.no_grad():
        pred_msi_psf = psf_model(batch["hr_msi"].to(device), target_size=batch["lr_hsi"].shape[2:])
        pred_msi_srf = srf_model(batch["lr_hsi"].to(device))

    pred_msi_psf_cpu = pred_msi_psf.cpu().detach().numpy()[0, 0]  # (h, w)
    pred_msi_srf_cpu = pred_msi_srf.cpu().detach().numpy()[0, 0]  # (h, w)

    axis[0].imshow(msi_cpu_downsampled, cmap="gray")
    axis[0].set_title("Ground Truth MSI")
    axis[0].axis("off")
    axis[1].imshow(pred_msi_srf_cpu, cmap="gray")
    axis[1].set_title("Predicted MSI from HSI and SRF")
    axis[1].axis("off")
    fig.savefig(output_dir / "ground_truth_vs_srf_prediction.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(ncols=2, figsize=(10, 5))
    axis[0].imshow(msi_cpu_downsampled, cmap="gray")
    axis[0].set_title("Ground Truth MSI")
    axis[0].axis("off")
    axis[1].imshow(pred_msi_psf_cpu, cmap="gray")
    axis[1].set_title("Predicted MSI from MSI and PSF")
    axis[1].axis("off")
    fig.savefig(output_dir / "ground_truth_vs_psf_prediction.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(ncols=2, figsize=(10, 5))
    axis[0].imshow(pred_msi_srf_cpu, cmap="gray")
    axis[0].set_title("Predicted MSI from HSI and SRF")
    axis[0].axis("off")
    axis[1].imshow(pred_msi_psf_cpu, cmap="gray")
    axis[1].set_title("Predicted MSI from MSI and PSF")
    axis[1].axis("off")
    fig.savefig(output_dir / "srf_vs_psf_prediction.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    logger.info("Saved model checkpoints, numpy arrays, and figures.")
