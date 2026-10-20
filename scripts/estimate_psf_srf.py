"""
Finding PSF and SRF.
For the Cubert 30m dataset, we need to find the right PSF and SRF, as the pansharpening data is not derived from high-resolution HSI, but instead from a separate sensor.
"""

import argparse
from pathlib import Path
from datetime import datetime
from cubert_pansharp.io.dataset import get_dataloader
from cubert_pansharp.utils.device import load_device
from cubert_pansharp.models.metrics import compute_psnr_torch, compute_ssim_torch
from cubert_pansharp.models.degradation import AnisotropicPSFKernel, SRFModel, GaussianSRFModel

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

from tqdm import tqdm
import wandb
from skimage.transform import resize


BATCH_SIZE = 8
# Kept at 7: AnisotropicPSFKernel.from_weights() rebuilds the kernel with its default size,
# so the evaluation and the models would silently use 7 whatever is trained here.
KERNEL_SIZE = 7
LEARNING_RATE = 1e-3
FINAL_LR = 1e-4
CUDA_DEVICE_ID = 0

def get_srf_weights(srf_model: torch.nn.Module) -> torch.Tensor:
    if isinstance(srf_model, SRFModel):
        return srf_model.get_srf_weights()
    return srf_model._srf_generator()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Estimates the PSF and SRF for the CubertX20 dataset")
    parser.add_argument("data_dir", type=Path, help="Directory containing the prepared dataset with train/val splits and normalization stats")
    parser.add_argument("output_dir", type=Path, help="Directory to save the estimated PSF and SRF models and artifacts")
    parser.add_argument("--splits", type=Path, default=None, help="Optional split file (e.g. train_splits.txt) restricting the samples used for the estimation. All .mat files are used if omitted.")
    parser.add_argument("--srf_type", choices=["softmax", "gaussian"], default="softmax", help="'softmax' (SRFModel, loaded by evaluate_model.py --fallback_srf, prepare_dataset_cubertx20.py and most models) or 'gaussian' (GaussianSRFModel, used by DAEM).")
    parser.add_argument("--epochs", type=int, default=1000, help="Number of epochs (alternating SRF / PSF phases)")
    parser.add_argument("--run_name", type=str, default="PSF-SRF-Estimation", help="Weights & Biases run name")
    parser.add_argument("--no_wandb", action="store_true", help="Disable Weights & Biases logging")
    parser.add_argument("--device", type=int, default=CUDA_DEVICE_ID, help="CUDA device id")
    args = parser.parse_args() 

    N_EPOCHS = args.epochs
    T_0 = max(1, N_EPOCHS // 8)
    USE_WANDB = not args.no_wandb
    device = load_device(args.device)

    assert args.data_dir.exists(), f"Data directory {args.data_dir} does not exist."
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_loader = get_dataloader(
        root_dir=args.data_dir,
        batch_size=BATCH_SIZE,
        device=device,
        shuffle=True,
        num_workers=4,
        keep_in_memory=True,
        selected_files=args.splits,
    )
    assert len(train_loader.dataset) >= BATCH_SIZE, f"Only {len(train_loader.dataset)} samples found in {args.data_dir} (splits: {args.splits})."
    N_BANDS = train_loader.dataset[0]["lr_hsi"].shape[0]

    if USE_WANDB:
        wandb.init(
            project="cubert_pansharp",
            name=args.run_name,
            config={
                "data_dir": str(args.data_dir),
                "splits": str(args.splits),
                "srf_type": args.srf_type,
                "epochs": N_EPOCHS,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "final_learning_rate": FINAL_LR,
                "kernel_size": KERNEL_SIZE,
                "num_bands": N_BANDS
            }
        )

    srf_model = (SRFModel(N_BANDS) if args.srf_type == "softmax" else GaussianSRFModel(N_BANDS)).to(device)
    psf_model = AnisotropicPSFKernel(kernel_size=KERNEL_SIZE).to(device)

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

    try:
        for epoch in range(N_EPOCHS):
            print(f"Training epoch {epoch + 1}/{N_EPOCHS}...")
            phase = "SRF" if epoch % 2 == 0 else "PSF"
            print(f"Phase: {phase}")
            print(
                "Learning rate: "
                f"{scheduler_srf.get_last_lr()[0]:.6e} (SRF), "
                f"{scheduler_psf.get_last_lr()[0]:.6e} (PSF)"
            )


            # Save the parameters of the current epoch
            weights_srf = get_srf_weights(srf_model).cpu().detach().numpy().squeeze()
            kernel_psf = psf_model.get_kernel().cpu().detach().numpy().squeeze()
        
            output_dir_srf = args.output_dir / "srf_weights"
            output_dir_psf = args.output_dir / "psf_kernels"
            output_dir_srf.mkdir(exist_ok=True)
            output_dir_psf.mkdir(exist_ok=True)

            np.save(output_dir_srf / f"srf_weights_epoch_{epoch}.npy", weights_srf)
            np.save(output_dir_psf / f"psf_kernel_epoch_{epoch}.npy", kernel_psf)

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
                torch.save(srf_model.state_dict(), args.output_dir / "best_srf_model_ssim.pth")
                torch.save(psf_model.state_dict(), args.output_dir / "best_psf_model_ssim.pth")
            if avg_psnr > best_psnr:
                best_psnr = avg_psnr
                torch.save(srf_model.state_dict(), args.output_dir / "best_srf_model_psnr.pth")
                torch.save(psf_model.state_dict(), args.output_dir / "best_psf_model_psnr.pth")


            print(
                f"Epoch {epoch + 1} - Average MSE: {avg_mse:.6f}, Average PSNR: {avg_psnr:.6f}, Average SSIM: {avg_ssim:.6f}"
            )
            if USE_WANDB:
                wandb.log({
                    "Train/MSE": avg_mse,
                    "Train/PSNR": avg_psnr,
                    "Train/SSIM": avg_ssim,
                    "Train/Learning_Rate_SRF": scheduler_srf.get_last_lr()[0],
                    "Train/Learning_Rate_PSF": scheduler_psf.get_last_lr()[0]
                }, step=epoch + 1)
    except KeyboardInterrupt:
        print("Training interrupted by user. Saving current models...")

    if USE_WANDB:   
        wandb.finish()

    srf = get_srf_weights(srf_model).cpu().detach().numpy().squeeze()
    psf_cpu = psf_model.get_kernel().cpu().detach().numpy().squeeze()

    torch.save(srf_model.state_dict(), args.output_dir / "srf_model.pth")
    torch.save(psf_model.state_dict(), args.output_dir / "psf_model.pth")
    np.save(args.output_dir / "srf_weights.npy", srf)
    np.save(args.output_dir / "psf_kernel.npy", psf_cpu)

    # Create visualizations of the estimated SRF and PSF

    fig, axis = plt.subplots(figsize=(10, 5))

    axis.plot(srf, label="SRF Weights")
    axis.set_xlabel("Band")
    axis.set_ylabel("Weight")
    axis.set_title("Spectral Response Function")
    axis.legend()
    fig.savefig(args.output_dir / "srf_weights.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(5, 5))
    axis.imshow(psf_cpu, cmap="viridis")
    axis.set_title("Estimated PSF Kernel")

    fig.colorbar(axis.images[0], ax=axis, fraction=0.046, pad=0.04)
    fig.savefig(args.output_dir / "psf_kernel.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


    fig, axis = plt.subplots(ncols=2, figsize=(10, 5))

    batch = next(iter(train_loader))

    msi_cpu = batch["hr_msi"].cpu().detach().numpy()[0, 0]  # (H, W)
    hsi_cpu = batch["lr_hsi"].cpu().detach().numpy()[0]

    msi_cpu_downsampled = resize(msi_cpu, hsi_cpu.shape[1:], order=3)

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
    fig.savefig(args.output_dir / "ground_truth_vs_srf_prediction.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(ncols=2, figsize=(10, 5))
    axis[0].imshow(msi_cpu_downsampled, cmap="gray")
    axis[0].set_title("Ground Truth MSI")
    axis[0].axis("off")
    axis[1].imshow(pred_msi_psf_cpu, cmap="gray")
    axis[1].set_title("Predicted MSI from MSI and PSF")
    axis[1].axis("off")
    fig.savefig(args.output_dir / "ground_truth_vs_psf_prediction.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(ncols=2, figsize=(10, 5))
    axis[0].imshow(pred_msi_srf_cpu, cmap="gray")
    axis[0].set_title("Predicted MSI from HSI and SRF")
    axis[0].axis("off")
    axis[1].imshow(pred_msi_psf_cpu, cmap="gray")
    axis[1].set_title("Predicted MSI from MSI and PSF")
    axis[1].axis("off")
    fig.savefig(args.output_dir / "srf_vs_psf_prediction.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Saved model checkpoints, numpy arrays, and figures.")
