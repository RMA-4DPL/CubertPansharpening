"""Compute baseline QNR metrics over a dataset and export per-batch results to a text file."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from cubert_pansharp.io.dataset import get_dataloader
from cubert_pansharp.models import SuperResolutionModel
from cubert_pansharp.models.metrics import compute_psnr_torch, compute_sam_torch, compute_ssim_torch
from cubert_pansharp.utils.device import load_device


def uiqi(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Compute the Universal Image Quality Index (UIQI) for 4D tensors (B, C, H, W)."""
    if img1.shape != img2.shape:
        raise ValueError(f"Image shapes must match. Got {img1.shape} and {img2.shape}.")

    img1 = img1.float()
    img2 = img2.float()

    _, channels, _, _ = img1.shape
    window = torch.ones(channels, 1, window_size, window_size, device=img1.device)
    window = window / (window_size ** 2)

    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channels)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channels)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channels) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channels) - mu1_mu2

    numerator = 4 * sigma12 * mu1_mu2
    denominator = (sigma1_sq + sigma2_sq) * (mu1_sq + mu2_sq)

    eps = 1e-10
    uiqi_map = numerator / (denominator + eps)
    return uiqi_map.mean()


def _resize_to(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Resize tensor to target spatial size."""
    if x.shape[-2:] == size:
        return x

    in_h, in_w = x.shape[-2:]
    out_h, out_w = size
    if out_h < in_h or out_w < in_w:
        return F.interpolate(x, size=size, mode="area")
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def baseline_qnr_components(
    output_hsi: torch.Tensor,
    input_hsi: torch.Tensor,
    input_pan: torch.Tensor,
    p: float = 1.0,
    q: float = 1.0,
    alpha: float = 1.0,
    beta: float = 1.0,
    window_size: int = 11,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute baseline QNR and its components (D_lambda, D_S)."""
    if output_hsi.ndim != 4 or input_hsi.ndim != 4 or input_pan.ndim != 4:
        raise ValueError("All inputs must be 4D tensors with shape (B, C, H, W).")
    if output_hsi.shape[0] != input_hsi.shape[0] or output_hsi.shape[0] != input_pan.shape[0]:
        raise ValueError("Batch dimensions must match between output_hsi, input_hsi and input_pan.")
    if output_hsi.shape[1] != input_hsi.shape[1]:
        raise ValueError("output_hsi and input_hsi must have the same number of bands (channels).")
    if input_pan.shape[1] != 1:
        raise ValueError("input_pan must have one channel: shape (B, 1, H, W).")
    if p <= 0 or q <= 0:
        raise ValueError("p and q must be strictly positive.")

    output_hsi = output_hsi.float()
    input_hsi = input_hsi.float()
    input_pan = input_pan.float()

    n_bands = output_hsi.shape[1]
    if n_bands < 2:
        raise ValueError("At least 2 spectral bands are required to compute D_lambda.")

    spectral_sum = output_hsi.new_tensor(0.0)
    for i in range(n_bands):
        zi = output_hsi[:, i:i + 1, :, :]
        xi = input_hsi[:, i:i + 1, :, :]
        for j in range(n_bands):
            if j == i:
                continue
            zj = output_hsi[:, j:j + 1, :, :]
            xj = input_hsi[:, j:j + 1, :, :]
            q_z = uiqi(zi, zj, window_size=window_size)
            q_x = uiqi(xi, xj, window_size=window_size)
            spectral_sum = spectral_sum + torch.abs(q_z - q_x).pow(p)

    d_lambda = (spectral_sum / (n_bands * (n_bands - 1) + eps)).pow(1.0 / p)

    pan_lr = _resize_to(input_pan, input_hsi.shape[-2:])
    spatial_sum = output_hsi.new_tensor(0.0)
    for i in range(n_bands):
        zi_hr = output_hsi[:, i:i + 1, :, :]
        xi_lr = input_hsi[:, i:i + 1, :, :]
        q_hr = uiqi(zi_hr, input_pan, window_size=window_size)
        q_lr = uiqi(xi_lr, pan_lr, window_size=window_size)
        spatial_sum = spatial_sum + torch.abs(q_hr - q_lr).pow(q)

    d_s = (spatial_sum / (n_bands + eps)).pow(1.0 / q)

    qnr = torch.pow(torch.clamp(1.0 - d_lambda, min=0.0), alpha) * torch.pow(
        torch.clamp(1.0 - d_s, min=0.0), beta
    )
    return qnr, d_lambda, d_s


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute baseline QNR metrics over a dataset and save per-batch scores to a text file.",
    )

    parser.add_argument("--model_path", type=Path, required=True, help="Path to trained model checkpoint (.pth)")
    parser.add_argument("--data_path", type=Path, required=True, help="Path to dataset root containing .mat files")
    parser.add_argument("--splits_path", type=Path, required=True, help="Path to split file (e.g., val_splits.txt)")
    parser.add_argument("--output_txt", type=Path, default=None, help="Output path for results .txt file")
    parser.add_argument(
        "--output_png",
        type=Path,
        default=None,
        help="Optional output path for QNR distribution plot (.png). Defaults next to output_txt.",
    )
    parser.add_argument("--gpu_id", type=int, default=None, help="CUDA device ID. If omitted, auto-select best GPU.")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for dataloader")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of dataloader workers (must be >= 1)")
    parser.add_argument("--keep_in_memory", action="store_true", help="Load full dataset in memory")
    parser.add_argument("--window_size", type=int, default=11, help="UIQI local window size")
    parser.add_argument("--p", type=float, default=1.0, help="Exponent for D_lambda")
    parser.add_argument("--q", type=float, default=1.0, help="Exponent for D_S")
    parser.add_argument("--alpha", type=float, default=1.0, help="QNR exponent alpha")
    parser.add_argument("--beta", type=float, default=1.0, help="QNR exponent beta")

    args = parser.parse_args()

    assert args.model_path.exists(), f"Model checkpoint does not exist: {args.model_path}"
    assert args.data_path.exists(), f"Dataset path does not exist: {args.data_path}"
    assert args.splits_path.exists(), f"Split file does not exist: {args.splits_path}"
    assert args.batch_size > 0, "batch_size must be positive"
    assert args.num_workers >= 1, "num_workers must be >= 1"

    output_txt = args.output_txt if args.output_txt is not None else args.model_path.parent / "model_results.txt"

    output_txt.parent.mkdir(parents=True, exist_ok=True)
    output_png = args.output_png if args.output_png is not None else output_txt.with_suffix(".png")
    output_png.parent.mkdir(parents=True, exist_ok=True)

    device = load_device(args.gpu_id)
    model = SuperResolutionModel.load(args.model_path).to(device)
    model.eval()

    dataloader = get_dataloader(
        root_dir=args.data_path,
        batch_size=args.batch_size,
        device=device,
        transform_cfg=None,
        augmentation_cfg=None,
        selected_files=args.splits_path,
        keep_in_memory=args.keep_in_memory,
        shuffle=False,
        num_workers=args.num_workers,
    )

    qnr_scores: list[float] = []
    d_lambda_scores: list[float] = []
    d_s_scores: list[float] = []
    ssim_scores: list[float] = []
    psnr_lr_scores: list[float] = []
    psnr_pan_scores: list[float] = []
    sam_scores: list[float] = []

    with output_txt.open("w", encoding="utf-8") as f:
        f.write("# Baseline QNR results\n")
        f.write(f"# model_path={args.model_path}\n")
        f.write(f"# data_path={args.data_path}\n")
        f.write(f"# splits_path={args.splits_path}\n")
        f.write(f"# batch_size={args.batch_size}, num_workers={args.num_workers}, window_size={args.window_size}\n")
        f.write(f"# p={args.p}, q={args.q}, alpha={args.alpha}, beta={args.beta}\n")
        f.write("batch_idx\tqnr\td_lambda\td_s\tPSNR(PAN)\tPSNR(HSI)\tSSIM\tSAM\n")

        for batch_idx, batch in tqdm(enumerate(dataloader), total=len(dataloader), desc="Computing baseline QNR"):
            lr_hsi = batch["lr_hsi"].to(device)
            hr_msi = batch["hr_msi"].to(device)

            with torch.no_grad():
                pred_hsi = model.inference(lr_hsi, hr_msi)
                qnr, d_lambda, d_s = baseline_qnr_components(
                    pred_hsi,
                    lr_hsi,
                    hr_msi,
                    p=args.p,
                    q=args.q,
                    alpha=args.alpha,
                    beta=args.beta,
                    window_size=args.window_size,
                )

                # We perfrom degradation spatially to compare spectrally
                pred_hsi_lr = model.psf_model(pred_hsi, (lr_hsi.shape[-2], lr_hsi.shape[-1]))
                # We compute SAM and PSNR
                psnr_lr = compute_psnr_torch(pred_hsi_lr, lr_hsi, max_value=1.0, min_value=0.0).item()
                sam_score = compute_sam_torch(pred_hsi_lr, lr_hsi).item()

                # We perform degr adation spectral to compare spatially
                pred_hsi_pan = model.srf_model(pred_hsi)
                # We compute PSNR and SSIM
                psnr_pan = compute_psnr_torch(pred_hsi_pan, hr_msi, max_value=1.0, min_value=0.0).item()
                ssim_score = compute_ssim_torch(pred_hsi_pan, hr_msi, max_value=1.0, min_value=0.0).item()

            qnr_value = float(qnr.item())
            d_lambda_value = float(d_lambda.item())
            d_s_value = float(d_s.item())
            psnr_lr_value = float(psnr_lr)
            psnr_pan_value = float(psnr_pan)
            ssim_value = float(ssim_score)
            sam_value = float(sam_score)
            
            qnr_scores.append(qnr_value)
            d_lambda_scores.append(d_lambda_value)
            d_s_scores.append(d_s_value)
            psnr_lr_scores.append(psnr_lr_value)
            psnr_pan_scores.append(psnr_pan_value)
            ssim_scores.append(ssim_value)
            sam_scores.append(sam_value)

            f.write(f"{batch_idx}\t{qnr_value:.8f}\t{d_lambda_value:.8f}\t{d_s_value:.8f}\t{psnr_pan_value:.8f}\t{psnr_lr_value:.8f}\t{ssim_value:.8f}\t{sam_value:.8f}\n")

        if qnr_scores:
            mean_qnr = sum(qnr_scores) / len(qnr_scores)
            mean_d_lambda = sum(d_lambda_scores) / len(d_lambda_scores)
            mean_d_s = sum(d_s_scores) / len(d_s_scores)

            mean_psnr_lr = sum(psnr_lr_scores) / len(psnr_lr_scores)
            mean_psnr_pan = sum(psnr_pan_scores) / len(psnr_pan_scores)
            mean_ssim = sum(ssim_scores) / len(ssim_scores)
            mean_sam = sum(sam_scores) / len(sam_scores)

            f.write("\n")
            f.write(f"mean\t{mean_qnr:.8f}\t{mean_d_lambda:.8f}\t{mean_d_s:.8f}\t{mean_psnr_pan:.8f}\t{mean_psnr_lr:.8f}\t{mean_ssim:.8f}\t{mean_sam:.8f}\n")

    if qnr_scores:
        metric_distributions = [
            ("QNR [-]", np.asarray(qnr_scores, dtype=float), "tab:purple"),
            ("D_lambda [-]", np.asarray(d_lambda_scores, dtype=float), "tab:blue"),
            ("D_S [-]", np.asarray(d_s_scores, dtype=float), "tab:orange"),
            ("PSNR (PAN) [dB]", np.asarray(psnr_pan_scores, dtype=float), "tab:green"),
            ("PSNR (HSI) [dB]", np.asarray(psnr_lr_scores, dtype=float), "tab:red"),
            ("SSIM [-]", np.asarray(ssim_scores, dtype=float), "tab:brown"),
            ("SAM [rad]", np.asarray(sam_scores, dtype=float), "tab:gray"),
        ]

        n_metrics = len(metric_distributions)
        ncols = 2
        nrows = int(np.ceil(n_metrics / ncols))
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(12, 3.2 * nrows), constrained_layout=True)
        axes = np.asarray(axes).reshape(-1)

        for ax, (name, values, color) in zip(axes, metric_distributions):
            n_samples = values.size
            n_bins = min(16, max(8, int(np.sqrt(n_samples))))

            ax.hist(values, bins=n_bins, color=color, alpha=0.75, edgecolor="black", linewidth=0.6)
            ax.axvline(values.mean(), color="black", linestyle="--", linewidth=1.5, label=f"mean={values.mean():.4f}")
            ax.axvline(np.median(values), color="gray", linestyle=":", linewidth=1.5, label=f"median={np.median(values):.4f}")
            ax.set_title(f"{name} distribution (n={n_samples})")
            ax.set_ylabel("Count")
            ax.grid(True, alpha=0.25)
            ax.legend(loc="best")

        for ax in axes[n_metrics:]:
            ax.axis("off")

        last_row_start = ncols * (nrows - 1)
        for ax in axes[last_row_start:n_metrics]:
            ax.set_xlabel("Metric value")

        fig.savefig(output_png, dpi=150)
        plt.close(fig)

    print(f"Saved baseline QNR results to {output_txt}")
    if qnr_scores:
        print(f"Saved QNR distribution plot to {output_png}")
