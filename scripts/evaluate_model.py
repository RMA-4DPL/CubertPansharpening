"""Compute baseline QNR metrics over a dataset and export per-batch results to a text file."""

import argparse
import time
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
from cubert_pansharp.models.bicubic import BicubicModel
from cubert_pansharp.models.degradation import AnisotropicPSFKernel, GaussianSRFModel, SRFModel
from cubert_pansharp.models.hysure import HySure
from cubert_pansharp.models.inr import UnsupervisedUnmixingINRNetV2, UnsupervisedUnmixingINRNetV3
from cubert_pansharp.models.snlsr import CalibrationSNLSR
from cubert_pansharp.models.metrics import compute_psnr_torch, compute_sam_torch, compute_ssim_torch, baseline_qnr_components, filtered_qnr_components, filtered_regression_qnr_components, regression_qnr_components
from cubert_pansharp.utils.device import load_device


def load_srf(path: Path, n_bands: int) -> torch.nn.Module:
    # SRFModel stores softmax logits ("weights"), GaussianSRFModel its mixture parameters ("srf_param")
    state_dict = torch.load(path, map_location="cpu")
    srf_model = GaussianSRFModel(n_bands) if "srf_param" in state_dict else SRFModel(n_bands)
    srf_model.load_state_dict(state_dict)
    return srf_model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute baseline QNR metrics over a dataset and save per-batch scores to a text file.",
    )

    parser.add_argument("--model_path", type=Path, required=True, help="Path to trained model checkpoint (.pth)")
    parser.add_argument("--data_path", type=Path, required=True, help="Path to dataset root containing .mat files")
    parser.add_argument("--splits_path", type=Path, required=True, help="Path to split file (e.g., val_splits.txt)")
    parser.add_argument("--scale_factor", type=int, default=4, help="Scale factor for pansharpening (default: 4)")
    parser.add_argument("--qnr_type", choices=["baseline", "filtered", "regression", "filtered+regression"], default="regression", help="Type of QNR computation to use (default: baseline)")
    parser.add_argument("--output_txt", type=Path, default="None", help="Output path for results .txt file")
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
    parser.add_argument("--sigma", type=float, default=None, help="Optional Gaussian filter sigma for filtered QNR")
    parser.add_argument("--wald", action="store_true", help="Use Wald's protocol for QNR computation (requires HR HSI ground truth)")
    parser.add_argument("--no_qnr", action="store_true", help="Skip QNR computation entirely (qnr/d_lambda/d_s left as NaN); useful when only inference time or reference-based metrics matter")
    parser.add_argument("--fallback_psf", type=Path, default=None, help="Path to a standalone PSF model checkpoint, used for degradation when the loaded model has no psf_model attribute (e.g. classical baselines) and --wald is not set")
    parser.add_argument("--fallback_srf", type=Path, default=None, help="Path to a standalone SRF model checkpoint, used for degradation when the loaded model has no srf_model attribute (e.g. classical baselines) and --wald is not set")
    parser.add_argument("--eval_psf", type=Path, default=None, help="Path to a frozen PSF checkpoint used for degradation for every method, overriding the model's own psf_model and --fallback_psf (only used when --wald is not set)")
    parser.add_argument("--eval_srf", type=Path, default=None, help="Path to a frozen SRF checkpoint (SRFModel or GaussianSRFModel) used for degradation for every method, overriding the model's own srf_model and --fallback_srf (only used when --wald is not set)")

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

    fallback_psf_model = None
    if args.fallback_psf is not None:
        fallback_psf_model = AnisotropicPSFKernel.from_weights(args.fallback_psf).to(device)
        fallback_psf_model.eval()

    fallback_srf_model = None  # lazily built once the number of HSI bands is known from the first batch

    eval_psf_model = None
    if args.eval_psf is not None:
        eval_psf_model = AnisotropicPSFKernel.from_weights(args.eval_psf).to(device)
        eval_psf_model.eval()

    eval_srf_model = None  # lazily built once the number of HSI bands is known from the first batch

    if args.wald and (args.eval_psf is not None or args.eval_srf is not None):
        print("WARNING: --eval_psf/--eval_srf are ignored for samples with a ground truth when --wald is set.")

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
    l1_scores: list[float] = []
    mse_scores: list[float] = []
    inference_ms_scores: list[float] = []
    spectral_sums_all: list[list[float]] = []
    spatial_sums_all: list[list[float]] = []

    with output_txt.open("w", encoding="utf-8") as f:
        f.write("# Baseline QNR results\n")
        f.write(f"# model_path={args.model_path}\n")
        f.write(f"# data_path={args.data_path}\n")
        f.write(f"# splits_path={args.splits_path}\n")
        f.write(f"# batch_size={args.batch_size}, num_workers={args.num_workers}, window_size={args.window_size}\n")
        f.write(f"# p={args.p}, q={args.q}, alpha={args.alpha}, beta={args.beta}\n")
        f.write(f"# scale_factor={args.scale_factor}\n")
        f.write(f"# eval_psf={args.eval_psf}, eval_srf={args.eval_srf}, fallback_psf={args.fallback_psf}, fallback_srf={args.fallback_srf}\n")
        f.write("batch_idx\tqnr\td_lambda\td_s\tPSNR(PAN)\tPSNR(HSI)\tSSIM\tSAM\tL1-Loss\tMSE\tInference(ms)\n")

        for batch_idx, batch in tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Computing {args.qnr_type} QNR"):
            lr_hsi = batch["lr_hsi"].to(device)
            hr_msi = batch["hr_msi"].to(device)

            hr_hsi = None
            if args.wald and "hr_hsi" in batch:
                hr_hsi = batch["hr_hsi"].to(device)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_start_time = time.perf_counter()

            if isinstance(model, BicubicModel):
                with torch.no_grad():
                    pred_hsi = model(lr_hsi)
            elif isinstance(model, HySure):
                pred_hsi = model.inference(lr_hsi, hr_msi)
            elif isinstance(model, UnsupervisedUnmixingINRNetV2):
                print("Inference with test adaptation")
                pred_hsi = model.inference(lr_hsi, hr_msi, adapt=True)
            elif isinstance(model, UnsupervisedUnmixingINRNetV3):
                print("Inference with test adaptation")
                pred_hsi = model.inference(lr_hsi, hr_msi, adapt=True)
            elif isinstance(model, CalibrationSNLSR):
                print("Inference with band alignment.")
                pred_hsi = model.inference(lr_hsi, hr_msi)
                # We use the band aligned HSI as reference for QNR computation
                lr_hsi = model.band_alignment(lr_hsi)
            else:
                pred_hsi = model.inference(lr_hsi, hr_msi)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_ms_value = (time.perf_counter() - inference_start_time) * 1000.0

            pred_hsi = pred_hsi.to(dtype=lr_hsi.dtype)

            with torch.no_grad():
                spectral_sums, spatial_sums = None, None
                if args.no_qnr:
                    qnr = torch.tensor(float("nan"))
                    d_lambda = torch.tensor(float("nan"))
                    d_s = torch.tensor(float("nan"))
                elif args.qnr_type == "baseline":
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
                elif args.qnr_type == "filtered":
                    qnr, d_lambda, d_s = filtered_qnr_components(
                        pred_hsi,
                        lr_hsi,
                        hr_msi,
                        p=args.p,
                        q=args.q,
                        alpha=args.alpha,
                        beta=args.beta,
                        window_size=args.window_size,
                        sigma=args.sigma,
                    )
                elif args.qnr_type == "regression":
                    qnr, d_lambda, d_s, spectral_sums, spatial_sums = regression_qnr_components(
                        pred_hsi,
                        lr_hsi,
                        hr_msi,
                        p=args.p,
                        q=args.q,
                        alpha=args.alpha,
                        beta=args.beta,
                        window_size=args.window_size,
                        return_sums=True,
                    )
                elif args.qnr_type == "filtered+regression":
                    qnr, d_lambda, d_s = filtered_regression_qnr_components(
                        pred_hsi,
                        lr_hsi,
                        hr_msi,
                        p=args.p,
                        q=args.q,
                        alpha=args.alpha,
                        beta=args.beta,
                        window_size=args.window_size,
                        sigma=args.sigma,
                    )
                else:
                    raise ValueError(f"Invalid qnr_type: {args.qnr_type}.")
                
                if spectral_sums is not None:
                    spectral_sums_all.append(spectral_sums)
                if spatial_sums is not None:
                    spatial_sums_all.append(spatial_sums)

                l1_score = None
                mse_score = None

                if hr_hsi is None:
                    if eval_psf_model is not None:
                        psf_model = eval_psf_model
                    elif hasattr(model, "psf_model"):
                        psf_model = model.psf_model
                    else:
                        assert fallback_psf_model is not None, f"{type(model).__name__} has no psf_model; provide --fallback_psf"
                        psf_model = fallback_psf_model

                    if args.eval_srf is not None:
                        if eval_srf_model is None:
                            eval_srf_model = load_srf(args.eval_srf, n_bands=pred_hsi.shape[1]).to(device)
                            eval_srf_model.eval()
                        srf_model = eval_srf_model
                    elif hasattr(model, "srf_model"):
                        srf_model = model.srf_model
                    else:
                        assert args.fallback_srf is not None, f"{type(model).__name__} has no srf_model; provide --fallback_srf"
                        if fallback_srf_model is None:
                            fallback_srf_model = load_srf(args.fallback_srf, n_bands=pred_hsi.shape[1]).to(device)
                            fallback_srf_model.eval()
                        srf_model = fallback_srf_model

                    # We perfrom degradation spatially to compare spectrally
                    pred_hsi_lr = psf_model(pred_hsi, (lr_hsi.shape[-2], lr_hsi.shape[-1]))
                    # We compute SAM and PSNR
                    psnr_lr = compute_psnr_torch(pred_hsi_lr, lr_hsi, max_value=1.0, min_value=0.0).item()
                    sam_score = compute_sam_torch(pred_hsi_lr, lr_hsi).item()

                    # We perform degr adation spectral to compare spatially
                    pred_hsi_pan = srf_model(pred_hsi)
                    # We compute PSNR and SSIM
                    psnr_pan = compute_psnr_torch(pred_hsi_pan, hr_msi, max_value=1.0, min_value=0.0).item()
                    ssim_score = compute_ssim_torch(pred_hsi_pan, hr_msi, max_value=1.0, min_value=0.0).item()

                else:
                    psnr = compute_psnr_torch(pred_hsi, hr_hsi, max_value=1.0, min_value=0.0).item()
                    ssim_score = compute_ssim_torch(pred_hsi, hr_hsi, max_value=1.0, min_value=0.0).item()
                    sam_score = compute_sam_torch(pred_hsi, hr_hsi).item()
                    psnr_pan = psnr_lr = psnr
                    l1_score = F.l1_loss(pred_hsi, hr_hsi).item()
                    mse_score = F.mse_loss(pred_hsi, hr_hsi).item()

            qnr_value = float(qnr.item())
            d_lambda_value = float(d_lambda.item())
            d_s_value = float(d_s.item())
            psnr_lr_value = float(psnr_lr)
            psnr_pan_value = float(psnr_pan)
            ssim_value = float(ssim_score)
            sam_value = float(sam_score)
            l1_score = float(l1_score) if l1_score is not None else None
            mse_score = float(mse_score) if mse_score is not None else None

            
            qnr_scores.append(qnr_value)
            d_lambda_scores.append(d_lambda_value)
            d_s_scores.append(d_s_value)
            psnr_lr_scores.append(psnr_lr_value)
            psnr_pan_scores.append(psnr_pan_value)
            ssim_scores.append(ssim_value)
            sam_scores.append(sam_value)
            inference_ms_scores.append(inference_ms_value)

            if l1_score is not None:
                l1_scores.append(l1_score)
            if mse_score is not None:
                mse_scores.append(mse_score)

            f.write(f"{batch_idx}\t{qnr_value:.8f}\t{d_lambda_value:.8f}\t{d_s_value:.8f}\t{psnr_pan_value:.8f}\t{psnr_lr_value:.8f}\t{ssim_value:.8f}\t{sam_value:.8f}\t{l1_score if l1_score else 0.0:.8f}\t{mse_score if mse_score else 0.0:.8f}\t{inference_ms_value:.4f}\n")

        if qnr_scores:
            mean_qnr = sum(qnr_scores) / len(qnr_scores)
            mean_d_lambda = sum(d_lambda_scores) / len(d_lambda_scores)
            mean_d_s = sum(d_s_scores) / len(d_s_scores)

            mean_psnr_lr = sum(psnr_lr_scores) / len(psnr_lr_scores)
            mean_psnr_pan = sum(psnr_pan_scores) / len(psnr_pan_scores)
            mean_ssim = sum(ssim_scores) / len(ssim_scores)
            mean_sam = sum(sam_scores) / len(sam_scores)
            mean_l1 = sum(l1_scores) / len(l1_scores) if l1_scores else None
            mean_mse = sum(mse_scores) / len(mse_scores) if mse_scores else None
            mean_inference_ms = sum(inference_ms_scores) / len(inference_ms_scores)

            f.write("\n")
            f.write(f"mean\t{mean_qnr:.8f}\t{mean_d_lambda:.8f}\t{mean_d_s:.8f}\t{mean_psnr_pan:.8f}\t{mean_psnr_lr:.8f}\t{mean_ssim:.8f}\t{mean_sam:.8f}\t{mean_l1 if mean_l1 is not None else 0.0:.8f}\t{mean_mse if mean_mse is not None else 0.0:.8f}\t{mean_inference_ms:.4f}\n")

    if qnr_scores:
        metric_distributions = [
            ("QNR [-]", np.asarray(qnr_scores, dtype=float), "tab:purple"),
            ("D_lambda [-]", np.asarray(d_lambda_scores, dtype=float), "tab:blue"),
            ("D_S [-]", np.asarray(d_s_scores, dtype=float), "tab:orange"),
            ("PSNR (PAN) [dB]", np.asarray(psnr_pan_scores, dtype=float), "tab:green"),
            ("PSNR (HSI) [dB]", np.asarray(psnr_lr_scores, dtype=float), "tab:red"),
            ("SSIM [-]", np.asarray(ssim_scores, dtype=float), "tab:brown"),
            ("SAM [rad]", np.asarray(sam_scores, dtype=float), "tab:gray"),
            ("L1 Loss", np.asarray(l1_scores, dtype=float), "tab:olive"),
            ("MSE", np.asarray(mse_scores, dtype=float), "tab:cyan"),
            ("Inference Time [ms]", np.asarray(inference_ms_scores, dtype=float), "tab:pink"),
        ]

        n_metrics = len(metric_distributions)
        ncols = 2
        nrows = int(np.ceil(n_metrics / ncols))
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(12, 3.2 * nrows), constrained_layout=True)
        axes = np.asarray(axes).reshape(-1)

        for ax, (name, values, color) in zip(axes, metric_distributions):
            finite_values = values[np.isfinite(values)]
            n_samples = finite_values.size

            if n_samples == 0:
                ax.set_title(f"{name} distribution (no finite values)")
                ax.axis("off")
                continue

            n_bins = min(16, max(8, int(np.sqrt(n_samples))))

            ax.hist(finite_values, bins=n_bins, color=color, alpha=0.75, edgecolor="black", linewidth=0.6)
            ax.axvline(finite_values.mean(), color="black", linestyle="--", linewidth=1.5, label=f"mean={finite_values.mean():.4f}")
            ax.axvline(np.median(finite_values), color="gray", linestyle=":", linewidth=1.5, label=f"median={np.median(finite_values):.4f}")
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

    if spectral_sums_all:
        spectral_sums_all = np.array([np.asarray(sums, dtype=float) for sums in spectral_sums_all])
        spatial_sums_all = np.array([np.asarray(sums, dtype=float) for sums in spatial_sums_all])

        output_path_sums = output_txt.with_name(output_txt.stem + "_spectral_spatial_sums.npz")
        np.save(output_path_sums, {"spectral_sums": spectral_sums_all, "spatial_sums": spatial_sums_all})
        print(f"Saved spectral and spatial sums to {output_path_sums}")

    print(f"Saved baseline QNR results to {output_txt}")
    if qnr_scores:
        print(f"Saved QNR distribution plot to {output_png}")
