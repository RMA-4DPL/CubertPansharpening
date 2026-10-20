"""
Recovers the SRF of a synthetic Wald dataset (generated without --keep_pan).
In that case the PAN is an exact linear combination of the HR-HSI bands (msi = gt @ srf),
so the SRF is recovered in closed form with non-negative least squares instead of being learned.
The fixed Wald PSF of prepare_dataset_cubertx20.py is saved next to it, so both evaluation operators are available.
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from scipy.io import loadmat
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls
from tqdm import tqdm

from cubert_pansharp.models.degradation import AnisotropicPSFKernel, SRFModel

# Same values as the PSF used to generate the LR-HSI in prepare_dataset_cubertx20.py
WALD_PSF = dict(kernel_size=7, lambda_1=1.5, lambda_2=1.5, theta=0.0)
SOFTMAX_EPS = 1e-12  # log(0) is not representable by the softmax parametrisation of SRFModel


def read_split(path: Path) -> list[str]:
    with path.open("r") as f:
        return [line.strip() for line in f if line.strip()]


def load_pair(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = loadmat(path)
    gt = data["gt"].astype(np.float64)  # (H, W, C)
    msi = data["msi"].astype(np.float64).squeeze()  # (H, W)
    assert gt.shape[:2] == msi.shape, f"{path.name}: gt {gt.shape} and msi {msi.shape} are not on the same grid"
    return gt.reshape(-1, gt.shape[-1]), msi.reshape(-1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recovers the SRF between gt and msi of a synthetic Wald dataset with NNLS")
    parser.add_argument("data_dir", type=Path, help="Wald dataset directory (.mat files with 'gt' and 'msi')")
    parser.add_argument("output_dir", type=Path, help="Directory to save the recovered SRF and the fixed Wald PSF")
    parser.add_argument("--train_splits", type=Path, required=True, help="Split file of the samples used for the fit")
    parser.add_argument("--val_splits", type=Path, required=True, help="Split file of the samples used to report the residual")
    args = parser.parse_args()

    assert args.data_dir.exists(), f"Data directory {args.data_dir} does not exist."
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_files = [args.data_dir / name for name in read_split(args.train_splits) if (args.data_dir / name).exists()]
    val_files = [args.data_dir / name for name in read_split(args.val_splits) if (args.data_dir / name).exists()]
    assert train_files, f"No file of {args.train_splits} found in {args.data_dir}"

    # Accumulate the normal equations over every pixel of the train split: G = X^T X, b = X^T y
    gram, rhs = None, None
    for path in tqdm(train_files, desc="Accumulating normal equations"):
        x, y = load_pair(path)
        if gram is None:
            gram = np.zeros((x.shape[1], x.shape[1]))
            rhs = np.zeros(x.shape[1])
        gram += x.T @ x
        rhs += x.T @ y

    # ||Xw - y||^2 = ||Rw - R^-T b||^2 + const with G = R^T R, so NNLS runs on a (C, C) system.
    # A tiny ridge keeps the Cholesky factorisation stable, the HSI bands being highly correlated.
    gram += np.eye(gram.shape[0]) * 1e-10 * np.trace(gram)
    upper = cholesky(gram, lower=False)
    srf, _ = nnls(upper, solve_triangular(upper, rhs, trans="T"), maxiter=100 * gram.shape[0])

    print(f"Sum of the recovered SRF weights: {srf.sum():.6f} (SRFModel renormalises it to 1)")
    if abs(srf.sum() - 1.0) > 1e-3:
        print("WARNING: the recovered SRF does not sum to 1, the saved SRFModel will be a rescaled version of it.")

    srf_model = SRFModel(n_bands=srf.shape[0])
    with torch.no_grad():
        srf_model.weights.copy_(torch.from_numpy(np.log(srf / srf.sum() + SOFTMAX_EPS)).view(1, -1, 1, 1))
    psf_model = AnisotropicPSFKernel(**WALD_PSF)

    # Residual of the SRFModel actually saved, on samples unseen by the fit
    max_errors, rms_errors = [], []
    for path in tqdm(val_files, desc="Validating"):
        x, y = load_pair(path)
        with torch.no_grad():
            pred = srf_model(torch.from_numpy(x.T.reshape(1, x.shape[1], -1, 1)).float()).numpy().reshape(-1)
        max_errors.append(np.abs(pred - y).max())
        rms_errors.append(np.sqrt(np.mean((pred - y) ** 2)))
    if val_files:
        print(f"Validation on {len(val_files)} samples: max abs error {max(max_errors):.3e}, mean RMS error {np.mean(rms_errors):.3e}")

    torch.save(srf_model.state_dict(), args.output_dir / "srf_model.pth")
    torch.save(psf_model.state_dict(), args.output_dir / "psf_model.pth")
    np.save(args.output_dir / "srf_weights.npy", srf_model.get_srf_weights().detach().numpy())

    with (args.output_dir / "recovery_report.txt").open("w") as f:
        f.write(f"data_dir={args.data_dir}\ntrain_splits={args.train_splits} ({len(train_files)} samples)\n")
        f.write(f"val_splits={args.val_splits} ({len(val_files)} samples)\nsrf_sum={srf.sum():.8f}\n")
        if val_files:
            f.write(f"val_max_abs_error={max(max_errors):.6e}\nval_mean_rms_error={np.mean(rms_errors):.6e}\n")
        f.write(f"psf={WALD_PSF}\n")

    fig, axis = plt.subplots(figsize=(10, 5))
    axis.plot(srf_model.get_srf_weights().detach().numpy(), label="Recovered SRF")
    axis.set_xlabel("Band")
    axis.set_ylabel("Weight")
    axis.set_title("Spectral Response Function (NNLS)")
    axis.legend()
    fig.savefig(args.output_dir / "srf_weights.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved srf_model.pth, psf_model.pth and the report to {args.output_dir}")
