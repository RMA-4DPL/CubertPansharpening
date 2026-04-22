"""Model performance metrics computation functions"""

from typing import Union

import numpy as np
import torch
from torchmetrics.image import StructuralSimilarityIndexMeasure, PeakSignalNoiseRatio, ErrorRelativeGlobalDimensionlessSynthesis


TensorLike = Union[torch.Tensor, np.ndarray]

ssim_calculator = None
psnr_calculator = None
ergas_calculator = None

def compute_psnr_torch(out: torch.Tensor, target: torch.Tensor, max_value: float, min_value: float) -> torch.Tensor:
    """Compute the PSNR between multiple images and targets using PyTorch."""
    global psnr_calculator
    if psnr_calculator is None:
        psnr_calculator = PeakSignalNoiseRatio(data_range=max_value - min_value).to(out.device)
    return psnr_calculator(out, target).mean()



def compute_sam_torch(out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dot_product = torch.sum(out * target, dim=1)
    norm_out = torch.norm(out, dim=1) + 1e-4
    norm_target = torch.norm(target, dim=1) + 1e-4
    sam = torch.acos(dot_product / (norm_out * norm_target))
    return torch.mean(sam)


def compute_rmse_torch(out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Root mean square error, the square root of MSE using PyTorch."""
    return torch.sqrt(torch.mean((out - target) ** 2))


def compute_ssim_torch(out: torch.Tensor, target: torch.Tensor, max_value: float, min_value: float) -> torch.Tensor:
    """Structural Similarity Index (SSIM) using PyTorch."""
    global ssim_calculator
    if ssim_calculator is None:
        ssim_calculator = StructuralSimilarityIndexMeasure(data_range=max_value - min_value).to(out.device)
    return ssim_calculator(out, target).mean()


def compute_ergas_torch(out: torch.Tensor, target: torch.Tensor, upsampling_ratio: int) -> torch.Tensor:
    """Relative Dimensionless Global Error in Synthesis (ERGAS) using PyTorch."""
    global ergas_calculator
    if ergas_calculator is None:
        ergas_calculator = ErrorRelativeGlobalDimensionlessSynthesis(ratio=upsampling_ratio).to(out.device)
    out = out.clamp(min=0, max=1)  # Ensure values are
    target = target.clamp(min=0, max=1)  # Ensure values are in [0, 1] range
    return ergas_calculator(out, target)

def img_2d_mat(x_true, x_pred):
    """
    # 将三维的多光谱图像转为2位矩阵
    :param x_true: (H, W, C)
    :param x_pred: (H, W, C)
    :return: a matrix which shape is (C, H * W)
    """
    h, w, c = x_true.shape
    x_true, x_pred = x_true.astype(np.float32), x_pred.astype(np.float32)
    x_mat = np.zeros((c, h * w), dtype=np.float32)
    y_mat = np.zeros((c, h * w), dtype=np.float32)
    for i in range(c):
        x_mat[i] = x_true[:, :, i].reshape((1, -1))
        y_mat[i] = x_pred[:, :, i].reshape((1, -1))
    return x_mat, y_mat

def compute_ergas(x_pred_batch, x_true_batch, ratio):
    """
    Calculate ERGAS, ERGAS offers a global indication of the quality of fused image.The ideal value is 0.
    :param x_true:
    :param x_pred:
    :param ratio: 上采样系数
    :return:
    """
    x_true_batch = x_true_batch.detach().cpu().numpy().transpose(0, 2, 3, 1)
    x_pred_batch = x_pred_batch.detach().cpu().numpy().transpose(0, 2, 3, 1)

    ergas = 0
    for i in range(x_pred_batch.shape[0]):
        x_true = x_true_batch[i]
        x_pred = x_pred_batch[i]

        x_true, x_pred = img_2d_mat(x_true=x_true, x_pred=x_pred)
        sum_ergas = 0
        for i in range(x_true.shape[0]):
            vec_x = x_true[i]
            vec_y = x_pred[i]
            err = vec_x - vec_y
            r_mse = np.mean(np.power(err, 2))
            # tmp = r_mse / (np.mean(vec_x)**2)
            tmp = r_mse
            sum_ergas += tmp
        ergas += (100 / ratio) * np.sqrt(sum_ergas / x_true.shape[0])
    return ergas / x_pred_batch.shape[0]


def compute_metrics_torch(
    out: torch.Tensor,
    target: torch.Tensor,
    upsampling_ratio: int,
    max_value: float,
    min_value: float,
) -> dict:
    return {
        "PSNR": compute_psnr_torch(out, target, max_value, min_value).item(),
        "SAM": compute_sam_torch(out, target).item(),
        "RMSE": compute_rmse_torch(out, target).item(),
        "SSIM": compute_ssim_torch(out, target, max_value, min_value).item(),
        # "ERGAS": compute_ergas_torch(out + 0.5, target + 0.5, upsampling_ratio).item(),
    }
