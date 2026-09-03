"""Model performance metrics computation functions"""

from typing import Union
import math
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from torchmetrics.image import StructuralSimilarityIndexMeasure, PeakSignalNoiseRatio, ErrorRelativeGlobalDimensionlessSynthesis
from sklearn.linear_model import LinearRegression


TensorLike = Union[torch.Tensor, np.ndarray]

ssim_calculator = None
psnr_calculator = None
ergas_calculator = None

@lru_cache(maxsize=1)
def get_gaussian_kernel_2d(kernel_size: int, sigma: float, channels: int, device=None, dtype=torch.float32):
    """
    Generates a 2D Gaussian kernel to be used for low-pass filtering.
    """
    # Create a 1D Gaussian blur difference vector
    coords = torch.arange(kernel_size, device=device, dtype=dtype) - (kernel_size - 1) / 2.0
    g1d = torch.exp(-coords**2 / (2 * sigma**2))
    g1d = g1d / g1d.sum()
    
    # Convert to 2D Gaussian kernel
    g2d = torch.outer(g1d, g1d)
    
    # Reshape to (channels, 1, kernel_size, kernel_size) for depthwise convolution
    kernel = g2d.expand(channels, 1, kernel_size, kernel_size).clone()
    return kernel

def low_pass_filter_2d(img: torch.Tensor, scale_factor: int = 4, sigma: float = None) -> torch.Tensor:
    """
    Applies a Gaussian low-pass filter to an image tensor.
    
    Args:
        img (torch.Tensor): Input tensor of shape (B, C, H, W) or (C, H, W)
        scale_factor (int): The super-resolution factor (e.g., 4).
        sigma (float): Standard deviation of the Gaussian kernel. 
                       If None, it's auto-computed based on the scale factor.
    Returns:
        torch.Tensor: Low-pass filtered image of the same shape.
    """
    # Ensure 4D tensor shape (B, C, H, W)
    is_3d = len(img.shape) == 3
    if is_3d:
        img = img.unsqueeze(0)
        
    B, C, H, W = img.shape
    
    # Define sigma based on scale factor if not provided
    # Standard MTF adaptation often uses sigma = 0.425 * scale_factor or 0.5 * scale_factor
    if sigma is None:
        sigma = 0.5 * scale_factor 
        
    # Determine kernel size (odd number, generally covering 3-4 sigma)
    kernel_size = 2 * int(math.ceil(3 * sigma)) + 1
    
    # Generate the kernel
    kernel = get_gaussian_kernel_2d(kernel_size, sigma, channels=C, device=img.device, dtype=img.dtype)
    
    # Padding to keep spatial dimensions intact
    padding = kernel_size // 2
    
    # Apply depthwise convolution (groups=C ensures each channel is filtered independently)
    filtered_img = F.conv2d(img, kernel, padding=padding, groups=C)
    
    if is_3d:
        filtered_img = filtered_img.squeeze(0)
        
    return filtered_img

def uiqi_torch(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> torch.Tensor:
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
            q_z = uiqi_torch(zi, zj, window_size=window_size)
            q_x = uiqi_torch(xi, xj, window_size=window_size)
            spectral_sum = spectral_sum + torch.abs(q_z - q_x).pow(p)

    d_lambda = (spectral_sum / (n_bands * (n_bands - 1) + eps)).pow(1.0 / p)

    pan_lr = _resize_to(input_pan, input_hsi.shape[-2:])
    spatial_sum = output_hsi.new_tensor(0.0)
    for i in range(n_bands):
        zi_hr = output_hsi[:, i:i + 1, :, :]
        xi_lr = input_hsi[:, i:i + 1, :, :]
        q_hr = uiqi_torch(zi_hr, input_pan, window_size=window_size)
        q_lr = uiqi_torch(xi_lr, pan_lr, window_size=window_size)
        spatial_sum = spatial_sum + torch.abs(q_hr - q_lr).pow(q)

    d_s = (spatial_sum / (n_bands + eps)).pow(1.0 / q)

    qnr = torch.pow(torch.clamp(1.0 - d_lambda, min=0.0), alpha) * torch.pow(
        torch.clamp(1.0 - d_s, min=0.0), beta
    )
    return qnr, d_lambda, d_s


def filtered_qnr_components(
    output_hsi: torch.Tensor,
    input_hsi: torch.Tensor,
    input_pan: torch.Tensor,
    p: float = 1.0,
    q: float = 1.0,
    alpha: float = 1.0,
    beta: float = 1.0,
    window_size: int = 11,
    eps: float = 1e-10,
    scale_factor: int = 4,
    sigma: float = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute filtered QNR and its components (D_lambda, D_S)."""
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
            q_z = uiqi_torch(
                low_pass_filter_2d(zi, scale_factor, sigma),
                low_pass_filter_2d(zj, scale_factor, sigma),
                window_size=window_size
            ).clamp(min=-1.0, max=1.0)
            q_x = uiqi_torch(xi, xj, window_size=window_size).clamp(min=-1.0, max=1.0)
            spectral_sum = spectral_sum + torch.abs(q_z - q_x).pow(p)

    d_lambda = (spectral_sum / (n_bands * (n_bands - 1) + eps)).pow(1.0 / p)

    pan_lr = _resize_to(input_pan, input_hsi.shape[-2:])
    spatial_sum = output_hsi.new_tensor(0.0)
    for i in range(n_bands):
        zi_hr = output_hsi[:, i:i + 1, :, :]
        # xi_lr = input_hsi[:, i:i + 1, :, :]
        q = uiqi_torch(
            zi_hr - low_pass_filter_2d(zi_hr, scale_factor, sigma),
            input_pan - low_pass_filter_2d(input_pan, scale_factor, sigma), window_size=window_size
        )
        spatial_sum = spatial_sum + torch.abs(q).pow(q)

    d_s = (spatial_sum / (n_bands + eps)).pow(1.0 / q)

    qnr = torch.pow(torch.clamp(1.0 - d_lambda, min=0.0), alpha) * torch.pow(
        torch.clamp(1.0 - d_s, min=0.0), beta
    )
    return qnr, d_lambda, d_s


def filtered_regression_qnr_components(
    output_hsi: torch.Tensor,
    input_hsi: torch.Tensor,
    input_pan: torch.Tensor,
    p: float = 1.0,
    q: float = 1.0,
    alpha: float = 1.0,
    beta: float = 1.0,
    window_size: int = 11,
    eps: float = 1e-10,
    scale_factor: int = 4,
    sigma: float = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute filtered and regression QNR and its components (D_lambda, D_S)."""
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

    # For every band in the output, compute the gain factor and offset to regress the input_pan to match the output_hsi band
    gains = []
    offsets = []
    for i in range(output_hsi.shape[1]):
        zi = output_hsi[:, i:i + 1, :, :]
        xi = input_hsi[:, i:i + 1, :, :]
        # Compute gain and offset using least squares regression
        A = torch.cat([input_pan.view(input_pan.shape[0], -1), torch.ones(input_pan.shape[0], 1, device=input_pan.device)], dim=1)
        b = zi.view(zi.shape[0], -1)
        # Solve for [gain, offset] using least squares
        params, _ = torch.lstsq(b.t(), A.t())
        gain = params[0, :].view(-1, 1, 1, 1)
        offset = params[1, :].view(-1, 1, 1, 1)
        gains.append(gain)
        offsets.append(offset)

    # For every band, compute the regressed pan image
    regressed_pan = []
    for i in range(output_hsi.shape[1]):
        gain = gains[i]
        offset = offsets[i]
        regressed_pan.append(gain * input_pan + offset)

    regressed_pan = torch.cat(regressed_pan, dim=1)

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
            q_z = uiqi_torch(
                low_pass_filter_2d(zi, scale_factor, sigma),
                low_pass_filter_2d(zj, scale_factor, sigma),
                window_size=window_size
            )
            q_x = uiqi_torch(xi, xj, window_size=window_size)
            spectral_sum = spectral_sum + torch.abs(q_z - q_x).pow(p)

    d_lambda = (spectral_sum / (n_bands * (n_bands - 1) + eps)).pow(1.0 / p)

    pan_lr = _resize_to(input_pan, input_hsi.shape[-2:])
    spatial_sum = output_hsi.new_tensor(0.0)
    for i in range(n_bands):
        zi_hr = output_hsi[:, i:i + 1, :, :]
        # xi_lr = input_hsi[:, i:i + 1, :, :]
        q = uiqi_torch(
            zi_hr - low_pass_filter_2d(zi_hr, scale_factor, sigma),
            regressed_pan - low_pass_filter_2d(regressed_pan, scale_factor, sigma), window_size=window_size
        )
        spatial_sum = spatial_sum + torch.abs(q).pow(q)

    d_s = (spatial_sum / (n_bands + eps)).pow(1.0 / q)

    qnr = torch.pow(torch.clamp(1.0 - d_lambda, min=0.0), alpha) * torch.pow(
        torch.clamp(1.0 - d_s, min=0.0), beta
    )
    return qnr, d_lambda, d_s


def regression_qnr_components(
    output_hsi: torch.Tensor,
    input_hsi: torch.Tensor,
    input_pan: torch.Tensor,
    p: float = 1.0,
    q: float = 1.0,
    alpha: float = 1.0,
    beta: float = 1.0,
    window_size: int = 11,
    eps: float = 1e-10,
    return_sums: bool = False,
    n_jobs: int = 8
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

    input_values = input_pan.view(1, -1).cpu().numpy()
    results = output_hsi.reshape(output_hsi.shape[1], -1).cpu().numpy()

    gains, offsets = [], []
    for i in range(results.shape[0]):
        model = LinearRegression(n_jobs=8)
        model.fit(input_values.T, results[i])
        gains.append(model.coef_)
        offsets.append(model.intercept_)

    gains = np.array(gains)
    offsets = np.array(offsets)
 
    # We have the coefficients and intercepts for each band
    gains = torch.tensor(gains, device=output_hsi.device).view(1, -1, 1, 1)
    offsets = torch.tensor(offsets, device=output_hsi.device).view(1, -1, 1, 1)

    # We compute for every band a regressed pan image
    regressed_pan = (gains * input_pan) + offsets

    n_bands = output_hsi.shape[1]
    if n_bands < 2:
        raise ValueError("At least 2 spectral bands are required to compute D_lambda.")

    spectral_sums = []
    spectral_sum = output_hsi.new_tensor(0.0)
    for i in range(n_bands):
        zi = output_hsi[:, i:i + 1, :, :]
        xi = input_hsi[:, i:i + 1, :, :]
        for j in range(n_bands):
            if j == i:
                continue
            zj = output_hsi[:, j:j + 1, :, :]
            xj = input_hsi[:, j:j + 1, :, :]
            q_z = uiqi_torch(zi, zj, window_size=window_size)
            q_x = uiqi_torch(xi, xj, window_size=window_size)
            spectral_sums.append(torch.abs(q_z - q_x).item())
            spectral_sum = spectral_sum + torch.abs(q_z - q_x).pow(p)

    d_lambda = (spectral_sum / (n_bands * (n_bands - 1) + eps)).pow(1.0 / p)

    pan_lr = _resize_to(regressed_pan, input_hsi.shape[-2:])
    spatial_sums = []
    spatial_sum = output_hsi.new_tensor(0.0)
    for i in range(n_bands):
        zi_hr = output_hsi[:, i:i + 1, :, :]
        xi_lr = input_hsi[:, i:i + 1, :, :]
        q_hr = uiqi_torch(zi_hr, regressed_pan[:, i:i+1, :, :], window_size=window_size)
        q_lr = uiqi_torch(xi_lr, pan_lr[:, i:i+1, :, :], window_size=window_size)
        spatial_sum = spatial_sum + torch.abs(q_hr - q_lr).pow(q)
        spatial_sums.append(torch.abs(q_hr - q_lr).item())

    d_s = (spatial_sum / (n_bands + eps)).pow(1.0 / q)

    qnr = torch.pow(torch.clamp(1.0 - d_lambda, min=0.0), alpha) * torch.pow(
        torch.clamp(1.0 - d_s, min=0.0), beta
    )
    if return_sums:
        return qnr, d_lambda, d_s, spectral_sums, spatial_sums

    return qnr, d_lambda, d_s


def compute_psnr_torch(out: torch.Tensor, target: torch.Tensor, max_value: float, min_value: float) -> torch.Tensor:
    """Compute the PSNR between multiple images and targets using PyTorch."""
    # global psnr_calculator
    # if psnr_calculator is None:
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
    # global ssim_calculator
    # if ssim_calculator is None:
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
