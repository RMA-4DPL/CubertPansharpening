"""HSI Datacube preprocessing utilities."""
import numpy as np
import torch
import torch.nn.functional as F

def default_srf(n_bands: int = 164) -> np.ndarray:
    """Returns a default spectral response function for the 20x HSI image."""
    x = np.linspace(0, n_bands, n_bands)
    centers = [n_bands/6, n_bands/2, 5*n_bands/6]
    std_dev = 20  # Adjust this parameter as needed
    srf = np.array([
        np.exp(-0.5 * ((x - centers[0]) / std_dev) ** 2),
        np.exp(-0.5 * ((x - centers[1]) / std_dev) ** 2),
        np.exp(-0.5 * ((x - centers[2]) / std_dev) ** 2)
    ])
    srf = srf / srf.sum(axis=1, keepdims=True)  # Normalize each row to sum to 1
    return srf


def hsi_to_rgb(hsi_image: np.ndarray, srf: np.ndarray = default_srf()) -> np.ndarray:
    """Convert a N-band HSI image to RGB from the spectral response function.

    Args:
        hsi_image (np.ndarray): Input HSI image with shape (height, width, num_bands).
        srf (np.ndarray): Spectral response function with shape (3, num_bands).
    """
    assert hsi_image.shape[2] == srf.shape[1], f"Number of bands in HSI image ({hsi_image.shape[2]}) must match SRF ({srf.shape[1]})."

    # Reshape HSI image to (height*width, num_bands) for matrix multiplication
    height, width, num_bands = hsi_image.shape
    hsi_reshaped = hsi_image.reshape(-1, num_bands)
    # Perform matrix multiplication to get RGB values
    rgb_reshaped = hsi_reshaped @ srf.T
    # Reshape back to (height, width, 3)
    rgb_image = rgb_reshaped.reshape(height, width, 3)
    return rgb_image

def apply_psf_torch(hsi_image: torch.Tensor, srf: torch.Tensor, downsample_factor: int = 2) -> torch.Tensor:
    """Apply the point spread function and downsample."""
    # hsi_image shape: (N, C, H, W)
    # psf shape: (1, C, K, K) where K is the size of the kernel
    _, c, _, _ = hsi_image.shape

    hsi_image = F.conv2d(hsi_image, srf[0].unsqueeze(1), padding=srf.shape[-1]//2, groups=c)  # Apply PSF
    hsi_image = F.interpolate(hsi_image, scale_factor=1/downsample_factor, mode='bicubic')  # Downsample

    return hsi_image

def apply_srf_torch(hsi_image: torch.Tensor, srf: torch.Tensor) -> torch.Tensor:
    """Apply the spectral response function to convert HSI to MSI."""
    # hsi_image shape: (N, C, H, W)
    # srf shape: (N, 1, C)

    n, c, h, w = hsi_image.shape
    hsi_image = hsi_image.permute(1, 0, 2, 3).reshape(c, -1).T  # Shape: (H*W*N, C)

    msi_image = hsi_image @ srf[0].T  # Shape: (H*W*N, 1)
    msi_image = msi_image.reshape(n, h, w, 1).permute(0, 3, 1, 2)  # Shape: (N, 1, H, W)

    return msi_image
