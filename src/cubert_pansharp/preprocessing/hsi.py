"""HSI Datacube preprocessing utilities."""
import numpy as np
from scipy.interpolate import interp1d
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

def cubert_x20_srf():
    # 1. Define Cubert X20 Spectral Parameters
    start_wl = 350
    step_wl = 4
    num_bands = 164
    cubert_wavelengths = np.arange(num_bands) * step_wl + start_wl

    # 2. Standard CIE 1931 Color Matching Functions (Sampled every 5nm)
    # Wavelengths (nm): 380, 385, ... 780
    cie_wl = np.arange(380, 785, 5)
    
    # Standard Observer x_bar, y_bar, z_bar values
    x_bar = np.array([0.0014, 0.0022, 0.0042, 0.0076, 0.0143, 0.0232, 0.0435, 0.0739, 0.1344, 0.2339, 
                      0.3483, 0.3483, 0.3362, 0.2908, 0.1971, 0.1124, 0.0579, 0.0272, 0.0117, 0.0054, 
                      0.002, 0.0009, 0.0003, 0.0001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 
                      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 
                      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 
                      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 
                      0.0, 0.0, 0.0])[:len(cie_wl)] # Truncated for example
    
    # Note: In a production environment, use a full CSV of the 1931 CMFs.
    # For this script, we interpolate based on the standard CIE curves.
    # Placeholder for Y and Z (Human luminosity and blue response)
    y_bar = np.exp(-0.5 * ((cie_wl - 555) / 45)**2) # Gaussian approximation for Y
    z_bar = np.exp(-0.5 * ((cie_wl - 445) / 35)**2) * 1.5 # Gaussian approximation for Z
    x_bar = np.exp(-0.5 * ((cie_wl - 595) / 50)**2) + 0.3 * np.exp(-0.5 * ((cie_wl - 440) / 20)**2)

    # 3. Interpolate CIE functions to Cubert Wavelengths
    # Fill value is 0.0 for wavelengths outside the visible range (350-380 and 780-1002)
    fx = interp1d(cie_wl, x_bar, bounds_error=False, fill_value=0.0)
    fy = interp1d(cie_wl, y_bar, bounds_error=False, fill_value=0.0)
    fz = interp1d(cie_wl, z_bar, bounds_error=False, fill_value=0.0)

    X = fx(cubert_wavelengths)
    Y = fy(cubert_wavelengths)
    Z = fz(cubert_wavelengths)

    # 4. Define XYZ to sRGB Matrix (Linear)
    # This matrix converts CIE XYZ values to Linear RGB
    xyz_to_rgb = np.array([
        [ 3.2406, -1.5372, -0.4986],
        [-0.9689,  1.8758,  0.0415],
        [ 0.0557, -0.2040,  1.0570]
    ])

    # 5. Build the final 164x3 matrix
    # Matrix multiplication: [164x3] = [164x3] * [3x3]
    xyz_matrix = np.vstack((X, Y, Z)).T
    srf = np.dot(xyz_matrix, xyz_to_rgb.T)

    # Normalize the matrix so the max value is 1 (optional)
    if np.max(srf) > 0:
        srf = srf / np.max(srf)

    srf = srf.T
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
