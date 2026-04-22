"""Degradation models for unsupervised pansharpening/super-resolution training."""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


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
        
        # We repeat the amount of channels in the kernel to match the input image channels for convolution
        normalized_kernel = normalized_kernel.repeat(x.shape[1], 1, 1, 1)  # (C, 1, kH, kW)

        # 2. Convolve (Blurring step)
        blurred = F.conv2d(x, normalized_kernel, padding=self.kernel_size // 2, groups=x.shape[1])
        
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

    @classmethod
    def from_weights(cls, path: Path) -> "PSFModel":
        model = PSFModel()
        state_dict = torch.load(path, map_location="cpu")
        model.load_state_dict(state_dict)
        return model 

class SRFModel(nn.Module):
    def __init__(self, n_bands: int):
        super(SRFModel, self).__init__()
        # Initialize internal weights (logits)
        self.weights = nn.Parameter(torch.ones(1, n_bands, 1, 1) / n_bands)
    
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
    
    @classmethod
    def from_weights(cls, path: Path, n_bands: int) -> "SRFModel":
        model = cls(n_bands=n_bands)
        state_dict = torch.load(path, map_location="cpu")
        model.load_state_dict(state_dict)
        return model
