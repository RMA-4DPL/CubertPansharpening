"""Degradation models for unsupervised pansharpening/super-resolution training."""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

def _decimate_with_fixed_phase(x: torch.Tensor, target_size: tuple[int, int], phase: int = 0) -> torch.Tensor:
    h_t, w_t = target_size
    h, w = x.shape[-2], x.shape[-1]

    if h % h_t == 0 and w % w_t == 0:
        sy = h // h_t
        sx = w // w_t
        if sy == sx:
            s = sy
            # fixed-grid sampling (phase 0 or s//2; keep same everywhere)
            y0 = max(0, min(phase, s - 1))
            out = x[:, :, y0::s, y0::s]
            return out[:, :, :h_t, :w_t]

    # fallback when ratio is not integer
    return F.interpolate(x, size=target_size, mode="area")

class AnisotropicPSFKernel(nn.Module):
    def __init__(
            self,
            kernel_size: int = 7,
            lambda_1: float = 1.5,
            lambda_2: float = 1.5,
            theta: float = 0.0
        ):
        super(AnisotropicPSFKernel, self).__init__()
        self.kernel_size = kernel_size

        self.lambda_1 = nn.Parameter(torch.tensor([lambda_1]))
        self.lambda_2 = nn.Parameter(torch.tensor([lambda_2]))
        self.theta = nn.Parameter(torch.tensor([theta]))

    def get_kernel(self):
        # 1. Create a coordinate grid [-k/2, k/2]
        ax = torch.linspace(-(self.kernel_size // 2), self.kernel_size // 2, self.kernel_size)
        # Use .to(device) to ensure grid is on the same device as parameters
        device = self.lambda_1.device

        ax = ax.to(device)
        yy, xx = torch.meshgrid(ax, ax, indexing='ij')
        xy = torch.stack([xx.flatten(), yy.flatten()], dim=0) # [2, kernel_size^2]

        # 2. Construct Rotation Matrix R(θ)
        cos_t = torch.cos(self.theta)
        sin_t = torch.sin(self.theta)
        R = torch.stack([
            torch.cat([cos_t, -sin_t]),
            torch.cat([sin_t, cos_t])
        ]).reshape(2, 2)

        # 3. Construct Covariance Matrix Σ = R * diag(λ1, λ2) * R^T
        # We use softplus/abs to ensure λ > 0 (physical constraint)
        L = torch.diag(torch.cat([torch.abs(self.lambda_1), torch.abs(self.lambda_2)]))
        Sigma = R @ L @ R.t()

        # 4. Compute Kernel K ∝ exp(-0.5 * x^T * Σ^-1 * x)
        # Instead of inverting Sigma directly, we use the property that 
        # Sigma^-1 = R * diag(1/λ1, 1/λ2) * R^T
        diagonal_values = torch.cat([1.0 / (torch.abs(self.lambda_1) + 1e-8), 
                             1.0 / (torch.abs(self.lambda_2) + 1e-8)])
        L_inv = torch.diag_embed(diagonal_values)

        Sigma_inv = R @ L_inv @ R.t()

        # x^T * Sigma_inv * x calculation for all points in the grid
        # result shape: [kernel_size^2]
        quad_form = torch.sum(xy * (Sigma_inv @ xy), dim=0)
        kernel = torch.exp(-0.5 * quad_form)
        
        # Reshape to 2D and Normalize (Sum to 1)
        kernel = kernel.reshape(self.kernel_size, self.kernel_size)
        kernel = kernel / (kernel.sum() + 1e-8)
        
        return kernel
    
    def forward(self, x, target_size):
        """
        x: High resolution image (N, C, H, W)
        target_size: (h, w) of the low resolution image
        """
        kernel = self.get_kernel()
        
        # Format kernel for group convolution: (C, 1, k, k)
        kernel = kernel.view(1, 1, self.kernel_size, self.kernel_size)
        kernel = kernel.repeat(x.shape[1], 1, 1, 1)

        # 1. Blur using the generated anisotropic kernel
        # Padding is set to half kernel size to keep spatial dimensions before interpolation
        padding = self.kernel_size // 2
        blurred = F.conv2d(x, kernel, padding=padding, groups=x.shape[1])

        # 2. Downsample (Bicubic decimation)
        # downsampled = F.interpolate(
        #     blurred, 
        #     size=target_size, 
        #     mode='bicubic', 
        #     align_corners=False
        # )
        downsampled = _decimate_with_fixed_phase(blurred, target_size=target_size, phase=0)

        return downsampled

    @classmethod
    def from_weights(cls, path: Path) -> "AnisotropicPSFKernel":
        model = cls()
        state_dict = torch.load(path, map_location="cpu")
        model.load_state_dict(state_dict)
        return model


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
        # downsampled = F.interpolate(
        #     blurred, 
        #     size=target_size, 
        #     mode='bicubic', 
        #     align_corners=False
        # )
        downsampled = _decimate_with_fixed_phase(blurred, target_size=target_size, phase=0)
        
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


class GaussianSRFModel(nn.Module):
    def __init__(self,
                 n_bands: int,
                 factors: int = 3,
                 bands_msi: int = 1,
                 ):
        super(GaussianSRFModel, self).__init__()
        self.n_bands = n_bands
        self.n_bands_msi = bands_msi

        # Mixture of gaussians with K components (factors) for every MSI band.
        # There are two parameters (mean, variance) for each guassian component.
        self.srf_param = nn.Parameter(torch.rand(bands_msi, factors, 2) * n_bands)

    def forward(self, Z: torch.Tensor):
        """
        :param Z: [batchsize, bands, block_height, block_width]
        :return:
        """
        Z = Z.permute(0, 2, 3, 1)  # Convert to [N, H, W, C] for convolution logic

        self.SRF = self._srf_generator()
        Y_r = torch.matmul(Z, self.SRF)

        return Y_r.permute(0, 3, 1, 2)  # Convert back to [N, C, H, W]
    
    def _srf_generator(self):
        mu = self.srf_param[:, :, 0]
        variance = self.srf_param[:, :, 1]

        factors = self.srf_param.shape[1]
        srf = torch.zeros([self.n_bands, self.n_bands_msi]).to(self.srf_param.device)
        grid = torch.arange(self.n_bands).to(self.srf_param.device)

        for i in range(self.n_bands_msi):
            for j in range(factors):
                srf[:, i] = srf[:, i].clone() + torch.exp(-(grid - mu[i, j]) ** 2 / (2 * variance[i, j] ** 2))
            srf[:, i] = srf[:, i].clone() / torch.sum(srf[:, i])

        return srf

    @classmethod
    def from_weights(cls, path: Path, n_bands: int) -> "GaussianSRFModel":
        model = cls(n_bands=n_bands)
        state_dict = torch.load(path, map_location="cpu")
        model.load_state_dict(state_dict)
        return model
