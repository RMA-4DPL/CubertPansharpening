from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class BandAlignmentModel(nn.Module):
    """Learns a static, per-band subpixel affine correction (translation + isotropic scale) that
    re-aligns every HSI band onto a shared reference grid (e.g. the sensor's own band-to-band
    misregistration -- chromatic aberration / mosaic geometry -- rather than scene content).

    The correction is not predicted from image content: it's a fixed sensor calibration, shared
    across every image the sensor captures. Each of (dx, dy, log_scale) is a degree-`poly_degree`
    polynomial in the band's normalized wavelength, so the per-band shifts are forced to vary
    smoothly across the spectrum instead of being independently free -- `3 * (poly_degree + 1)`
    learned coefficients total, independent of band count.
    """

    def __init__(self, n_bands: int, poly_degree: int = 3, wavelengths: torch.Tensor = None):
        super().__init__()
        self.n_bands = n_bands
        self.poly_degree = poly_degree

        if wavelengths is None:
            # Fall back to evenly spaced band indices when true wavelengths aren't provided.
            wavelengths = torch.linspace(0, 1, n_bands)
        else:
            wavelengths = wavelengths.float()
            wavelengths = (wavelengths - wavelengths.min()) / (wavelengths.max() - wavelengths.min())
        wavelengths = wavelengths * 2 - 1  # normalize to [-1, 1] so polynomial powers stay well-scaled
        self.register_buffer("wavelengths", wavelengths)

        # Vandermonde-style powers [1, w, w^2, ..., w^poly_degree], shape (n_bands, poly_degree + 1).
        basis = torch.stack([wavelengths**k for k in range(poly_degree + 1)], dim=1)
        self.register_buffer("basis", basis)

        # Polynomial coefficients for dx, dy and log-scale. Zero-initialized so the module starts
        # as the identity transform (no correction) before training.
        self.coeffs_dx = nn.Parameter(torch.zeros(poly_degree + 1))
        self.coeffs_dy = nn.Parameter(torch.zeros(poly_degree + 1))
        self.coeffs_log_scale = nn.Parameter(torch.zeros(poly_degree + 1))

    def get_band_params(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluates the per-band (dx, dy, scale) from the learned polynomials.

        dx/dy are in normalized (`F.affine_grid`) coordinates, where a shift of `2 / W` (or
        `2 / H`) equals exactly one pixel.
        """
        dx = self.basis @ self.coeffs_dx
        dy = self.basis @ self.coeffs_dy
        scale = torch.exp(self.basis @ self.coeffs_log_scale)
        return dx, dy, scale

    def get_affine_matrices(self) -> torch.Tensor:
        """Builds one 2x3 affine matrix per band, shape (n_bands, 2, 3), for `F.affine_grid`."""
        dx, dy, scale = self.get_band_params()

        theta = torch.zeros(self.n_bands, 2, 3, device=dx.device, dtype=dx.dtype)
        theta[:, 0, 0] = scale
        theta[:, 1, 1] = scale
        theta[:, 0, 2] = dx
        theta[:, 1, 2] = dy
        return theta

    def forward(self, hsi: torch.Tensor) -> torch.Tensor:
        """
        hsi: (N, n_bands, H, W)
        Returns the band-realigned HSI, same shape.
        """
        N, C, H, W = hsi.shape
        assert C == self.n_bands, f"Expected {self.n_bands} bands, got {C}."

        theta = self.get_affine_matrices()  # (n_bands, 2, 3)
        # Every image in the batch gets the same n_bands matrices (a fixed sensor calibration),
        # so (batch, band) is folded into one sampling-batch dimension for a single grid_sample.
        theta = theta.unsqueeze(0).expand(N, -1, -1, -1).reshape(N * C, 2, 3)

        x = hsi.reshape(N * C, 1, H, W)
        grid = F.affine_grid(theta, size=x.shape, align_corners=False)
        warped = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

        return warped.reshape(N, C, H, W)

    @classmethod
    def from_weights(
        cls,
        path: Path,
        n_bands: int,
        poly_degree: int = 3,
        wavelengths: torch.Tensor = None,
    ) -> "BandAlignmentModel":
        model = cls(n_bands=n_bands, poly_degree=poly_degree, wavelengths=wavelengths)
        state_dict = torch.load(path, map_location="cpu")
        model.load_state_dict(state_dict)
        return model


class EdgeExtractor(nn.Module):
    """Fixed (non-learned) per-band Sobel gradient magnitude, with a light pre-blur: individual
    HSI bands are considerably noisier than a broadband PAN, and raw per-band edges would
    otherwise be dominated by sensor noise rather than real material boundaries.
    """

    def __init__(self):
        super().__init__()
        blur = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]])
        blur = blur / blur.sum()
        self.register_buffer("blur", blur.view(1, 1, 3, 3))

        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        sobel_y = sobel_x.t()
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, C, H, W) -> per-band gradient magnitude, same shape."""
        N, C, H, W = x.shape
        x = x.reshape(N * C, 1, H, W)
        x = F.conv2d(x, self.blur, padding=1)
        gx = F.conv2d(x, self.sobel_x, padding=1)
        gy = F.conv2d(x, self.sobel_y, padding=1)
        mag = torch.sqrt(gx**2 + gy**2 + 1e-6)
        return mag.reshape(N, C, H, W)


def edge_ncc_loss(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """1 - normalized cross-correlation between equal-shape maps, averaged over all leading dims.

    Correlation (not raw L1) is used so bands with very different edge contrast for the same
    material boundary still register as "aligned" as long as the edges coincide spatially.
    """
    a = a - a.mean(dim=(-2, -1), keepdim=True)
    b = b - b.mean(dim=(-2, -1), keepdim=True)
    numerator = (a * b).sum(dim=(-2, -1))
    denom = torch.sqrt((a**2).sum(dim=(-2, -1)) * (b**2).sum(dim=(-2, -1))) + eps
    ncc = numerator / denom
    return (1 - ncc).mean()
