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


class IndependentAffineBandAlignmentModel(nn.Module):
    """The free-parameter ablation of `BandAlignmentModel`: every band gets its own fully
    independent (dx, dy, log_scale) triplet -- exactly the `n_bands * 3` free parameters
    `BandAlignmentModel`'s wavelength polynomial exists to avoid (see its docstring). Use this to
    check whether that polynomial's wavelength-smoothness prior is actually helping (or is instead
    fighting a real per-band pattern that isn't smooth in wavelength).

    Unlike `IndependentBandAlignmentModel` -- which ablates the *spatially-constant* assumption
    instead, trading translation+scale for a full 2D polynomial field and dropping scale entirely
    -- this model keeps `BandAlignmentModel`'s affine (translation + isotropic scale, constant
    across the image) parameterization exactly, and only removes the wavelength-smoothness
    constraint on it. So it's the direct free-parameter counterpart of `BandAlignmentModel`
    specifically, not of the spatial models.

    With nothing tying bands together at all, nothing stops neighboring bands from fitting wildly
    different corrections if the (self-supervised) training signal is noisy -- if that shows up, a
    band-to-band smoothness regularizer in the training loop (e.g. penalizing
    `(coeffs_dx[1:] - coeffs_dx[:-1])**2`) is the natural fix, added outside this class rather than
    baked in, so you can turn it on only if you need it.
    """

    def __init__(self, n_bands: int, wavelengths: torch.Tensor = None):
        super().__init__()
        self.n_bands = n_bands

        if wavelengths is None:
            # Fall back to evenly spaced band indices when true wavelengths aren't provided. Not
            # used by this model's own computation (there's no wavelength polynomial), kept only
            # so diagnostics/plots that read `model.wavelengths` keep working unmodified.
            wavelengths = torch.linspace(0, 1, n_bands)
        else:
            wavelengths = wavelengths.float()
            wavelengths = (wavelengths - wavelengths.min()) / (wavelengths.max() - wavelengths.min())
        wavelengths = wavelengths * 2 - 1
        self.register_buffer("wavelengths", wavelengths)

        # Fully free per-band coefficients -- no polynomial basis, these values *are* the per-band
        # dx/dy/log-scale directly. Zero-initialized so the module starts as the identity transform
        # (no correction) before training.
        self.coeffs_dx = nn.Parameter(torch.zeros(n_bands))
        self.coeffs_dy = nn.Parameter(torch.zeros(n_bands))
        self.coeffs_log_scale = nn.Parameter(torch.zeros(n_bands))

    def get_band_params(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-band (dx, dy, scale) -- same shape/semantics as `BandAlignmentModel.get_band_params()`."""
        return self.coeffs_dx, self.coeffs_dy, torch.exp(self.coeffs_log_scale)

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
        wavelengths: torch.Tensor = None,
    ) -> "IndependentAffineBandAlignmentModel":
        model = cls(n_bands=n_bands, wavelengths=wavelengths)
        state_dict = torch.load(path, map_location="cpu")
        model.load_state_dict(state_dict)
        return model


def _polynomial_terms_2d(degree: int) -> list[tuple[int, int]]:
    """All (i, j) exponent pairs for a 2D polynomial basis {x^i * y^j : i+j <= degree}, ordered by
    total degree -- e.g. degree=1 -> [(0,0), (0,1), (1,0)] (constant, then y, then x)."""
    return [(i, d - i) for d in range(degree + 1) for i in range(d + 1)]


class SpatiallyVaryingBandAlignmentModel(nn.Module):
    """Like `BandAlignmentModel`, but each band's affine correction (dx, dy, log-scale) is no
    longer constant across the image: on top of the constant (position-independent) term -- the
    classic keystone/lateral-shift correction `BandAlignmentModel` already does well -- there's a
    field-dependent term that varies with normalized pixel position (x, y), capturing e.g. a
    horizontal shift that's larger near the top of the frame than the bottom.

    That field-dependent term is *not* a free 2D polynomial per band. It's factored into a single
    shared spatial *shape* (one fixed pattern per quantity, e.g. one shared "cushion" pattern for
    log-scale) multiplied by a per-band *magnitude* that's a degree-`poly_degree` polynomial in
    wavelength -- the same smooth-in-wavelength idea `BandAlignmentModel` uses for its one
    coefficient, applied here to the strength of one shared field instead of to independent
    per-band fields. Physically this matches how lateral chromatic aberration actually behaves
    (one distortion pattern from the shared optical path, scaled by wavelength), and it closes off
    a failure mode a fully free per-band-per-term parameterization has: with independent
    coefficients, nothing stops different bands from developing *unrelated* spatial patterns (e.g.
    an uncorrelated "cushion" shape learned only from self-supervised edge-alignment pressure, with
    no physical basis) -- sharing one shape per quantity means the model can only vary how strongly
    that one pattern applies per band, not invent a different pattern for each one.

    For `spatial_degree=1` (the default), the field-dependent term is linear in (x, y) -- shear/
    rotation-like coupling between axes. `spatial_degree=2` adds quadratic (x^2, xy, y^2) terms,
    useful for roughly radially-symmetric distortion. Sharing one shape per quantity narrows, but
    does not by itself remove, a separate risk at `spatial_degree=2`: a purely self-supervised,
    band-relative alignment loss has no term anchoring the *overall* image geometry, so a
    coordinated zoom/cushion applied to every band together can still reduce such a loss without
    correcting anything real -- training code using this model should regularize or anchor for
    that separately (e.g. penalize the band-averaged field deviating from identity).

    Parameter count per quantity (dx, dy, log-scale): `2 * (poly_degree + 1) + (n_spatial_terms -
    1)` -- a constant-term wavelength polynomial, a magnitude wavelength polynomial, and one shared
    shape vector -- vs. the fully-free `n_spatial_terms * (poly_degree + 1)`. E.g. spatial_degree=2,
    poly_degree=3: 13 vs. 24 per quantity.
    """

    def __init__(
        self,
        n_bands: int,
        poly_degree: int = 3,
        spatial_degree: int = 1,
        wavelengths: torch.Tensor = None,
    ):
        super().__init__()
        self.n_bands = n_bands
        self.poly_degree = poly_degree
        self.spatial_degree = spatial_degree
        self.spatial_terms = _polynomial_terms_2d(spatial_degree)
        n_spatial_terms = len(self.spatial_terms)
        n_field_terms = n_spatial_terms - 1  # excludes the (0, 0) constant term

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

        for name in ("dx", "dy", "log_scale"):
            # Constant (position-independent) term: its own full wavelength polynomial, exactly
            # like `BandAlignmentModel` -- the field-dependent term below is added on top of it.
            setattr(self, f"coeffs_dc_{name}", nn.Parameter(torch.zeros(poly_degree + 1)))
            # Shared spatial shape for the field-dependent term. Zero-initialized magnitude below
            # means this contributes nothing at init regardless of its own values, so it's safe to
            # break symmetry with a small random init here -- required so gradients can reach
            # `magnitude` at all at step 0 (both factors zero would give the product zero gradient
            # everywhere, a dead start).
            shape = torch.randn(n_field_terms) * 0.01 if n_field_terms > 0 else torch.zeros(0)
            setattr(self, f"shape_{name}", nn.Parameter(shape))
            # Per-band magnitude that scales the shared shape. Zero-initialized so the module
            # starts as the identity transform (no correction at all) before training.
            setattr(self, f"magnitude_coeffs_{name}", nn.Parameter(torch.zeros(poly_degree + 1)))

    def _spatial_coefficients(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluates each spatial term's per-band coefficient -- (n_bands, n_spatial_terms). Column
        0 (the constant term) is the independent per-band value; the remaining columns are the one
        shared shape times a per-band magnitude.
        """
        coeffs = []
        for name in ("dx", "dy", "log_scale"):
            dc = (self.basis @ getattr(self, f"coeffs_dc_{name}")).unsqueeze(1)  # (n_bands, 1)
            magnitude = self.basis @ getattr(self, f"magnitude_coeffs_{name}")  # (n_bands,)
            field = magnitude.unsqueeze(1) * getattr(self, f"shape_{name}").unsqueeze(0)  # (n_bands, n_field_terms)
            coeffs.append(torch.cat([dc, field], dim=1))
        return tuple(coeffs)

    def get_shape_vectors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The learned shared spatial shapes for (dx, dy, log_scale)'s field-dependent term, each
        shape `(n_spatial_terms - 1,)`, ordered as `self.spatial_terms[1:]` -- useful for
        inspecting what pattern (shear, cushion, ...) the model has actually learned, independent
        of how strongly any given band applies it.
        """
        return self.shape_dx, self.shape_dy, self.shape_log_scale

    @staticmethod
    def _base_coords(H: int, W: int, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """The same normalized pixel-center coordinate grid `F.affine_grid`/`grid_sample` use
        (align_corners=False), reused here (rather than hand-derived) so this model's coordinate
        convention matches `BandAlignmentModel`'s exactly.
        """
        identity = torch.tensor([[1., 0., 0.], [0., 1., 0.]], device=device, dtype=dtype).unsqueeze(0)
        grid = F.affine_grid(identity, size=(1, 1, H, W), align_corners=False)[0]  # (H, W, 2)
        return grid[..., 0], grid[..., 1]

    def _monomials(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """x, y: (H, W) normalized coordinates. Returns (n_spatial_terms, H, W)."""
        return torch.stack([x**i * y**j for i, j in self.spatial_terms], dim=0)

    def _compute_fields(self, H: int, W: int, device, dtype):
        base_x, base_y = self._base_coords(H, W, device, dtype)
        monomials = self._monomials(base_x, base_y).reshape(len(self.spatial_terms), H * W)

        coeff_dx, coeff_dy, coeff_log_scale = self._spatial_coefficients()
        dx_field = (coeff_dx @ monomials).reshape(self.n_bands, H, W)
        dy_field = (coeff_dy @ monomials).reshape(self.n_bands, H, W)
        scale_field = torch.exp((coeff_log_scale @ monomials).reshape(self.n_bands, H, W))
        return dx_field, dy_field, scale_field, base_x, base_y

    def get_band_params(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-band (dx, dy, scale) at the image center (x=y=0) -- the same shape/semantics as
        `BandAlignmentModel.get_band_params()`, for drop-in diagnostics. The whole point of this
        model is that the true value varies away from the center: see `get_fields` for that.
        """
        coeff_dx, coeff_dy, coeff_log_scale = self._spatial_coefficients()
        # `_polynomial_terms_2d` always starts with the (0, 0) constant term, so column 0 is it.
        return coeff_dx[:, 0], coeff_dy[:, 0], torch.exp(coeff_log_scale[:, 0])

    def get_fields(self, H: int, W: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full per-band, per-pixel (dx, dy, scale) fields, each shape (n_bands, H, W) -- the
        spatially-resolved generalization of `get_band_params()`, for inspecting how a band's
        correction actually varies across the frame.
        """
        dx_field, dy_field, scale_field, _, _ = self._compute_fields(H, W, self.basis.device, self.basis.dtype)
        return dx_field, dy_field, scale_field

    def forward(self, hsi: torch.Tensor) -> torch.Tensor:
        """
        hsi: (N, n_bands, H, W)
        Returns the band-realigned HSI, same shape.
        """
        N, C, H, W = hsi.shape
        assert C == self.n_bands, f"Expected {self.n_bands} bands, got {C}."

        dx_field, dy_field, scale_field, base_x, base_y = self._compute_fields(H, W, hsi.device, hsi.dtype)

        x_in = scale_field * base_x.unsqueeze(0) + dx_field
        y_in = scale_field * base_y.unsqueeze(0) + dy_field
        grid = torch.stack([x_in, y_in], dim=-1)  # (n_bands, H, W, 2)

        # Every image in the batch gets the same per-band fields (a fixed sensor calibration), so
        # (batch, band) is folded into one sampling-batch dimension for a single grid_sample.
        grid = grid.unsqueeze(0).expand(N, -1, -1, -1, -1).reshape(N * C, H, W, 2)

        x = hsi.reshape(N * C, 1, H, W)
        warped = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

        return warped.reshape(N, C, H, W)

    @classmethod
    def from_weights(
        cls,
        path: Path,
        n_bands: int,
        poly_degree: int = 3,
        spatial_degree: int = 1,
        wavelengths: torch.Tensor = None,
    ) -> "SpatiallyVaryingBandAlignmentModel":
        model = cls(n_bands=n_bands, poly_degree=poly_degree, spatial_degree=spatial_degree, wavelengths=wavelengths)
        state_dict = torch.load(path, map_location="cpu")
        model.load_state_dict(state_dict)
        return model


class IndependentBandAlignmentModel(nn.Module):
    """The maximally-flexible sibling of `BandAlignmentModel`/`SpatiallyVaryingBandAlignmentModel`:
    every band gets its own, fully independent 2D polynomial in normalized pixel position (x, y)
    for `dx` and a separate one for `dy` -- no smoothness-in-wavelength constraint at all (unlike
    both other models' constant term) and no shared spatial shape across bands (unlike
    `SpatiallyVaryingBandAlignmentModel`'s field-dependent term). Use this when you suspect the
    camera's true band-to-band distortion doesn't actually follow a smooth function of wavelength,
    and want a ceiling/ablation with many more free parameters to check against the more
    constrained models, at the cost of losing their smoothness prior (and the parameter economy
    that comes with it) entirely.

    Deliberately has **no scale/zoom term**: a per-band-free scale *field* is exactly the degree of
    freedom that produced `SpatiallyVaryingBandAlignmentModel`'s unwanted "cushion" zoom artifact,
    so this model only ever warps via translation fields, removing that specific cheap shortcut
    (a sufficiently expressive dx/dy field can still approximate a local zoom if the training
    signal rewards it -- this removes the dedicated free parameter for it, not the possibility).

    Parameter count: `2 * n_bands * n_spatial_terms`, where `n_spatial_terms = (spatial_degree+1)
    * (spatial_degree+2) / 2` -- e.g. n_bands=164, spatial_degree=2: 2*164*6 = 1968 parameters,
    versus `SpatiallyVaryingBandAlignmentModel`'s 26 (spatial_degree=2, poly_degree=3). With no
    cross-band coupling at all, nothing stops neighboring bands from fitting wildly different
    corrections if the (self-supervised) training signal is noisy -- if that shows up, a
    band-to-band smoothness regularizer in the training loop (e.g. penalizing
    `(coeffs_dx[1:] - coeffs_dx[:-1])**2`) is the natural fix, added outside this class rather than
    baked in, so you can turn it on only if you need it.

    `get_fields`/`get_band_params` return a `scale` of exactly 1.0 everywhere (this model has none)
    purely so it's a drop-in replacement anywhere `BandAlignmentModel`/
    `SpatiallyVaryingBandAlignmentModel` are used -- `CalibrationSNLSR`, the band-alignment
    explorer, existing notebooks -- without special-casing.
    """

    def __init__(self, n_bands: int, spatial_degree: int = 2, wavelengths: torch.Tensor = None):
        super().__init__()
        self.n_bands = n_bands
        self.spatial_degree = spatial_degree
        self.spatial_terms = _polynomial_terms_2d(spatial_degree)
        n_spatial_terms = len(self.spatial_terms)

        if wavelengths is None:
            # Fall back to evenly spaced band indices when true wavelengths aren't provided. Not
            # used by this model's own computation (there's no wavelength polynomial), kept only
            # so diagnostics/plots that read `model.wavelengths` keep working unmodified.
            wavelengths = torch.linspace(0, 1, n_bands)
        else:
            wavelengths = wavelengths.float()
            wavelengths = (wavelengths - wavelengths.min()) / (wavelengths.max() - wavelengths.min())
        wavelengths = wavelengths * 2 - 1
        self.register_buffer("wavelengths", wavelengths)

        # Independent per-band 2D polynomial coefficients. Zero-initialized so the module starts
        # as the identity transform (no correction) before training.
        self.coeffs_dx = nn.Parameter(torch.zeros(n_bands, n_spatial_terms))
        self.coeffs_dy = nn.Parameter(torch.zeros(n_bands, n_spatial_terms))

    @staticmethod
    def _base_coords(H: int, W: int, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Same normalized pixel-center coordinate grid `F.affine_grid`/`grid_sample` use
        (align_corners=False), reused here (rather than hand-derived) so this model's coordinate
        convention matches its siblings' exactly.
        """
        identity = torch.tensor([[1., 0., 0.], [0., 1., 0.]], device=device, dtype=dtype).unsqueeze(0)
        grid = F.affine_grid(identity, size=(1, 1, H, W), align_corners=False)[0]  # (H, W, 2)
        return grid[..., 0], grid[..., 1]

    def _monomials(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """x, y: (H, W) normalized coordinates. Returns (n_spatial_terms, H, W)."""
        return torch.stack([x**i * y**j for i, j in self.spatial_terms], dim=0)

    def get_fields(self, H: int, W: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full per-band, per-pixel (dx, dy, scale) fields, each shape (n_bands, H, W) -- `scale`
        is a constant 1.0 field, see the class docstring.
        """
        device, dtype = self.coeffs_dx.device, self.coeffs_dx.dtype
        base_x, base_y = self._base_coords(H, W, device, dtype)
        monomials = self._monomials(base_x, base_y).reshape(len(self.spatial_terms), H * W)

        dx_field = (self.coeffs_dx @ monomials).reshape(self.n_bands, H, W)
        dy_field = (self.coeffs_dy @ monomials).reshape(self.n_bands, H, W)
        scale_field = torch.ones_like(dx_field)
        return dx_field, dy_field, scale_field

    def get_band_params(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-band (dx, dy, scale) at the image center (x=y=0), for diagnostic parity with
        `BandAlignmentModel`/`SpatiallyVaryingBandAlignmentModel`. `scale` is always 1.0 (see the
        class docstring); the whole point of this model is that dx/dy vary away from the center,
        see `get_fields` for that.
        """
        # `_polynomial_terms_2d` always starts with the (0, 0) constant term, so column 0 is it.
        dx0, dy0 = self.coeffs_dx[:, 0], self.coeffs_dy[:, 0]
        return dx0, dy0, torch.ones_like(dx0)

    def forward(self, hsi: torch.Tensor) -> torch.Tensor:
        """
        hsi: (N, n_bands, H, W)
        Returns the band-realigned HSI, same shape.
        """
        N, C, H, W = hsi.shape
        assert C == self.n_bands, f"Expected {self.n_bands} bands, got {C}."

        dx_field, dy_field, _ = self.get_fields(H, W)
        base_x, base_y = self._base_coords(H, W, hsi.device, hsi.dtype)

        x_in = base_x.unsqueeze(0) + dx_field
        y_in = base_y.unsqueeze(0) + dy_field
        grid = torch.stack([x_in, y_in], dim=-1)  # (n_bands, H, W, 2)

        # Every image in the batch gets the same per-band fields (a fixed sensor calibration), so
        # (batch, band) is folded into one sampling-batch dimension for a single grid_sample.
        grid = grid.unsqueeze(0).expand(N, -1, -1, -1, -1).reshape(N * C, H, W, 2)

        x = hsi.reshape(N * C, 1, H, W)
        warped = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

        return warped.reshape(N, C, H, W)

    @classmethod
    def from_weights(
        cls,
        path: Path,
        n_bands: int,
        spatial_degree: int = 2,
        wavelengths: torch.Tensor = None,
    ) -> "IndependentBandAlignmentModel":
        model = cls(n_bands=n_bands, spatial_degree=spatial_degree, wavelengths=wavelengths)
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

    def gradients(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (N, C, H, W) -> per-band, blurred (gx, gy), each same shape as x -- the raw
        directional gradient components `forward()`'s magnitude is derived from, exposed
        separately for orientation-based comparisons (see `gradient_orientation_loss`).
        """
        N, C, H, W = x.shape
        x = x.reshape(N * C, 1, H, W)
        x = F.conv2d(x, self.blur, padding=1)
        gx = F.conv2d(x, self.sobel_x, padding=1).reshape(N, C, H, W)
        gy = F.conv2d(x, self.sobel_y, padding=1).reshape(N, C, H, W)
        return gx, gy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, C, H, W) -> per-band gradient magnitude, same shape."""
        gx, gy = self.gradients(x)
        return torch.sqrt(gx**2 + gy**2 + 1e-6)


def edge_ncc_loss(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """1 - normalized cross-correlation between equal-shape maps, averaged over all leading dims.

    Correlation (not raw L1) is used so bands with very different edge contrast for the same
    material boundary still register as "aligned" as long as the edges coincide spatially.
    """
    a = a - a.mean(dim=(-2, -1), keepdim=True)
    b = b - b.mean(dim=(-2, -1), keepdim=True)
    numerator = (a * b).sum(dim=(-2, -1))
    # eps *inside* the sqrt, not just added after it: sqrt's gradient (1/(2*sqrt(x))) is infinite
    # at x=0, and a perfectly flat band (a**2).sum() == 0 is a real, if rare, case -- eps only
    # after the sqrt guards the division below but not this NaN-gradient risk.
    denom = torch.sqrt((a**2).sum(dim=(-2, -1)) * (b**2).sum(dim=(-2, -1)) + eps)
    ncc = numerator / denom
    return (1 - ncc).mean()


def gradient_orientation_loss(
    gx_a: torch.Tensor, gy_a: torch.Tensor, gx_b: torch.Tensor, gy_b: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """1 - a gradient-magnitude-weighted mean of cos(2*(theta_a - theta_b)), where theta is the
    per-pixel gradient direction (from `EdgeExtractor.gradients`).

    `edge_ncc_loss` compares gradient *magnitude*, which is exactly the part that varies most with
    a material's spectral contrast -- a real boundary can be a strong edge in one band and nearly
    invisible in another, purely from reflectance differences, with no misalignment involved. What
    tends to survive across spectrally-distant bands is the boundary's *orientation*, not its
    strength, so this compares that instead (a lighter-weight, drop-in relative of phase-congruency
    /HOPC-style multimodal registration objectives).

    The angle is doubled (via the (gx + i*gy)^2 trick, expanded here into plain real arithmetic so
    autograd never has to go through a complex dtype) so a boundary and its polarity-reversed
    twin -- bright-to-dark in one band, dark-to-bright in the other, which orientation alone can't
    distinguish and shouldn't be penalized for -- count as perfectly aligned. Pixels are weighted
    by `|grad_a| * |grad_b|`, i.e. confidence is highest only where *both* images show a real edge
    there, so flat regions (undefined orientation, pure noise) and regions where only one band
    happens to have contrast don't inject orientation noise into the average.
    """
    a_re, a_im = gx_a**2 - gy_a**2, 2 * gx_a * gy_a  # doubled-angle "vector": angle 2*theta_a
    b_re, b_im = gx_b**2 - gy_b**2, 2 * gx_b * gy_b

    dot = a_re * b_re + a_im * b_im  # |c2_a| * |c2_b| * cos(2*(theta_a - theta_b))
    mag_a2 = gx_a**2 + gy_a**2  # = |c2_a| = |grad_a|^2
    mag_b2 = gx_b**2 + gy_b**2  # = |c2_b| = |grad_b|^2

    cos_2theta = dot / (mag_a2 * mag_b2 + eps)
    # eps *inside* the sqrt is load-bearing, not cosmetic: sqrt's gradient (1/(2*sqrt(x))) is
    # infinite at x=0, and mag_a2*mag_b2 == 0 (a flat region in either image) is common, not rare
    # -- one such pixel anywhere in the batch NaNs every parameter's gradient after backward().
    weight = (mag_a2 * mag_b2 + eps).sqrt()  # = |grad_a| * |grad_b|

    weighted_mean = (cos_2theta * weight).sum(dim=(-2, -1)) / (weight.sum(dim=(-2, -1)) + eps)
    return (1 - weighted_mean).mean()
