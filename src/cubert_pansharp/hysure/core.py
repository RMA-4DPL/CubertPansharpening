from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.linalg import solve, toeplitz

from cubert_pansharp.logging import get_logger

logger = get_logger()


def im2mat(x: np.ndarray) -> np.ndarray:
    """Convert an image cube of shape (nl, nc, bands) to (bands, nl*nc)."""

    x = np.asarray(x)
    nl, nc, bands = x.shape
    return np.reshape(x, (nl * nc, bands), order="F").T


def mat2im(x: np.ndarray, nl: int) -> np.ndarray:
    """Convert a matrix of shape (bands, nl*nc) to an image cube."""

    x = np.asarray(x)
    bands, n = x.shape
    nc = n // nl
    return np.reshape(x.T, (nl, nc, bands), order="F")


def conv_c(x: np.ndarray, fk: np.ndarray, nl: int) -> np.ndarray:
    """Circular convolution helper matching the MATLAB implementation."""

    x = np.asarray(x)
    fk = np.asarray(fk)
    bands, n = x.shape
    nc = n // nl
    cube = np.reshape(x.T, (nl, nc, bands), order="F")
    filtered = np.fft.ifft2(np.fft.fft2(cube, axes=(0, 1)) * fk[:, :, None], axes=(0, 1))
    return np.reshape(np.real(filtered), (nl * nc, bands), order="F").T


def downsamp_hs(yhim_up: np.ndarray, downsamp_factor: int, shift: int) -> np.ndarray:
    """Downsample each band with the same phase convention as MATLAB."""

    yhim_up = np.asarray(yhim_up)
    nl, nc, bands = yhim_up.shape
    out_rows = len(range(shift, nl, downsamp_factor))
    out_cols = len(range(shift, nc, downsamp_factor))
    out = np.zeros((out_rows, out_cols, bands), dtype=yhim_up.dtype)
    for band in range(bands):
        out[:, :, band] = yhim_up[shift::downsamp_factor, shift::downsamp_factor, band]
    return out


def upsamp_hs(yhim: np.ndarray, downsamp_factor: int, nl: int, nc: int, shift: int) -> np.ndarray:
    """Upsample each band by zero insertion, then crop to the requested size."""

    yhim = np.asarray(yhim)
    nlh, nch, bands = yhim.shape
    out = np.zeros((nlh * downsamp_factor, nch * downsamp_factor, bands), dtype=yhim.dtype)
    out_rows = len(range(shift, out.shape[0], downsamp_factor))
    out_cols = len(range(shift, out.shape[1], downsamp_factor))
    for band in range(bands):
        out[shift::downsamp_factor, shift::downsamp_factor, band] = yhim[:out_rows, :out_cols, band]
    return out[:nl, :nc, :]


def vector_soft_col_iso(x1: np.ndarray, x2: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """Columnwise isotropic vector soft thresholding."""

    x1 = np.asarray(x1)
    x2 = np.asarray(x2)
    nu = np.sqrt(np.sum(x1 * x1, axis=0) + np.sum(x2 * x2, axis=0))
    denom = np.where(nu == 0.0, 1.0, nu)
    scale = np.where(nu > tau, (nu - tau) / denom, 0.0)
    return scale * x1, scale * x2


def _normalize_band_indices(indices: Sequence[int], total_bands: int) -> np.ndarray:
    arr = np.asarray(indices, dtype=int).ravel()
    if arr.size == 0:
        return arr
    if arr.min() >= 1 and arr.max() <= total_bands:
        arr = arr - 1
    if arr.size > 1:
        _, first_occurrence = np.unique(arr, return_index=True)
        arr = arr[np.sort(first_occurrence)]
    return arr


def _average_kernel(height: int, width: int) -> np.ndarray:
    return np.full((height, width), 1.0 / (height * width), dtype=float)


def _place_kernel(full_shape: tuple[int, int], kernel: np.ndarray) -> np.ndarray:
    out = np.zeros(full_shape, dtype=float)
    h, w = kernel.shape
    start_r = full_shape[0] // 2 - (h - 1) // 2
    start_c = full_shape[1] // 2 - (w - 1) // 2
    out[start_r : start_r + h, start_c : start_c + w] = kernel
    return np.fft.ifftshift(out)


def _extract_center_patch(image: np.ndarray, row: int, col: int, height: int, width: int) -> np.ndarray:
    row_margin = (height - 1) // 2
    col_margin = (width - 1) // 2
    return image[row - row_margin : row - row_margin + height, col - col_margin : col - col_margin + width]


def _spatial_tikhonov_matrix(height: int, width: int) -> np.ndarray:
    vertical = np.zeros((max(height - 1, 0), height), dtype=float)
    for row in range(max(height - 1, 0)):
        vertical[row, row] = -1.0
        vertical[row, row + 1] = 1.0

    horizontal = np.zeros((max(width - 1, 0), width), dtype=float)
    for col in range(max(width - 1, 0)):
        horizontal[col, col] = -1.0
        horizontal[col, col + 1] = 1.0

    av = np.kron(np.eye(width), vertical)
    ah = np.kron(horizontal, np.eye(height))
    return av.T @ av + ah.T @ ah


def vca(
    r: np.ndarray,
    endmembers: int,
    snr: float | None = None,
    verbose: bool = False,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertex Component Analysis translated from the MATLAB code."""

    del verbose
    if rng is None:
        rng = np.random.default_rng()

    r = np.asarray(r, dtype=float)
    if r.size == 0:
        raise ValueError("there is no data")

    bands, pixels = r.shape
    p = int(endmembers)
    if p <= 0 or p > bands:
        raise ValueError("endmembers must be between 1 and the number of bands")

    mean_r = np.mean(r, axis=1, keepdims=True)
    corr = (r @ r.T) / pixels
    u, s, _ = np.linalg.svd(corr, full_matrices=False)
    ud = u[:, :p]
    sd = s[:p]

    if snr is None:
        pt = float(np.trace(corr))
        pp = float(np.sum(sd))
        pn = (pt - pp) / (1 - p / bands)
        snr = 10 * np.log10(pp / pn) if pn > 0 else 0.0

    snr_threshold = 15 + 10 * np.log10(p)

    if snr < snr_threshold:
        d = p - 1
        cov = corr - mean_r @ mean_r.T
        u, _, _ = np.linalg.svd(cov, full_matrices=False)
        ud = u[:, :d]
        r_o = r - mean_r
        x_p = ud.T @ r_o
        rp = ud @ x_p[:d, :] + mean_r
        c = float(np.sqrt(np.max(np.sum(x_p * x_p, axis=0))))
        y = np.vstack([x_p, c * np.ones((1, pixels))])
    else:
        d = p
        x_p = ud.T @ r
        rp = ud @ x_p[:d, :]
        u_dir = np.mean(x_p, axis=1, keepdims=True) * p
        scale = np.sum(x_p * np.repeat(u_dir, pixels, axis=1), axis=0)
        mask = scale < 0.01
        scale = np.where(mask, 1.0, scale)
        y = x_p / np.repeat(scale[np.newaxis, :], d, axis=0)
        bad = np.flatnonzero(mask)
        if bad.size:
            y[:, bad] = (u_dir / (np.linalg.norm(u_dir) ** 2))

    p_eff = y.shape[0]
    indice = np.zeros(p_eff, dtype=int)
    a = np.zeros((p_eff, p_eff), dtype=float)
    a[-1, 0] = 1.0

    for i in range(p_eff):
        w = rng.random((p_eff, 1))
        f = w - a @ np.linalg.pinv(a) @ w
        f = f / np.sqrt(np.sum(f * f))
        v = f.T @ y
        indice[i] = int(np.argmax(np.abs(v)))
        a[:, i] = y[:, indice[i]]

    ae = rp[:, indice]
    return ae, indice, rp


def estimate_sensor_response(
    yhim: np.ndarray,
    ymim: np.ndarray,
    downsamp_factor: int,
    intersection: Sequence[Sequence[int]],
    contiguous: Sequence[Sequence[int]],
    p: int,
    lambda_r: float,
    lambda_b: float,
    hsize_h: int,
    hsize_w: int,
    shift: int,
    blur_center: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate the subspace, spectral response, and blur kernel."""

    yhim = np.asarray(yhim, dtype=float)
    ymim = np.asarray(ymim, dtype=float)
    nl, nc, nb = ymim.shape
    nlh, nch, l = yhim.shape

    ly = 4
    lx = 4

    bm = _place_kernel((nl, nc), _average_kernel(ly * 2 + 1, lx * 2 + 1))
    fbm = np.fft.fft2(bm)
    ym = im2mat(ymim)
    ymb = conv_c(ym, fbm, nl)
    ymbim = mat2im(ymb, nl)
    ymb_down = im2mat(downsamp_hs(ymbim, downsamp_factor, shift))

    ly = int(np.round(ly / downsamp_factor))
    lx = int(np.round(lx / downsamp_factor))
    bh = _place_kernel((nlh, nch), _average_kernel(ly * 2 + 1, lx * 2 + 1))
    fbh = np.fft.fft2(bh)
    yh = im2mat(yhim)
    yhb = conv_c(yh, fbh, nlh)

    intersection_idx = [_normalize_band_indices(bands, l) for bands in intersection]
    contiguous_idx = [_normalize_band_indices(bands, l) for bands in contiguous]
    r = np.zeros((nb, l), dtype=float)

    for idx_lm in range(nb):
        bands = intersection_idx[idx_lm]
        no_hs_bands = len(bands)
        if no_hs_bands == 0:
            continue

        d = np.zeros((max(no_hs_bands - 1, 0), no_hs_bands), dtype=float)
        if no_hs_bands > 1:
            d[:, :-1] += np.eye(no_hs_bands - 1)
            d[:, 1:] -= np.eye(no_hs_bands - 1)
            cont = contiguous_idx[idx_lm]
            if cont.size > 1:
                bad_rows = np.flatnonzero(np.diff(cont) != 1)
                if bad_rows.size:
                    d[bad_rows, :] = 0.0

        ddt = d.T @ d
        yhb_sel = yhb[bands, :]
        to_inv = yhb_sel @ yhb_sel.T + lambda_r * ddt
        rhs = yhb_sel @ ymb_down[idx_lm, :].T
        try:
            coeffs = solve(to_inv, rhs, assume_a="sym")
        except np.linalg.LinAlgError:
            coeffs = np.linalg.pinv(to_inv) @ rhs
        r[idx_lm, bands] = coeffs.T

    mask = np.zeros((nl, nc), dtype=float)
    mask[shift::downsamp_factor, shift::downsamp_factor] = 1.0
    maskim = np.repeat(mask[:, :, None], p, axis=2)
    yhim_up = upsamp_hs(yhim, downsamp_factor, nl, nc, shift)
    yh_up = im2mat(yhim_up)

    u, _, _ = np.linalg.svd(yh, full_matrices=False)
    v = u[:, :p]
    yh_up = (v @ v.T) @ yh_up

    h_margin = (hsize_h - 1) // 2
    w_margin = (hsize_w - 1) // 2
    ryh = r @ yh_up
    ryhim = mat2im(ryh, nl)

    ymymt = np.zeros((hsize_h * hsize_w, hsize_h * hsize_w), dtype=float)
    rtyhymt = np.zeros((hsize_h * hsize_w, 1), dtype=float)

    for idx_l in range(nb):
        for idx_h in range(h_margin, nl - h_margin - 1):
            for idx_w in range(w_margin, nc - w_margin - 1):
                if maskim[idx_h, idx_w, 0] == 1:
                    patch = _extract_center_patch(ymim[:, :, idx_l], idx_h, idx_w, hsize_h, hsize_w)
                    patch_vec = patch.reshape(-1, 1)
                    ymymt += patch_vec @ patch_vec.T
                    rtyhymt += ryhim[idx_h, idx_w, idx_l] * patch_vec

    tikhonov = _spatial_tikhonov_matrix(hsize_h, hsize_w)
    b_vec = solve(ymymt + lambda_b * tikhonov, rtyhymt, assume_a="sym")
    b_vecim = np.reshape(b_vec, (hsize_h, hsize_w), order="F")

    b = np.zeros((nl, nc), dtype=float)
    start_r = nl // 2 - (hsize_h - 1) // 2 - blur_center
    start_c = nc // 2 - (hsize_w - 1) // 2 - blur_center
    b[start_r : start_r + hsize_h, start_c : start_c + hsize_w] = b_vecim
    b = np.fft.ifftshift(b)

    b_vol = float(np.sum(b))
    b = b / b_vol
    r = r / b_vol
    return v, r, b


def data_fusion(
    yhim: np.ndarray,
    ymim: np.ndarray,
    downsamp_factor: int,
    r: np.ndarray,
    b: np.ndarray,
    p: int,
    basis_type: str,
    lambda_phi: float,
    lambda_m: float,
    mu: float = 0.05,
    iters: int = 200,
) -> np.ndarray:
    """Fuse the HSI/MSI observations using the HySure ADMM loop."""

    yhim = np.asarray(yhim, dtype=float)
    ymim = np.asarray(ymim, dtype=float)
    r = np.asarray(r, dtype=float)
    b = np.asarray(b, dtype=float)

    nl, nc, _ = ymim.shape
    dh = np.zeros((nl, nc), dtype=float)
    dh[0, 0] = 1.0
    dh[0, -1] = -1.0
    dv = np.zeros((nl, nc), dtype=float)
    dv[0, 0] = 1.0
    dv[-1, 0] = -1.0

    fdh = np.fft.fft2(dh)
    fdv = np.fft.fft2(dv)
    fb = np.fft.fft2(b)

    denom = np.abs(fb) ** 2 + np.abs(fdh) ** 2 + np.abs(fdv) ** 2 + 1.0
    ibd_b = np.conj(fb) / denom
    ibd_ii = 1.0 / denom
    ibd_dh = np.conj(fdh) / denom
    ibd_dv = np.conj(fdv) / denom

    shift = 1
    mask = np.zeros((nl, nc), dtype=float)
    mask[shift::downsamp_factor, shift::downsamp_factor] = 1.0
    maskim = np.repeat(mask[:, :, None], p, axis=2)
    mask_mat = im2mat(maskim)
    yhim_up = upsamp_hs(yhim, downsamp_factor, nl, nc, shift)
    yh_up = im2mat(yhim_up)

    basis = basis_type.upper()
    if basis == "VCA":
        observed = yh_up[:, mask_mat[0] > 0]
        best_volume = -np.inf
        e = None
        for _ in range(20):
            e_aux, _, _ = vca(observed, endmembers=p, snr=0.0, verbose=False)
            volume = abs(np.linalg.det(e_aux.T @ e_aux))
            if volume > best_volume:
                e = e_aux
                best_volume = volume
        if e is None:
            raise RuntimeError("VCA failed to produce a basis")
    elif basis == "SVD":
        u, _, _ = np.linalg.svd(yh_up, full_matrices=False)
        e = u[:, :p]
    else:
        raise ValueError("basis_type must be either 'VCA' or 'SVD'")

    ie = e.T @ e + mu * np.eye(p)
    yyh = e.T @ yh_up
    ire = lambda_m * (e.T @ (r.T @ r) @ e) + mu * np.eye(p)
    ym = im2mat(ymim)
    yym = e.T @ r.T @ ym

    x = np.zeros((p, nl * nc), dtype=float)
    v1 = x.copy()
    d1 = x.copy()
    v2 = x.copy()
    d2 = x.copy()
    v3 = x.copy()
    d3 = x.copy()
    v4 = x.copy()
    d4 = x.copy()

    for _ in range(iters):
        x = (
            conv_c(v1 + d1, ibd_b, nl)
            + conv_c(v2 + d2, ibd_ii, nl)
            + conv_c(v3 + d3, ibd_dh, nl)
            + conv_c(v4 + d4, ibd_dv, nl)
        )

        nu1 = conv_c(x, fb, nl) - d1
        v1 = solve(ie, yyh + mu * nu1, assume_a="sym") * mask_mat + nu1 * (1.0 - mask_mat)

        nu2 = x - d2
        v2 = solve(ire, lambda_m * yym + mu * nu2, assume_a="sym")

        nu3 = conv_c(x, fdh, nl) - d3
        nu4 = conv_c(x, fdv, nl) - d4
        v3, v4 = vector_soft_col_iso(nu3, nu4, lambda_phi / mu)

        d1 = -nu1 + v1
        d2 = -nu2 + v2
        d3 = -nu3 + v3
        d4 = -nu4 + v4

    zhat = e @ x
    return mat2im(zhat, nl)


def sen_resp_est(*args, **kwargs):
    """MATLAB-compatible alias for `estimate_sensor_response`."""

    return estimate_sensor_response(*args, **kwargs)


def run_hysure(
    yhim: np.ndarray,
    ymim: np.ndarray,
    downsamp_factor: int,
    intersection: Sequence[Sequence[int]],
    contiguous: Sequence[Sequence[int]],
    p: int,
    lambda_r: float,
    lambda_b: float,
    hsize_h: int,
    hsize_w: int,
    shift: int,
    blur_center: int,
    basis_type: str = "SVD",
    lambda_phi: float = 0.05,
    lambda_m: float = 0.05,
    mu: float = 0.05,
    iters: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate the sensor responses and fuse the cube in one call.

    Parameters
    ----------
    yhim:
        Low-resolution hyperspectral image cube with shape ``(nlh, nch, bands_h)``.
    ymim:
        High-resolution multispectral image cube with shape ``(nl, nc, bands_m)``.
    downsamp_factor:
        Spatial decimation factor between the hyperspectral and multispectral grids.
    intersection:
        Per-multispectral-band lists of hyperspectral band indices that overlap it.
        Indices may be 0-based or 1-based; they are normalized internally.
    contiguous:
        Per-multispectral-band lists describing contiguous hyperspectral bands used
        to smooth the sensor-response estimation.
    p:
        Number of endmembers / subspace dimension used by HySure.
    lambda_r:
        Tikhonov regularization strength for the spectral response estimate.
    lambda_b:
        Spatial smoothness regularization strength for the blur kernel estimate.
    hsize_h:
        Height of the blur kernel support.
    hsize_w:
        Width of the blur kernel support.
    shift:
        Sampling phase used by the downsampling and upsampling operators.
    blur_center:
        Offset applied when placing the estimated blur kernel in the full image grid.
    basis_type:
        Basis used in the fusion step. Supported values are ``"SVD"`` and ``"VCA"``.
    lambda_phi:
        Total-variation regularization weight in the ADMM fusion stage.
    lambda_m:
        Multispectral data-fidelity regularization weight in the ADMM fusion stage.
    mu:
        ADMM penalty parameter.
    iters:
        Number of ADMM iterations used by the fusion stage.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ``(z, v, r, b)`` where ``z`` is the fused hyperspectral cube, ``v`` is the
        estimated spectral basis, ``r`` is the spectral response matrix, and ``b``
        is the estimated blur kernel.
    """

    logger.info("Estimating sensor responses and fusing the cube with HySure...")
    v, r, b = estimate_sensor_response(
        yhim,
        ymim,
        downsamp_factor,
        intersection,
        contiguous,
        p,
        lambda_r,
        lambda_b,
        hsize_h,
        hsize_w,
        shift,
        blur_center,
    )
    logger.info("Performing fusion with HySure...")
    z = data_fusion(
        yhim=yhim,
        ymim=ymim,
        downsamp_factor=downsamp_factor,
        r=r,
        b=b,
        p=p,
        basis_type=basis_type,
        lambda_phi=lambda_phi,
        lambda_m=lambda_m,
        mu=mu,
        iters=iters,
    )
    return z, v, r, b