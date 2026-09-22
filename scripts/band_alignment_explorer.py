"""Interactive tool to explore band-to-band edge misalignment and manually tune a band-alignment
model's parameters by hand, watching the effect live.

Supports all four models in `cubert_pansharp.models.calibration`, selected via `--model_type`:
  - `affine`:       `BandAlignmentModel` -- one wavelength polynomial per (dx, dy, log_scale),
                     constant across the image (no spatial field).
  - `spatial`:       `SpatiallyVaryingBandAlignmentModel` -- adds a shared spatial shape per
                     quantity, scaled per-band by a second wavelength polynomial.
  - `independent`:  `IndependentBandAlignmentModel` -- fully independent per-band 2D polynomial
                     in (x, y), no wavelength smoothing, no scale.
  - `free_affine`:  `IndependentAffineBandAlignmentModel` -- the free-parameter ablation of
                     `affine`: a fully independent (dx, dy, log_scale) triplet per band (no
                     wavelength polynomial, no spatial field), exactly `n_bands * 3` parameters.

`independent` and `free_affine` both have one band's worth of free parameters per band rather
than a handful of shared coefficients, so exposing every band as sliders would be thousands of
widgets -- tuning is instead scoped to one band at a time via an "Edit band" slider (independent
of the Band A/B pair used for image comparison), which reloads that band's own coefficients into
the sliders when moved.

Runs a small web app (Gradio) with a Python backend, viewable in any browser -- suited to a
headless dev environment where there's no local display. Launch it, then either open the printed
localhost URL directly (if the browser runs on the same machine) or forward the port over SSH
(`ssh -L 7860:localhost:7860 <host>`) and open http://localhost:7860 locally.

Usage:
    python scripts/band_alignment_explorer.py --data_path ~/ssd/UniBwM/cubert_scenario_30m/data_aligned_800 --model_type spatial
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import plotly.graph_objects as go
from scipy.io import loadmat

from cubert_pansharp.models.calibration import (
    BandAlignmentModel,
    SpatiallyVaryingBandAlignmentModel,
    IndependentBandAlignmentModel,
    IndependentAffineBandAlignmentModel,
    EdgeExtractor,
)

import gradio as gr

DEFAULT_DATA_PATH = Path.home() / "ssd/UniBwM/cubert_scenario_30m/data_aligned_800"
MODEL_TYPES = ("affine", "spatial", "independent", "free_affine")
# Model types whose sliders show one band's worth of free parameters at a time via an "Edit band"
# slider, rather than a handful of coefficients shared across all bands.
PER_BAND_MODEL_TYPES = ("independent", "free_affine")

SAMPLE_CACHE: dict[str, torch.Tensor] = {}  # sample_id -> (n_bands, H, W) raw LR-HSI
MAX_DISPLAY_SIZE = 1600  # downsample (display only) beyond this so the UI stays snappy -- high
# enough that typical HSI patch sizes (e.g. 410x410) are never touched, only guards against
# pathologically large scenes
SURFACE_GRID_RES = 31  # points per axis for the 3D dx/dy field plots (display-only, coarse is fine)


def list_sample_ids(data_path: Path) -> list[str]:
    ids = sorted((p.stem for p in data_path.glob("*.mat")), key=lambda s: (len(s), s))
    if not ids:
        raise FileNotFoundError(f"No .mat files found under {data_path}")
    return ids


def load_sample(data_path: Path, sample_id: str) -> torch.Tensor:
    if sample_id not in SAMPLE_CACHE:
        data = loadmat(data_path / f"{sample_id}.mat")
        hsi = torch.from_numpy(data["hsi"]).permute(2, 0, 1).float()  # (n_bands, H, W)
        SAMPLE_CACHE[sample_id] = hsi
    return SAMPLE_CACHE[sample_id]


def _infer_spatial_degree(n_spatial_terms: int) -> int:
    """Inverts `n_spatial_terms = (d+1)*(d+2)/2` (the length of `_polynomial_terms_2d(d)`)."""
    degree = 0
    while (degree + 1) * (degree + 2) // 2 < n_spatial_terms:
        degree += 1
    if (degree + 1) * (degree + 2) // 2 != n_spatial_terms:
        raise ValueError(f"{n_spatial_terms} is not a valid 2D-polynomial term count")
    return degree


def infer_model_config(path: Path) -> dict:
    """Recovers which of the four calibration models a checkpoint belongs to, plus its
    poly_degree/spatial_degree, straight from the state dict's own shapes -- so the explorer
    always matches a checkpoint's actual architecture instead of relying on `--model_type`/
    `--poly_degree`/`--spatial_degree` being kept in sync by hand (get those wrong and
    `load_state_dict` just fails silently into an unrelated identity model).
    """
    state_dict = torch.load(path, map_location="cpu")
    keys = set(state_dict.keys())
    if any(k.startswith("coeffs_dc_") for k in keys):
        return {
            "model_type": "spatial",
            "poly_degree": state_dict["coeffs_dc_dx"].shape[0] - 1,
            "spatial_degree": _infer_spatial_degree(state_dict["shape_dx"].shape[0] + 1),
        }
    if "basis" in keys:
        # Only `BandAlignmentModel` evaluates a wavelength polynomial (needs the Vandermonde
        # `basis` buffer); `IndependentAffineBandAlignmentModel` has the same parameter *names*
        # (coeffs_dx/dy/log_scale) but no basis -- its coefficients *are* the per-band values.
        return {
            "model_type": "affine",
            "poly_degree": state_dict["coeffs_dx"].shape[0] - 1,
            "spatial_degree": None,
        }
    if "coeffs_dx" in keys and state_dict["coeffs_dx"].dim() == 2:
        return {
            "model_type": "independent",
            "poly_degree": None,
            "spatial_degree": _infer_spatial_degree(state_dict["coeffs_dx"].shape[1]),
        }
    if "coeffs_log_scale" in keys:
        return {"model_type": "free_affine", "poly_degree": None, "spatial_degree": None}
    raise ValueError(f"Could not recognize checkpoint architecture at {path} (keys: {sorted(keys)})")


def build_model(model_type: str, n_bands: int, poly_degree: int, spatial_degree: int) -> nn.Module:
    if model_type == "affine":
        return BandAlignmentModel(n_bands=n_bands, poly_degree=poly_degree)
    if model_type == "spatial":
        return SpatiallyVaryingBandAlignmentModel(n_bands=n_bands, poly_degree=poly_degree, spatial_degree=spatial_degree)
    if model_type == "independent":
        return IndependentBandAlignmentModel(n_bands=n_bands, spatial_degree=spatial_degree)
    if model_type == "free_affine":
        return IndependentAffineBandAlignmentModel(n_bands=n_bands)
    raise ValueError(f"Unknown model_type {model_type!r}, expected one of {MODEL_TYPES}")


def get_display_fields(model: nn.Module, H: int, W: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(dx, dy, scale) fields, each (n_bands, H, W) -- drives the 3D surface plots uniformly
    across model types. `BandAlignmentModel` has no spatial field (its correction is constant
    across the image), so its per-band scalars are broadcast into a flat field here purely for
    display parity with its siblings.
    """
    if hasattr(model, "get_fields"):
        return model.get_fields(H, W)
    dx, dy, scale = model.get_band_params()
    dx_field = dx.view(-1, 1, 1).expand(-1, H, W)
    dy_field = dy.view(-1, 1, 1).expand(-1, H, W)
    scale_field = scale.view(-1, 1, 1).expand(-1, H, W)
    return dx_field, dy_field, scale_field


# --------------------------------------------------------------------------------------------- #
# Rendering helpers: everything here is display-only (uint8 arrays for `gr.Image`), independent
# of the actual computation, which always runs at full precision/resolution.
# --------------------------------------------------------------------------------------------- #

def _to_uint8_gray(x: torch.Tensor, percentile_clip: float = 0.0) -> np.ndarray:
    x = x.detach().float().cpu().numpy()
    if percentile_clip > 0:
        lo, hi = np.percentile(x, [percentile_clip, 100 - percentile_clip])
    else:
        lo, hi = x.min(), x.max()
    x = np.clip((x - lo) / (hi - lo + 1e-8), 0, 1)
    return (x * 255).astype(np.uint8)


def _downsample_for_display(x: np.ndarray) -> np.ndarray:
    h, w = x.shape[:2]
    if max(h, w) <= MAX_DISPLAY_SIZE:
        return x
    factor = max(h, w) / MAX_DISPLAY_SIZE
    new_h, new_w = int(h / factor), int(w / factor)
    t = torch.from_numpy(x).float()
    if t.ndim == 2:
        t = t.unsqueeze(0).unsqueeze(0)
        t = torch.nn.functional.interpolate(t, size=(new_h, new_w), mode="area")
        return t[0, 0].numpy().astype(x.dtype)
    t = t.permute(2, 0, 1).unsqueeze(0)
    t = torch.nn.functional.interpolate(t, size=(new_h, new_w), mode="area")
    return t[0].permute(1, 2, 0).numpy().astype(x.dtype)


def render_gray(band: torch.Tensor) -> np.ndarray:
    return _downsample_for_display(_to_uint8_gray(band))


def render_edges(edge_extractor: EdgeExtractor, band: torch.Tensor) -> np.ndarray:
    edges = edge_extractor(band.reshape(1, 1, *band.shape))[0, 0]
    return _downsample_for_display(_to_uint8_gray(edges, percentile_clip=1.0))


def render_overlap(edge_extractor: EdgeExtractor, band_a: torch.Tensor, band_b: torch.Tensor) -> np.ndarray:
    """Red = band A's edges, Blue = band B's edges -- coincident edges read as magenta/purple,
    misaligned edges show up as separated red/blue fringes (the same diagnostic you were doing
    by hand)."""
    edge_a = _to_uint8_gray(edge_extractor(band_a.reshape(1, 1, *band_a.shape))[0, 0], percentile_clip=1.0)
    edge_b = _to_uint8_gray(edge_extractor(band_b.reshape(1, 1, *band_b.shape))[0, 0], percentile_clip=1.0)
    rgb = np.zeros((*edge_a.shape, 3), dtype=np.uint8)
    rgb[..., 0] = edge_a
    rgb[..., 2] = edge_b
    return _downsample_for_display(rgb)


def render_field_surface(field_a: torch.Tensor, field_b: torch.Tensor, band_a: int, band_b: int, title: str) -> go.Figure:
    """Two overlaid interactive 3D surfaces -- the learned (dx or dy) field over normalized image
    position (x, y), one per selected band -- so the parameters you're tuning with the sliders are
    visible directly, not just inferred from their effect on the image.
    """
    coords = np.linspace(-1, 1, field_a.shape[-1])
    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=coords, y=coords, z=field_a.detach().cpu().numpy(),
        colorscale="Reds", opacity=0.85, showscale=False, name=f"Band {band_a}",
    ))
    fig.add_trace(go.Surface(
        x=coords, y=coords, z=field_b.detach().cpu().numpy(),
        colorscale="Blues", opacity=0.85, showscale=False, name=f"Band {band_b}",
    ))
    fig.update_layout(
        title=title,
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="shift (normalized)"),
        margin=dict(l=0, r=0, t=30, b=0),
        height=380,
        showlegend=False,
    )
    return fig


# --------------------------------------------------------------------------------------------- #
# Parameter <-> slider plumbing. Each model type has a different parameterization, so these
# dispatch on `type(model)`; `edit_band` is only used (and required) for
# `IndependentBandAlignmentModel`, whose sliders show one band's dx/dy polynomial at a time.
# --------------------------------------------------------------------------------------------- #

QUANTITIES = ("dx", "dy", "log_scale")


def apply_sliders_to_model(model: nn.Module, slider_values: dict[str, list[float]], edit_band: int = None) -> None:
    with torch.no_grad():
        if isinstance(model, SpatiallyVaryingBandAlignmentModel):
            for name in QUANTITIES:
                getattr(model, f"coeffs_dc_{name}").copy_(torch.tensor(slider_values[f"dc_{name}"]))
                getattr(model, f"magnitude_coeffs_{name}").copy_(torch.tensor(slider_values[f"magnitude_{name}"]))
                shape_vals = slider_values.get(f"shape_{name}", [])
                if shape_vals:
                    getattr(model, f"shape_{name}").copy_(torch.tensor(shape_vals))
        elif isinstance(model, BandAlignmentModel):
            model.coeffs_dx.copy_(torch.tensor(slider_values["dx"]))
            model.coeffs_dy.copy_(torch.tensor(slider_values["dy"]))
            model.coeffs_log_scale.copy_(torch.tensor(slider_values["log_scale"]))
        elif isinstance(model, IndependentBandAlignmentModel):
            model.coeffs_dx[edit_band].copy_(torch.tensor(slider_values["dx"]))
            model.coeffs_dy[edit_band].copy_(torch.tensor(slider_values["dy"]))
        elif isinstance(model, IndependentAffineBandAlignmentModel):
            model.coeffs_dx[edit_band].copy_(torch.tensor(slider_values["dx"][0]))
            model.coeffs_dy[edit_band].copy_(torch.tensor(slider_values["dy"][0]))
            model.coeffs_log_scale[edit_band].copy_(torch.tensor(slider_values["log_scale"][0]))
        else:
            raise TypeError(f"Unsupported model type {type(model)}")


def identity_slider_values(model: nn.Module) -> dict[str, list[float]]:
    if isinstance(model, SpatiallyVaryingBandAlignmentModel):
        n_field = model.shape_dx.numel()
        values = {}
        for name in QUANTITIES:
            values[f"dc_{name}"] = [0.0] * (model.poly_degree + 1)
            values[f"magnitude_{name}"] = [0.0] * (model.poly_degree + 1)
            values[f"shape_{name}"] = [0.0] * n_field
        return values
    if isinstance(model, BandAlignmentModel):
        return {name: [0.0] * (model.poly_degree + 1) for name in QUANTITIES}
    if isinstance(model, IndependentBandAlignmentModel):
        n_terms = model.coeffs_dx.shape[1]
        return {"dx": [0.0] * n_terms, "dy": [0.0] * n_terms}
    if isinstance(model, IndependentAffineBandAlignmentModel):
        return {"dx": [0.0], "dy": [0.0], "log_scale": [0.0]}
    raise TypeError(f"Unsupported model type {type(model)}")


def slider_values_from_model(model: nn.Module, edit_band: int = None) -> dict[str, list[float]]:
    if isinstance(model, SpatiallyVaryingBandAlignmentModel):
        values = {}
        for name in QUANTITIES:
            values[f"dc_{name}"] = getattr(model, f"coeffs_dc_{name}").detach().cpu().tolist()
            values[f"magnitude_{name}"] = getattr(model, f"magnitude_coeffs_{name}").detach().cpu().tolist()
            values[f"shape_{name}"] = getattr(model, f"shape_{name}").detach().cpu().tolist()
        return values
    if isinstance(model, BandAlignmentModel):
        return {
            "dx": model.coeffs_dx.detach().cpu().tolist(),
            "dy": model.coeffs_dy.detach().cpu().tolist(),
            "log_scale": model.coeffs_log_scale.detach().cpu().tolist(),
        }
    if isinstance(model, IndependentBandAlignmentModel):
        return {
            "dx": model.coeffs_dx[edit_band].detach().cpu().tolist(),
            "dy": model.coeffs_dy[edit_band].detach().cpu().tolist(),
        }
    if isinstance(model, IndependentAffineBandAlignmentModel):
        return {
            "dx": [model.coeffs_dx[edit_band].item()],
            "dy": [model.coeffs_dy[edit_band].item()],
            "log_scale": [model.coeffs_log_scale[edit_band].item()],
        }
    raise TypeError(f"Unsupported model type {type(model)}")


def try_load_checkpoint(model: nn.Module, path: Path) -> str:
    """Loads a checkpoint into `model` in place. Accepts a checkpoint matching `model`'s own
    class; for `SpatiallyVaryingBandAlignmentModel`/`IndependentAffineBandAlignmentModel`, also
    accepts a plain `BandAlignmentModel` checkpoint as a fallback, warm-starting from its
    wavelength polynomial (the field-dependent/per-band-free parts start at identity).
    """
    state_dict = torch.load(path, map_location="cpu")
    try:
        model.load_state_dict(state_dict)
        return f"Loaded {type(model).__name__} checkpoint from {path}"
    except RuntimeError as exc:
        load_exc = exc

    if isinstance(model, SpatiallyVaryingBandAlignmentModel):
        try:
            base = BandAlignmentModel(n_bands=model.n_bands, poly_degree=model.poly_degree)
            base.load_state_dict(state_dict)
        except RuntimeError as exc:
            return f"Failed to load checkpoint from {path}: {exc}"

        with torch.no_grad():
            model.coeffs_dc_dx.copy_(base.coeffs_dx)
            model.coeffs_dc_dy.copy_(base.coeffs_dy)
            model.coeffs_dc_log_scale.copy_(base.coeffs_log_scale)
            for name in QUANTITIES:
                getattr(model, f"magnitude_coeffs_{name}").zero_()
                getattr(model, f"shape_{name}").zero_()
        return f"Loaded base BandAlignmentModel checkpoint from {path} (warm-started constant terms only)"

    if isinstance(model, IndependentAffineBandAlignmentModel):
        try:
            poly_degree = state_dict["coeffs_dx"].shape[0] - 1
            base = BandAlignmentModel(n_bands=model.n_bands, poly_degree=poly_degree)
            base.load_state_dict(state_dict)
        except (RuntimeError, KeyError) as exc:
            return f"Failed to load checkpoint from {path}: {exc}"

        with torch.no_grad():
            dx, dy, scale = base.get_band_params()
            model.coeffs_dx.copy_(dx)
            model.coeffs_dy.copy_(dy)
            model.coeffs_log_scale.copy_(torch.log(scale))
        return f"Loaded base BandAlignmentModel checkpoint from {path} (warm-started per-band dx/dy/log_scale from its wavelength polynomial)"

    return f"Failed to load checkpoint from {path}: {load_exc}"


# --------------------------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------------------------- #

def build_app(
    data_path: Path,
    model_type: str,
    poly_degree: int,
    spatial_degree: int,
    initial_checkpoint: Path | None,
) -> gr.Blocks:
    sample_ids = list_sample_ids(data_path)
    first_sample = load_sample(data_path, sample_ids[0])
    n_bands = first_sample.shape[0]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(model_type, n_bands, poly_degree, spatial_degree).to(device)
    edge_extractor = EdgeExtractor().to(device)

    n_field_terms = model.shape_dx.numel() if model_type == "spatial" else 0
    n_spatial_terms = len(model.spatial_terms) if model_type == "independent" else 0

    model_desc = {
        "affine": f"BandAlignmentModel(poly_degree={poly_degree})",
        "spatial": f"SpatiallyVaryingBandAlignmentModel(poly_degree={poly_degree}, spatial_degree={spatial_degree})",
        "independent": f"IndependentBandAlignmentModel(spatial_degree={spatial_degree})",
        "free_affine": "IndependentAffineBandAlignmentModel()",
    }[model_type]

    status_text = "Fresh model (identity)."
    if initial_checkpoint is not None:
        status_text = try_load_checkpoint(model, initial_checkpoint)

    is_per_band = model_type in PER_BAND_MODEL_TYPES

    def compute_panels(sample_id, band_a, band_b, *rest):
        band_a, band_b = int(band_a), int(band_b)
        if is_per_band:
            edit_band, flat_slider_values = int(rest[0]), rest[1:]
        else:
            edit_band, flat_slider_values = None, rest
        slider_values = unflatten(flat_slider_values)
        apply_sliders_to_model(model, slider_values, edit_band=edit_band)

        hsi = load_sample(data_path, sample_id).to(device)
        with torch.no_grad():
            hsi_aligned = model(hsi.unsqueeze(0))[0]
            dx_field, dy_field, _ = get_display_fields(model, SURFACE_GRID_RES, SURFACE_GRID_RES)

        raw_a, raw_b = hsi[band_a], hsi[band_b]
        aligned_a, aligned_b = hsi_aligned[band_a], hsi_aligned[band_b]

        return (
            render_gray(raw_a),
            render_edges(edge_extractor, raw_a),
            render_gray(raw_b),
            render_edges(edge_extractor, raw_b),
            render_overlap(edge_extractor, raw_a, raw_b),
            render_overlap(edge_extractor, aligned_a, aligned_b),
            render_field_surface(dx_field[band_a], dx_field[band_b], band_a, band_b, "dx(x, y)"),
            render_field_surface(dy_field[band_a], dy_field[band_b], band_a, band_b, "dy(x, y)"),
        )

    # ---- slider bookkeeping: build once, flatten/unflatten for Gradio's flat callback signature ----
    param_sliders: list[gr.Slider] = []
    slider_layout: list[tuple[str, int]] = []  # (group_key, count), in the order sliders were added
    slider_groups: dict[str, list[gr.Slider]] = {}  # group_key -> its own slider components

    def add_slider_group(label: str, group_key: str, count: int, minimum: float, maximum: float, step: float):
        sliders = []
        with gr.Row():
            gr.Markdown(f"**{label}**", min_width=90)
            for i in range(count):
                s = gr.Slider(minimum, maximum, value=0.0, step=step, label=f"{group_key}[{i}]", min_width=90)
                sliders.append(s)
                param_sliders.append(s)
        slider_layout.append((group_key, count))
        slider_groups[group_key] = sliders

    def unflatten(flat_values) -> dict[str, list[float]]:
        values, i = {}, 0
        for key, count in slider_layout:
            values[key] = list(flat_values[i : i + count])
            i += count
        return values

    def flatten(values: dict[str, list[float]]) -> list[float]:
        return [v for key, _ in slider_layout for v in values[key]]

    with gr.Blocks(title="Band Alignment Explorer") as demo:
        gr.Markdown(
            "# Band Alignment Explorer\n"
            f"Data: `{data_path}` -- {n_bands} bands -- device: `{device}` -- model: `{model_desc}`"
        )
        status = gr.Markdown(status_text)

        with gr.Row():
            sample_dd = gr.Dropdown(sample_ids, value=sample_ids[0], label="Sample ID")
            band_a_slider = gr.Slider(0, n_bands - 1, value=n_bands // 3, step=1, label="Band A")
            band_b_slider = gr.Slider(0, n_bands - 1, value=2 * n_bands // 3, step=1, label="Band B")

        def big_image(label: str) -> gr.Image:
            # format="png" (lossless, unlike the default webp) and a real fullscreen/zoom button --
            # click any image to pan/zoom at full native resolution.
            return gr.Image(label=label, interactive=False, format="png", buttons=["fullscreen"], height=480)

        with gr.Row():
            img_a_gray = big_image("Band A -- original (gray)")
            img_a_edges = big_image("Band A -- edges")

        with gr.Row():
            img_b_gray = big_image("Band B -- original (gray)")
            img_b_edges = big_image("Band B -- edges")

        with gr.Row():
            overlap_raw_img = big_image("Edge overlap -- RAW (red=A, blue=B)")
            overlap_aligned_img = big_image("Edge overlap -- ALIGNED (current parameters)")

        with gr.Accordion("Band-alignment model parameters", open=True):
            with gr.Row():
                reset_btn = gr.Button("Reset to identity")
                ckpt_path_box = gr.Textbox(
                    value=str(initial_checkpoint) if initial_checkpoint else "",
                    label="Checkpoint path", scale=3,
                )
                load_ckpt_btn = gr.Button("Load checkpoint", scale=1)

            with gr.Row():
                with gr.Column(scale=3):
                    if model_type == "affine":
                        gr.Markdown(
                            "Each of `dx`, `dy`, `log_scale` is a wavelength polynomial applied "
                            "uniformly across the image (no spatial field)."
                        )
                        for name in QUANTITIES:
                            add_slider_group(name, name, poly_degree + 1, -0.15, 0.15, 0.001)
                    elif model_type == "spatial":
                        for name in QUANTITIES:
                            with gr.Tab(name):
                                gr.Markdown(
                                    "`dc` = constant (position-independent) term, own wavelength polynomial.\n\n"
                                    "`magnitude` = wavelength polynomial scaling the one shared spatial `shape` "
                                    "below (field-dependent term = magnitude(band) * shape)."
                                )
                                add_slider_group("dc", f"dc_{name}", poly_degree + 1, -0.15, 0.15, 0.001)
                                add_slider_group("magnitude", f"magnitude_{name}", poly_degree + 1, -0.15, 0.15, 0.001)
                                if n_field_terms > 0:
                                    add_slider_group("shape", f"shape_{name}", n_field_terms, -3.0, 3.0, 0.01)
                    else:  # independent or free_affine: one band's free parameters at a time
                        edit_band_slider = gr.Slider(0, n_bands - 1, value=n_bands // 3, step=1, label="Edit band")
                        if model_type == "independent":
                            gr.Markdown(
                                "Independent per-band 2D polynomial in image position (x, y) -- no "
                                "wavelength smoothing, no shared shape, no scale term. Pick a band "
                                "above to view/edit its own `dx`/`dy` polynomial (independent of "
                                "Band A/B, which only control the image panels) -- moving it reloads "
                                "that band's own coefficients."
                            )
                            for name in ("dx", "dy"):
                                with gr.Tab(name):
                                    add_slider_group(name, name, n_spatial_terms, -0.15, 0.15, 0.001)
                        else:  # free_affine
                            gr.Markdown(
                                "Fully independent per-band (dx, dy, log_scale) -- no wavelength "
                                "smoothing, no spatial field (the free-parameter ablation of "
                                "`affine`). Pick a band above to view/edit its own triplet "
                                "(independent of Band A/B, which only control the image panels) -- "
                                "moving it reloads that band's own coefficients."
                            )
                            for name in QUANTITIES:
                                add_slider_group(name, name, 1, -0.15, 0.15, 0.001)

                with gr.Column(scale=2):
                    gr.Markdown("**Learned field, both selected bands overlaid** (red = Band A, blue = Band B)")
                    dx_plot = gr.Plot(label="dx(x, y)")
                    dy_plot = gr.Plot(label="dy(x, y)")

        outputs = [img_a_gray, img_a_edges, img_b_gray, img_b_edges, overlap_raw_img, overlap_aligned_img, dx_plot, dy_plot]
        all_inputs = [sample_dd, band_a_slider, band_b_slider]
        if is_per_band:
            all_inputs += [edit_band_slider]
        all_inputs += param_sliders

        if is_per_band:
            # All param sliders belong to whichever band is currently selected for editing, so
            # reloading them on a band switch is just re-reading the model at the new band index.
            def on_edit_band_change(edit_band):
                values = slider_values_from_model(model, edit_band=int(edit_band))
                return [gr.update(value=v) for v in flatten(values)]

            edit_band_slider.change(on_edit_band_change, inputs=[edit_band_slider], outputs=param_sliders).then(
                compute_panels, inputs=all_inputs, outputs=outputs
            )
            for trigger in [sample_dd, band_a_slider, band_b_slider, *param_sliders]:
                trigger.change(compute_panels, inputs=all_inputs, outputs=outputs)

            def on_reset(edit_band):
                edit_band = int(edit_band)
                values = identity_slider_values(model)
                apply_sliders_to_model(model, values, edit_band=edit_band)
                values = slider_values_from_model(model, edit_band=edit_band)
                return flatten(values) + ["Reset to identity."]

            def on_load_checkpoint(path_str, edit_band):
                msg = try_load_checkpoint(model, Path(path_str))
                values = slider_values_from_model(model, edit_band=int(edit_band))
                return flatten(values) + [msg]

            reset_inputs = [edit_band_slider]
            ckpt_inputs = [ckpt_path_box, edit_band_slider]
        else:
            for trigger in [sample_dd, band_a_slider, band_b_slider, *param_sliders]:
                trigger.change(compute_panels, inputs=all_inputs, outputs=outputs)

            def on_reset():
                values = identity_slider_values(model)
                apply_sliders_to_model(model, values)
                values = slider_values_from_model(model)
                return flatten(values) + ["Reset to identity."]

            def on_load_checkpoint(path_str):
                msg = try_load_checkpoint(model, Path(path_str))
                values = slider_values_from_model(model)
                return flatten(values) + [msg]

            reset_inputs = None
            ckpt_inputs = [ckpt_path_box]

        reset_btn.click(
            on_reset, inputs=reset_inputs, outputs=param_sliders + [status]
        ).then(compute_panels, inputs=all_inputs, outputs=outputs)
        load_ckpt_btn.click(
            on_load_checkpoint, inputs=ckpt_inputs, outputs=param_sliders + [status]
        ).then(compute_panels, inputs=all_inputs, outputs=outputs)

        demo.load(compute_panels, inputs=all_inputs, outputs=outputs)

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_path", type=Path, default=DEFAULT_DATA_PATH, help="Directory containing the .mat samples")
    parser.add_argument(
        "--model_type", type=str, choices=MODEL_TYPES, default=None,
        help="Which calibration.py model to load/tune. Auto-detected from --checkpoint when omitted; defaults to 'spatial' with no checkpoint.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional band-alignment checkpoint to warm-start from")
    parser.add_argument(
        "--poly_degree", type=int, default=None,
        help="Wavelength polynomial degree (affine/spatial only). Auto-detected from --checkpoint when omitted; defaults to 3 with no checkpoint.",
    )
    parser.add_argument(
        "--spatial_degree", type=int, default=None,
        help="Spatial polynomial degree (spatial/independent only; unused for affine/free_affine). Auto-detected from --checkpoint when omitted; defaults to 2 with no checkpoint.",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind address (0.0.0.0 for remote/headless access)")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Also create a public Gradio share link")
    args = parser.parse_args()

    model_type, poly_degree, spatial_degree = args.model_type, args.poly_degree, args.spatial_degree
    if args.checkpoint is not None:
        inferred = infer_model_config(args.checkpoint)
        model_type = model_type or inferred["model_type"]
        if model_type != inferred["model_type"]:
            print(
                f"WARNING: --model_type={model_type!r} was given explicitly, but {args.checkpoint} "
                f"looks like a {inferred['model_type']!r} checkpoint -- loading it will likely fail."
            )
        poly_degree = inferred["poly_degree"] if poly_degree is None else poly_degree
        spatial_degree = inferred["spatial_degree"] if spatial_degree is None else spatial_degree
    model_type = model_type or "spatial"
    poly_degree = 3 if poly_degree is None else poly_degree
    spatial_degree = 2 if spatial_degree is None else spatial_degree

    app = build_app(args.data_path, model_type, poly_degree, spatial_degree, args.checkpoint)
    app.launch(server_name=args.host, server_port=args.port, share=args.share)
