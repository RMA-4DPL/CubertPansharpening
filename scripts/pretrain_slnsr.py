"""Pretrains SNLSR's unmixing stage (`model.spdn` + `model.endmember`) to reconstruct the LR-HSI
from its own abundances, before the full fusion/SR model is trained end-to-end.

Usage:
    python3 scripts/pretrain_slnsr.py \\
        --root_dir /path/to/data_aligned_400_wald_full \\
        --output_path /path/to/outputs/spdn_pretrained.pth \\
        [--train_splits /path/to/train_splits.txt] \\
        [--val_splits /path/to/val_splits.txt] \\
        [...model/training hyperparameters, see --help]
"""

import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import wandb
import torch
from omegaconf import OmegaConf
from torch.optim import Adam
import torch.nn.functional as F
from tqdm import tqdm

from cubert_pansharp.io.dataset import get_dataloader
from cubert_pansharp.utils.device import load_device
from cubert_pansharp.hysure.core import vca
from cubert_pansharp.models.snlsr import SNLSR, CalibrationSNLSR
from cubert_pansharp.models.train import get_scheduler
from cubert_pansharp.models.metrics import compute_sam_torch, compute_metrics_torch
from cubert_pansharp.models.calibration import BandAlignmentModel, EdgeExtractor, edge_ncc_loss
from cubert_pansharp.logging import get_logger

logger = get_logger()


def initialize_endmembers_vca(
    model: SNLSR,
    dataloader: torch.utils.data.DataLoader,
    n_fit_pixels: int = 20000,
    seed: int = 2049,
) -> None:
    """Initializes `model.endmember`'s weights (the shared linear-mixing-model decoder) from
    Vertex Component Analysis endmembers, instead of `nn.Conv2d`'s default random init.

    VCA (`cubert_pansharp.hysure.core.vca`) picks `n_materials` real, denoised pixel spectra from
    `dataloader` as endmembers, by iteratively finding the vertices of the data's simplex under
    the linear mixing model -- see docs/svd_vca_fcls_explained.pdf for the derivation, and
    notebooks/25_unmixing_rank16_baseline.ipynb for the same routine used as an evaluation
    baseline. Starting the decoder from a physically plausible basis rather than noise speeds
    convergence and avoids the degenerate/duplicate endmembers a randomly-initialized unmixing
    autoencoder can collapse to.
    """
    rng = np.random.default_rng(seed)

    pixel_pool = []
    for batch in tqdm(dataloader, desc="Pooling pixels for VCA endmember init"):
        hsi = batch["lr_hsi"].numpy()  # (B, bands, H, W)
        B, C, H, W = hsi.shape
        pixel_pool.append(hsi.transpose(1, 0, 2, 3).reshape(C, -1))  # (bands, B*H*W)
    pixels = np.concatenate(pixel_pool, axis=1)  # (bands, n_pixels)

    if pixels.shape[1] > n_fit_pixels:
        fit_idx = rng.choice(pixels.shape[1], size=n_fit_pixels, replace=False)
        pixels = pixels[:, fit_idx]

    n_materials = model.endmember.weight.shape[1]
    endmembers, _, _ = vca(pixels, endmembers=n_materials, rng=rng)  # (bands, n_materials)

    with torch.no_grad():
        weight = torch.from_numpy(endmembers).float().unsqueeze(-1).unsqueeze(-1)  # (bands, n_materials, 1, 1)
        model.endmember.weight.copy_(weight.to(model.endmember.weight.device))

    logger.info("Initialized endmember decoder from VCA on %d pooled pixels.", pixels.shape[1])


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    data_group = parser.add_argument_group("data")
    data_group.add_argument("--root_dir", type=Path, required=True, help="Directory containing the .mat dataset tiles.")
    data_group.add_argument("--train_splits", type=Path, default=None, help="Text file listing training tile filenames. If omitted, all files under --root_dir are used.")
    data_group.add_argument("--val_splits", type=Path, default=None, help="Text file listing validation tile filenames. If omitted, all files under --root_dir are used for validation too.")
    data_group.add_argument("--num_workers", type=int, default=2)

    output_group = parser.add_argument_group("output")
    output_group.add_argument("--output_path", type=Path, required=True, help="Where to save the best (highest val PSNR) checkpoint.")

    model_group = parser.add_argument_group("model hyperparameters")
    model_group.add_argument("--hsi_bands", type=int, default=164)
    model_group.add_argument("--msi_bands", type=int, default=1)
    model_group.add_argument("--scale", type=int, default=4)
    model_group.add_argument("--n_features", type=int, default=64)
    model_group.add_argument("--n_materials", type=int, default=16)
    model_group.add_argument("--weight_spectral_loss", type=float, default=0.1)
    model_group.add_argument("--bicubic_skip", action=argparse.BooleanOptionalAction, default=True)
    model_group.add_argument("--freeze_unmixing", action=argparse.BooleanOptionalAction, default=False)
    model_group.add_argument("--psf_model_path", type=Path, default=Path.home() / "ssd/UniBwM/cubert_scenario_30m/outputs/best_psf_model_ssim.pth")
    model_group.add_argument("--srf_model_path", type=Path, default=Path.home() / "ssd/UniBwM/cubert_scenario_30m/outputs/best_srf_model_psnr.pth")
    model_group.add_argument("--freeze_psf", action=argparse.BooleanOptionalAction, default=True)
    model_group.add_argument("--freeze_srf", action=argparse.BooleanOptionalAction, default=True)
    model_group.add_argument("--encoder_patch_size", type=int, default=4)
    model_group.add_argument("--encoder_inner_dim", type=int, default=32)
    model_group.add_argument("--encoder_outer_dim", type=int, default=128)
    model_group.add_argument("--encoder_depth", type=int, default=2)
    model_group.add_argument("--encoder_inner_heads", type=int, default=2)
    model_group.add_argument("--encoder_outer_heads", type=int, default=4)
    model_group.add_argument("--band_alignment_path", type=Path, default=Path.home() / "ssd/UniBwM/cubert_scenario_30m/outputs/band_alignment_model.pth")
    model_group.add_argument("--band_alignment_poly_degree", type=int, default=3),
    model_group.add_argument("--weight_edge_ncc_loss", type=float, default=0.1, help="Weight for the edge NCC loss term in the total loss function.")

    init_group = parser.add_argument_group("endmember initialization")
    init_group.add_argument("--init_endmembers", action=argparse.BooleanOptionalAction, default=True, help="Initialize the endmember decoder from VCA instead of random init.")
    init_group.add_argument("--endmember_fit_pixels", type=int, default=20000, help="Number of pooled training pixels VCA is fit on.")

    training_group = parser.add_argument_group("training")
    training_group.add_argument("--batch_size", type=int, default=4)
    training_group.add_argument("--n_epochs", type=int, default=300)
    training_group.add_argument("--base_lr", type=float, default=1e-3)
    training_group.add_argument("--final_lr", type=float, default=1e-5)
    training_group.add_argument("--seed", type=int, default=2049)

    wandb_group = parser.add_argument_group("wandb")
    wandb_group.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True)
    wandb_group.add_argument("--wandb_project", type=str, default="slnsr_tests")
    wandb_group.add_argument("--wandb_name", type=str, default="slnsr_test")

    return parser


def main(args: argparse.Namespace) -> None:
    device = load_device()

    train_loader = get_dataloader(
        root_dir=args.root_dir,
        device=device,
        batch_size=args.batch_size,
        selected_files=args.train_splits,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = get_dataloader(
        root_dir=args.root_dir,
        device=device,
        # get_dataloader always drops the last incomplete batch; a val batch_size > 1 would
        # therefore silently skip validation tiles whenever the split size isn't a multiple of
        # it (or crash outright if the split is smaller than the batch size), so validation
        # always runs one tile at a time regardless of --batch_size.
        batch_size=1,
        selected_files=args.val_splits,
        shuffle=False,
        num_workers=args.num_workers,
    )
    if args.val_splits is None:
        logger.warning("--val_splits not provided: validating on every file under --root_dir (%s).", args.root_dir)

    model = CalibrationSNLSR(
        hsi_bands=args.hsi_bands,
        msi_bands=args.msi_bands,
        scale=args.scale,
        n_features=args.n_features,
        n_materials=args.n_materials,
        weight_spectral_loss=args.weight_spectral_loss,
        bicubic_skip=args.bicubic_skip,
        freeze_unmixing=args.freeze_unmixing,
        psf_model_path=args.psf_model_path,
        srf_model_path=args.srf_model_path,
        freeze_psf=args.freeze_psf,
        freeze_srf=args.freeze_srf,
        encoder_patch_size=args.encoder_patch_size,
        encoder_inner_dim=args.encoder_inner_dim,
        encoder_outer_dim=args.encoder_outer_dim,
        encoder_depth=args.encoder_depth,
        encoder_inner_heads=args.encoder_inner_heads,
        encoder_outer_heads=args.encoder_outer_heads,
        band_alignment_poly_degree=args.band_alignment_poly_degree,
        band_alignment_weights_path=args.band_alignment_path,
        freeze_band_alignment=True,
        weight_edge_ncc_loss=args.weight_edge_ncc_loss,
    ).to(device)

    # `SuperResolutionModel.save`/`.load` round-trip through `model_cfg` (normally set by the
    # hydra-based `SuperResolutionModel.build_model` factory), which a direct `SNLSR(...)`
    # construction like this script's never populates. Set it explicitly, mirroring the "snlsr"
    # branch of `build_model`, so the checkpoint this script saves can be reloaded the same way
    # as one produced by the hydra training pipeline.
    model.model_cfg = OmegaConf.create({
        "name": "snlsr",
        "hsi_bands": args.hsi_bands,
        "msi_bands": args.msi_bands,
        "scale": args.scale,
        "n_features": args.n_features,
        "n_materials": args.n_materials,
        "weight_spectral_loss": args.weight_spectral_loss,
        "bicubic_skip": args.bicubic_skip,
        "freeze_unmixing": args.freeze_unmixing,
        "psf_model_path": args.psf_model_path.as_posix() if args.psf_model_path else None,
        "srf_model_path": args.srf_model_path.as_posix() if args.srf_model_path else None,
        "freeze_psf": args.freeze_psf,
        "freeze_srf": args.freeze_srf,
        "encoder_patch_size": args.encoder_patch_size,
        "encoder_inner_dim": args.encoder_inner_dim,
        "encoder_outer_dim": args.encoder_outer_dim,
        "encoder_depth": args.encoder_depth,
        "encoder_inner_heads": args.encoder_inner_heads,
        "encoder_outer_heads": args.encoder_outer_heads,
    })

    if args.init_endmembers:
        initialize_endmembers_vca(model, train_loader, n_fit_pixels=args.endmember_fit_pixels, seed=args.seed)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.wandb:
        wandb.init(project=args.wandb_project, name=args.wandb_name, config=vars(args))

    optimizer = Adam(list(model.spdn.parameters()) + list(model.endmember.parameters()), lr=args.base_lr)

    scheduler = get_scheduler(
        scheduler_name="cosine",
        optimizer=optimizer,
        num_epochs=args.n_epochs,
        final_lr=args.final_lr,
    )

    best_val_psnr = -np.inf

    try:
        for epoch in tqdm(range(args.n_epochs)):
            model.train()
            train_losses = 0.0

            for batch in train_loader:
                lr_hsi = batch["lr_hsi"].to(device)

                optimizer.zero_grad()

                lr_hsi = model.band_alignment(lr_hsi)  # Apply band alignment before unmixing
                abundances = model.spdn(lr_hsi)
                reconstructed_hsi = model.endmember(abundances)

                loss = F.l1_loss(reconstructed_hsi, lr_hsi)
                spectral_loss = compute_sam_torch(reconstructed_hsi, lr_hsi)

                loss = loss + (args.weight_spectral_loss * spectral_loss)

                train_losses += loss.item()

                loss.backward()
                optimizer.step()

            model.eval()
            val_losses = 0.0
            metric_totals = defaultdict(float)

            for batch in val_loader:
                lr_hsi = batch["lr_hsi"].to(device)

                with torch.no_grad():
                    lr_hsi = model.band_alignment(lr_hsi)  # Apply band alignment before unmixing
                    abundances = model.spdn(lr_hsi)
                    reconstructed_hsi = model.endmember(abundances)

                    val_loss = F.l1_loss(reconstructed_hsi, lr_hsi)
                    val_spectral_loss = compute_sam_torch(reconstructed_hsi, lr_hsi)

                    val_loss = val_loss + (args.weight_spectral_loss * val_spectral_loss)

                    val_losses += val_loss.item()
                    metrics = compute_metrics_torch(reconstructed_hsi, lr_hsi, max_value=1.0, min_value=0.0, upsampling_ratio=args.scale)
                    for key, value in metrics.items():
                        metric_totals[key] += value

            avg_train_loss = train_losses / len(train_loader)
            avg_val_loss = val_losses / len(val_loader)
            avg_metrics = {key: value / len(val_loader) for key, value in metric_totals.items()}

            print(
                f"Epoch [{epoch + 1}/{args.n_epochs}], Train Loss: {avg_train_loss:.4f}, "
                f"Val Loss: {avg_val_loss:.4f}, Val PSNR: {avg_metrics['PSNR']:.4f}, "
                f"Val SSIM: {avg_metrics['SSIM']:.4f}, Val SAM: {avg_metrics['SAM']:.4f}"
            )
            if args.wandb:
                wandb.log({
                    "epoch": epoch + 1,
                    "train_loss": avg_train_loss,
                    "val_loss": avg_val_loss,
                    "val_psnr": avg_metrics["PSNR"],
                    "val_ssim": avg_metrics["SSIM"],
                    "val_sam": avg_metrics["SAM"],
                    "lr": scheduler.get_last_lr()[0],
                })

            if avg_metrics["PSNR"] > best_val_psnr:
                best_val_psnr = avg_metrics["PSNR"]
                model.save(args.output_path)
                logger.info("New best model (Val PSNR: %.4f) saved to: %s", best_val_psnr, args.output_path.as_posix())

            scheduler.step()

    except Exception as e:
        print(f"An error occurred during training: {e}")
    finally:
        if args.wandb:
            wandb.finish()

    if best_val_psnr == -np.inf:
        logger.warning("Training never completed a validation pass; nothing was saved to %s.", args.output_path.as_posix())


if __name__ == "__main__":
    main(build_arg_parser().parse_args())
