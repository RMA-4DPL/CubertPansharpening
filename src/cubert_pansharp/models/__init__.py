from abc import ABC, abstractmethod
from pathlib import Path
from typing import override

import torch
import torch.nn as nn
from omegaconf import DictConfig

from cubert_pansharp.logging import get_logger

logger = get_logger()

class SuperResolutionModel(ABC, nn.Module):

    model_cfg: DictConfig

    def __init__(self):
        super().__init__()
        self._val_dataset_statistics = None

    @property
    def _device(self):
        return next(self.parameters(), self.buffers()).device  # type: ignore

    @abstractmethod
    def loss(self, outputs: torch.Tensor, inputs: torch.Tensor, epoch: int = 0, **kwargs) -> tuple[torch.Tensor, dict]:
        pass

    @abstractmethod
    def train_epoch(self, optimizer: torch.optim.Optimizer, dataloader: torch.utils.data.DataLoader, epoch: int = 0) -> dict:
        pass

    @abstractmethod
    def validate(self, dataloader: torch.utils.data.DataLoader, epoch: int = 0, **kwargs) -> tuple[float, dict]:
        pass

    def inference(self, hsi: torch.Tensor, msi: torch.Tensor | None = None) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            hsi = hsi.to(self._device)
            if msi is not None:
                msi = msi.to(self._device)
            output, _ = self.forward(hsi, msi)
        return output

    @staticmethod
    def build_model(cfg: DictConfig) -> "SuperResolutionModel":
        from cubert_pansharp.models.fusion import RCAMFusionNetwork, RCAMUnsupervisedFusionNetwork
        from cubert_pansharp.models.daem import DAEM
        from cubert_pansharp.models.mossfuse import MossFuse
        from cubert_pansharp.models.dmzs import DMZSGuidance
        from cubert_pansharp.models.plrdiff import PLRDiff
        from cubert_pansharp.models.bicubic import BicubicModel
        from cubert_pansharp.models.hysure import HySure
        from cubert_pansharp.models.gs import GramSchmidtModel
        from cubert_pansharp.models.inr import UnmixingINRNet, UnsupervisedUnmixingINRNet, UnsupervisedUnmixingINRNetV2, UnsupervisedUnmixingINRNetV3
        from cubert_pansharp.models.snlsr import SNLSR, CalibrationSNLSR
        from cubert_pansharp.models.snlsr_v1 import SNLSRv1
        
        if hasattr(cfg, "model"):
            model_cfg = cfg.model  # When initializing new model, full config is provided
        else:  # Loaded model, provided cfg is already the model config itself
            model_cfg = cfg

        if model_cfg.name.lower() == "rcam_fusion":
            model = RCAMFusionNetwork(
                hsi_bands=model_cfg.hsi_bands,
                hsi_width=model_cfg.hsi_width,
                hsi_height=model_cfg.hsi_height,
                msi_bands=model_cfg.msi_bands,
                msi_width=model_cfg.msi_width,
                msi_height=model_cfg.msi_height,
                upsample_steps=model_cfg.upsample_steps,
                n_features=model_cfg.n_features,
                n_dense=model_cfg.n_dense,
                n_rcam=model_cfg.n_rcam,
                part_loss_alpha=model_cfg.part_loss_alpha,
            )
        elif model_cfg.name.lower() == "rcam_fusion_unsupervised":
            model = RCAMUnsupervisedFusionNetwork(
                hsi_bands=model_cfg.hsi_bands,
                hsi_width=model_cfg.hsi_width,
                hsi_height=model_cfg.hsi_height,
                msi_bands=model_cfg.msi_bands,
                msi_width=model_cfg.msi_width,
                msi_height=model_cfg.msi_height,
                srf_model_path=Path(model_cfg.srf_model_path) if hasattr(model_cfg, "srf_model_path") and model_cfg.srf_model_path else None,
                psf_model_path=Path(model_cfg.psf_model_path) if hasattr(model_cfg, "psf_model_path") and model_cfg.psf_model_path else None,
                upsample_steps=model_cfg.upsample_steps,
                n_features=model_cfg.n_features,
                n_dense=model_cfg.n_dense,
                n_rcam=model_cfg.n_rcam,
                part_loss_alpha=model_cfg.part_loss_alpha,
                freeze_srf=model_cfg.freeze_srf,
                freeze_psf=model_cfg.freeze_psf,
            )
        elif model_cfg.name.lower() == "mossfuse":
            model = MossFuse(
                hsi_bands=model_cfg.hsi_bands,
                msi_bands=model_cfg.msi_bands,
                dim=model_cfg.dim,
                num_blocks=model_cfg.num_blocks,
                scale=model_cfg.scale,
                srf_model_path=Path(model_cfg.srf_model_path) if model_cfg.get("srf_model_path") is not None else None,
                psf_model_path=Path(model_cfg.psf_model_path) if model_cfg.get("psf_model_path") is not None else None,
                psf_kernel_size=model_cfg.psf_kernel_size if hasattr(model_cfg, "psf_kernel_size") else 7,
                freeze_srf=model_cfg.freeze_srf if hasattr(model_cfg, "freeze_srf") else False,
                freeze_psf=model_cfg.freeze_psf if hasattr(model_cfg, "freeze_psf") else False,
            )
        elif model_cfg.name.lower() == "daem":
            model = DAEM(
                hsi_bands=model_cfg.hsi_bands,
                msi_bands=model_cfg.msi_bands,
                scale_factor=model_cfg.scale,
                num_endmembers=model_cfg.num_endmembers,
                factors=model_cfg.factors,
                srf_model_path=Path(model_cfg.srf_model_path) if model_cfg.get("srf_model_path") is not None else None,
                psf_model_path=Path(model_cfg.psf_model_path) if model_cfg.get("psf_model_path") is not None else None,
                psf_kernel_size=model_cfg.psf_kernel_size if hasattr(model_cfg, "psf_kernel_size") else 7,
                freeze_srf=model_cfg.freeze_srf if hasattr(model_cfg, "freeze_srf") else False,
                freeze_psf=model_cfg.freeze_psf if hasattr(model_cfg, "freeze_psf") else False,
                srf_model_type=model_cfg.srf_model_type if hasattr(model_cfg, "srf_model_type") else "gaussian",
            )
        elif model_cfg.name.lower() == "plrdiff":
            model = PLRDiff(
                hsi_bands=model_cfg.hsi_bands,
                hsi_height=model_cfg.hsi_height,
                hsi_width=model_cfg.hsi_width,
                msi_bands=model_cfg.msi_bands,
                diffusion_model_path=Path(model_cfg.diffusion_model_path),
                rank=model_cfg.rank,
                diffusion_steps=model_cfg.diffusion_steps,
                acc_steps=model_cfg.acc_steps,
                dropout=model_cfg.dropout,
                seed=model_cfg.seed,
                scale=model_cfg.scale,
                psf_kernel_size=model_cfg.psf_kernel_size,
            )
        elif model_cfg.name.lower() == "dmzs_guidance":
            model = DMZSGuidance(
                hsi_bands=model_cfg.hsi_bands,
                msi_bands=model_cfg.msi_bands,
                scale=model_cfg.scale if hasattr(model_cfg, "scale") else 4,
                hidden_channels=model_cfg.hidden_channels if hasattr(model_cfg, "hidden_channels") else 64,
                num_fusion_blocks=model_cfg.num_fusion_blocks if hasattr(model_cfg, "num_fusion_blocks") else 4,
                num_guidance_steps=model_cfg.num_guidance_steps if hasattr(model_cfg, "num_guidance_steps") else 2,
                guide_channels=model_cfg.guide_channels if hasattr(model_cfg, "guide_channels") else 3,
            )
        elif model_cfg.name.lower() == "bicubic":
            model = BicubicModel(factor=model_cfg.factor if hasattr(model_cfg, "factor") else 4)
        elif model_cfg.name.lower() == "hysure":
            model = HySure(scale=model_cfg.scale if hasattr(model_cfg, "scale") else 4)
        elif model_cfg.name.lower() == "unmixing_inr":
            model = UnmixingINRNet(
                hsi_bands=model_cfg.hsi_bands,
                msi_bands=model_cfg.msi_bands,
                embed_dim=model_cfg.embed_dim,
                num_blocks=model_cfg.num_blocks,
                coord_dim=model_cfg.coord_dim,
                num_endmembers=model_cfg.num_endmembers,
                base_omega=model_cfg.base_omega,
            )
        elif model_cfg.name.lower() == "unsupervised_unmixing_inr":
            model = UnsupervisedUnmixingINRNet(
                hsi_bands=model_cfg.hsi_bands,
                msi_bands=model_cfg.msi_bands,
                embed_dim=model_cfg.embed_dim,
                num_blocks=model_cfg.num_blocks,
                coord_dim=model_cfg.coord_dim,
                num_endmembers=model_cfg.num_endmembers,
                base_omega=model_cfg.base_omega,
                srf_model_path=Path(model_cfg.srf_model_path) if model_cfg.get("srf_model_path") is not None else None,
                psf_model_path=Path(model_cfg.psf_model_path) if model_cfg.get("psf_model_path") is not None else None,
                psf_kernel_size=model_cfg.psf_kernel_size if hasattr(model_cfg, "psf_kernel_size") else 7,
                freeze_srf=model_cfg.freeze_srf if hasattr(model_cfg, "freeze_srf") else False,
                freeze_psf=model_cfg.freeze_psf if hasattr(model_cfg, "freeze_psf") else False,
                srf_model_type=model_cfg.srf_model_type if hasattr(model_cfg, "srf_model_type") else "gaussian",
                scale=model_cfg.scale if hasattr(model_cfg, "scale") else 4
            )
        elif model_cfg.name.lower() == "unsupervised_unmixing_inr_v2":
            model = UnsupervisedUnmixingINRNetV2(
                hsi_bands=model_cfg.hsi_bands,
                msi_bands=model_cfg.msi_bands,
                embed_dim=model_cfg.embed_dim,
                num_blocks=model_cfg.num_blocks,
                coord_dim=model_cfg.coord_dim,
                num_endmembers=model_cfg.num_endmembers,
                base_omega=model_cfg.base_omega,
                srf_model_path=Path(model_cfg.srf_model_path) if model_cfg.get("srf_model_path") is not None else None,
                psf_model_path=Path(model_cfg.psf_model_path) if model_cfg.get("psf_model_path") is not None else None,
                psf_kernel_size=model_cfg.psf_kernel_size if hasattr(model_cfg, "psf_kernel_size") else 7,
                freeze_srf=model_cfg.freeze_srf if hasattr(model_cfg, "freeze_srf") else False,
                freeze_psf=model_cfg.freeze_psf if hasattr(model_cfg, "freeze_psf") else False,
                srf_model_type=model_cfg.srf_model_type if hasattr(model_cfg, "srf_model_type") else "gaussian",
                scale=model_cfg.scale if hasattr(model_cfg, "scale") else 4
            )
        elif model_cfg.name.lower() == "unsupervised_unmixing_inr_v3":
            model = UnsupervisedUnmixingINRNetV3(
                hsi_bands=model_cfg.hsi_bands,
                msi_bands=model_cfg.msi_bands,
                embed_dim=model_cfg.embed_dim,
                num_blocks=model_cfg.num_blocks,
                coord_dim=model_cfg.coord_dim,
                num_endmembers=model_cfg.num_endmembers,
                base_omega=model_cfg.base_omega,
                srf_model_path=Path(model_cfg.srf_model_path) if model_cfg.get("srf_model_path") is not None else None,
                psf_model_path=Path(model_cfg.psf_model_path) if model_cfg.get("psf_model_path") is not None else None,
                psf_kernel_size=model_cfg.psf_kernel_size if hasattr(model_cfg, "psf_kernel_size") else 7,
                freeze_srf=model_cfg.freeze_srf if hasattr(model_cfg, "freeze_srf") else False,
                freeze_psf=model_cfg.freeze_psf if hasattr(model_cfg, "freeze_psf") else False,
                srf_model_type=model_cfg.srf_model_type if hasattr(model_cfg, "srf_model_type") else "gaussian",
                scale=model_cfg.scale if hasattr(model_cfg, "scale") else 4,
                validate_adapt=model_cfg.validate_adapt if hasattr(model_cfg, "validate_adapt") else False,
                endmember_init_method=model_cfg.endmember_init_method if hasattr(model_cfg, "endmember_init_method") else "quantiles",
            )
        elif model_cfg.name.lower() in ("snlsr", "snlsr_v1"):
            # snlsr_v1: checkpoints trained before the bilinear upsampling of SNLSR (see snlsr_v1.py)
            snlsr_cls = SNLSRv1 if model_cfg.name.lower() == "snlsr_v1" else SNLSR
            model = snlsr_cls(
                hsi_bands=model_cfg.hsi_bands,
                msi_bands=model_cfg.msi_bands,
                scale=model_cfg.scale if hasattr(model_cfg, "scale") else 4,
                n_features=model_cfg.n_features if hasattr(model_cfg, "n_features") else 64,
                n_materials=model_cfg.n_materials if hasattr(model_cfg, "n_materials") else 16,
                weight_spectral_loss=model_cfg.weight_spectral_loss if hasattr(model_cfg, "weight_spectral_loss") else 0.1,
                bicubic_skip=model_cfg.bicubic_skip if hasattr(model_cfg, "bicubic_skip") else True,
                freeze_unmixing=model_cfg.freeze_unmixing if hasattr(model_cfg, "freeze_unmixing") else False,
                psf_model_path=Path(model_cfg.psf_model_path) if model_cfg.get("psf_model_path") is not None else None,
                srf_model_path=Path(model_cfg.srf_model_path) if model_cfg.get("srf_model_path") is not None else None,
                freeze_psf=model_cfg.freeze_psf if hasattr(model_cfg, "freeze_psf") else False,
                freeze_srf=model_cfg.freeze_srf if hasattr(model_cfg, "freeze_srf") else False,
                encoder_patch_size=model_cfg.encoder_patch_size if hasattr(model_cfg, "encoder_patch_size") else 4,
                encoder_inner_dim=model_cfg.encoder_inner_dim if hasattr(model_cfg, "encoder_inner_dim") else 32,
                encoder_outer_dim=model_cfg.encoder_outer_dim if hasattr(model_cfg, "encoder_outer_dim") else 128,
                encoder_depth=model_cfg.encoder_depth if hasattr(model_cfg, "encoder_depth") else 2,
                encoder_inner_heads=model_cfg.encoder_inner_heads if hasattr(model_cfg, "encoder_inner_heads") else 2,
                encoder_outer_heads=model_cfg.encoder_outer_heads if hasattr(model_cfg, "encoder_outer_heads") else 4,
                pretrained_snlsr_path=Path(model_cfg.pretrained_snlsr_path) if model_cfg.get("pretrained_snlsr_path") is not None else None,
            )
        elif model_cfg.name.lower() == "calibration_snlsr":
            model = CalibrationSNLSR(
                hsi_bands=model_cfg.hsi_bands,
                msi_bands=model_cfg.msi_bands,
                scale=model_cfg.scale if hasattr(model_cfg, "scale") else 4,
                n_features=model_cfg.n_features if hasattr(model_cfg, "n_features") else 64,
                n_materials=model_cfg.n_materials if hasattr(model_cfg, "n_materials") else 16,
                weight_spectral_loss=model_cfg.weight_spectral_loss if hasattr(model_cfg, "weight_spectral_loss") else 0.1,
                bicubic_skip=model_cfg.bicubic_skip if hasattr(model_cfg, "bicubic_skip") else True,
                freeze_unmixing=model_cfg.freeze_unmixing if hasattr(model_cfg, "freeze_unmixing") else False,
                psf_model_path=Path(model_cfg.psf_model_path) if model_cfg.get("psf_model_path") is not None else None,
                srf_model_path=Path(model_cfg.srf_model_path) if model_cfg.get("srf_model_path") is not None else None,
                freeze_psf=model_cfg.freeze_psf if hasattr(model_cfg, "freeze_psf") else False,
                freeze_srf=model_cfg.freeze_srf if hasattr(model_cfg, "freeze_srf") else False,
                encoder_patch_size=model_cfg.encoder_patch_size if hasattr(model_cfg, "encoder_patch_size") else 4,
                encoder_inner_dim=model_cfg.encoder_inner_dim if hasattr(model_cfg, "encoder_inner_dim") else 32,
                encoder_outer_dim=model_cfg.encoder_outer_dim if hasattr(model_cfg, "encoder_outer_dim") else 128,
                encoder_depth=model_cfg.encoder_depth if hasattr(model_cfg, "encoder_depth") else 2,
                encoder_inner_heads=model_cfg.encoder_inner_heads if hasattr(model_cfg, "encoder_inner_heads") else 2,
                encoder_outer_heads=model_cfg.encoder_outer_heads if hasattr(model_cfg, "encoder_outer_heads") else 4,
                pretrained_snlsr_path=Path(model_cfg.pretrained_snlsr_path) if model_cfg.get("pretrained_snlsr_path") is not None else None,
                band_alignment_poly_degree=model_cfg.band_alignment_poly_degree if hasattr(model_cfg, "band_alignment_poly_degree") else 3,
                band_alignment_weights_path=Path(model_cfg.band_alignment_weights_path) if model_cfg.get("band_alignment_weights_path") is not None else None,
                freeze_band_alignment=model_cfg.freeze_band_alignment if hasattr(model_cfg, "freeze_band_alignment") else False,
                weight_edge_ncc_loss=model_cfg.weight_edge_ncc_loss if hasattr(model_cfg, "weight_edge_ncc_loss") else 0.1,
            )
        elif model_cfg.name.lower() == "gram_schmidt":
            model = GramSchmidtModel(
                model_cfg.scale if hasattr(model_cfg, "scale") else 4,
                model_cfg.eps if hasattr(model_cfg, "eps") else 1e-8,
            )
        else:
            raise ValueError(f"Model {model_cfg.name} not recognized/supported.")

        model.model_cfg = model_cfg
        return model

    def save(self, save_path: Path):
        torch.save(
            {
                "model_state_dict": self.state_dict(),
                "model_cfg": self.model_cfg,
            },
            save_path,
        )

    @staticmethod
    def load(load_path: Path) -> "SuperResolutionModel":
        checkpoint = torch.load(load_path, map_location="cpu", weights_only=False)
        if "model_cfg" not in checkpoint:
            raise ValueError(f"Checkpoint at {load_path} does not contain model configuration.")
        # We avoid loading the pretrained SNLSR model weights when loading a checkpoint, as at this state the encoder/decoder should already be trained.
        if "pretrained_snlsr_path" in checkpoint["model_cfg"]:
            logger.warning(f"Ignoring pretrained SNLSR weights from {checkpoint['model_cfg']['pretrained_snlsr_path']} (the model should already contain pretrained encoder/docoder weights).")
            checkpoint["model_cfg"]["pretrained_snlsr_path"] = None
        # Same for the PSF/SRF initialisation weights: the trained operators are restored from the state dict below.
        for key in ("psf_model_path", "srf_model_path"):
            if checkpoint["model_cfg"].get(key) is not None:
                checkpoint["model_cfg"][key] = None
        model = SuperResolutionModel.build_model(checkpoint["model_cfg"])
        model.load_state_dict(checkpoint["model_state_dict"])
        return model
    
    def load_subset_weights(self, subset_weights: dict | str | Path):
        if isinstance(subset_weights, (str, Path)):
            subset_weights = torch.load(subset_weights, map_location=self._device)["model"]

        own_state = self.state_dict()
        missing_keys = [k for k in subset_weights.keys() if k not in own_state]  # type: ignore
        if len(missing_keys) != 0:
            raise KeyError(f"The following keys are missing in the model state dict: {missing_keys}")
        
        own_state.update(subset_weights)  # type: ignore
        self.load_state_dict(own_state)
