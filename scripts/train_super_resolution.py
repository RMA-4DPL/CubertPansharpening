"""Self-supervised pretraining script for Tamacare models. Multiple modalities are included in the input data, 
allowing the pretraining to learn cross-modal relationships and create robust representations.
"""
from pathlib import Path

import hydra
from omegaconf import OmegaConf, DictConfig
import torch
import torch.multiprocessing as mp
import numpy as np

from cubert_pansharp.logging import get_logger
from cubert_pansharp.utils.device import load_device, compute_model_size
from cubert_pansharp.io.dataset import get_dataloader
from cubert_pansharp.models import SuperResolutionModel
from cubert_pansharp.models.train import train_superresolution


logger = get_logger()

@hydra.main(version_base=None, config_path="../config/", config_name="default_super_resolution")
def main(cfg: DictConfig):
    mp.set_start_method("spawn", force=True)

    save_path: Path = Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)  # type: ignore

    logger.info("Training SuperResolution model...")

    logger.info("Loading device...")
    device = load_device(cfg.data.gpu_id)
    logger.info(f"Using device: {device}")

    logger.info("Configuration:\n" + OmegaConf.to_yaml(cfg))

    sr_model = SuperResolutionModel.build_model(cfg)
    sr_model = sr_model.to(device)

    model_size = compute_model_size(sr_model, unit="MB")
    logger.info(f"Model loaded with size: {model_size:.2f} MB")

    logger.info("Loading data...")

    # Set random seeds for reproducibility in the training data shuffle
    torch.manual_seed(cfg.data.seed)
    torch.cuda.manual_seed_all(cfg.data.seed)
    np.random.seed(cfg.data.seed)

    train_dataloader = get_dataloader(
        Path(cfg.data.train_root_path),
        cfg.training.batch_size,
        device,
        cfg.data.transform,
        cfg.data.augmentation,
        cfg.data.train_splits,
        cfg.data.keep_in_memory,
        cfg.data.shuffle_train,
        cfg.data.num_workers,
    )
    val_dataloader = get_dataloader(
        Path(cfg.data.val_root_path),
        cfg.training.batch_size,
        device,
        cfg.data.transform,
        None,
        cfg.data.val_splits,
        cfg.data.keep_in_memory,
        False,
        cfg.data.num_workers,
    )

    logger.info("Starting training...")
    train_superresolution(
        model=sr_model,
        device=device,
        dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        save_folder=save_path,
        cfg=cfg,
    )

if __name__ == "__main__":
    main()
