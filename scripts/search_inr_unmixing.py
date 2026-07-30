"""Optimization pipeline for the INR unmixing network."""

from pathlib import Path

import torch
import optuna
import numpy as np
from omegaconf import DictConfig

from cubert_pansharp.models import SuperResolutionModel
from cubert_pansharp.utils.device import load_device
from cubert_pansharp.logging import get_logger
from cubert_pansharp.utils.notifications import send_pushover_message
from cubert_pansharp.io.dataset import get_dataloader
from cubert_pansharp.models.train import train_superresolution

logger = get_logger()

DATA_PATH = Path("/mnt/userdata/darcou/ssd/UniBwM/cubert_scenario_30m/data_aligned_400_wald_full")
TRAIN_SPLIT_PATH = Path("/mnt/userdata/darcou/ssd/UniBwM/cubert_scenario_30m/train_splits.txt")
VAL_SPLIT_PATH = Path("/mnt/userdata/darcou/ssd/UniBwM/cubert_scenario_30m/val_splits.txt")
HSI_BANDS = 164
MSI_BANDS = 1
PSF_MODEL_PATH = Path("/mnt/userdata/darcou/ssd/UniBwM/cubert_scenario_30m/outputs/psf_srf_cubert30m_wald/best_psf_model_ssim.pth")
SRF_MODEL_PATH = Path("/mnt/userdata/darcou/ssd/UniBwM/cubert_scenario_30m/outputs/psf_srf_cubert30m_wald/best_srf_model_psnr.pth")
SCALE = 4
BATCH_SIZE = 4
NUM_EPOCHS = 300
SAVE_FOLDER_ROOT = Path("/mnt/userdata/darcou/ssd/UniBwM/cubert_scenario_30m/outputs/optuna_inr_unmixing/")

N_TRIALS = 100
N_JOBS = 2
GPU_IDS = np.arange(N_JOBS, dtype=int).tolist()

def make_objective():
    
    def objective(trial: optuna.Trial) -> float:
        # Load device
        embed_dim: int = trial.suggest_int("embed_dim", low=64, high=512, step=4)
        coord_dim = 64
        # coord_dim: int = trial.suggest_int("coord_dim", 16, 256)
        base_omega: float = trial.suggest_float("base_omega", 1.0, 100.0)
        num_endmembers: int = trial.suggest_int("num_endmembers", 4, 64)
        base_lr: float = trial.suggest_float("base_lr", 1e-4, 1e-2, log=True)

        # Create random folder name
        folder_name = f"trial_{trial.number}_embed{embed_dim}_coord{coord_dim}_omega{base_omega:.2f}_endmembers{num_endmembers}_lr{base_lr:.5f}"
        save_folder = SAVE_FOLDER_ROOT / folder_name
        save_folder.mkdir(parents=True, exist_ok=True)

        model_cfg = DictConfig({
            "name": "unsupervised_unmixing_inr",
            "hsi_bands": HSI_BANDS,
            "msi_bands": MSI_BANDS,
            "embed_dim": embed_dim,
            "num_blocks": 4,
            "coord_dim": coord_dim,
            "num_endmembers": num_endmembers,
            "base_omega": base_omega,
            "srf_model_path": SRF_MODEL_PATH,
            "psf_model_path": PSF_MODEL_PATH,
            "psf_kernel_size": 7,
            "freeze_psf": False,
            "freeze_srf": False,
            "srf_model_type": "linear",
            "scale": SCALE,
        })

        device_number = trial.number % len(GPU_IDS)
        device = load_device(gpu_id=GPU_IDS[device_number])

        sr_model = SuperResolutionModel.build_model(model_cfg)
        sr_model = sr_model.to(device)

        torch.manual_seed(2049)
        torch.cuda.manual_seed_all(2049)
        np.random.seed(2049)

        train_dataloader = get_dataloader(
            root_dir=DATA_PATH,
            batch_size=BATCH_SIZE,
            device=device,
            transform_cfg=None,
            augmentation_cfg=None,
            selected_files=TRAIN_SPLIT_PATH,
            keep_in_memory=False,
            shuffle=True,
            num_workers=2,
        )
        val_dataloader = get_dataloader(
            root_dir=DATA_PATH,
            batch_size=BATCH_SIZE,
            device=device,
            transform_cfg=None,
            augmentation_cfg=None,
            selected_files=VAL_SPLIT_PATH,
            keep_in_memory=False,
            shuffle=False,
            num_workers=2,
        )

        train_configuration = DictConfig({
            "optimizer": {
                "name": "adam",
                "learning_rate": base_lr,
            },
            "scheduler": {
                "name": "cosine",
                "final_lr": base_lr * 1e-2,
                "patience": 10,
                "factor": 0.5,
                "metric": "Loss",
                "warmup_epochs": int(0.1 *  NUM_EPOCHS),
            },
            "training": {
                "num_epochs": NUM_EPOCHS,
                "batch_size": BATCH_SIZE,
                "save_interval": 10,
            },
            "wandb": {
                "enable": False,
                "name": "unknown",
                "project": "uhuh",
                "save_visual_reports": True,
                "save_final_model": True,
            },
            "report": {
                "report_fn": "report_fusion_superresolution_plotless",
                "enabled": True,
                "interval_epoch": 10,
            },
        })

        try:
            sr_model = train_superresolution(
                model=sr_model,
                device=device,
                dataloader=train_dataloader,
                val_dataloader=val_dataloader,
                save_folder=save_folder,
                cfg=train_configuration,
            )

            # Get the final validation loss
            _, final_results = sr_model.validate(val_dataloader, NUM_EPOCHS - 1)

            return final_results["PSNR"]
        except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
            if "out of memory" in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
                # Clear CUDA cache to prevent fragmentation for the next trial
                torch.cuda.empty_cache()
                send_pushover_message(f"Trial {trial.number} with parameters {trial.params} failed due to OOM. Pruning trial.")
                
                # Optuna marks this as PRUNED so the TPE learns to avoid these zones.
                raise optuna.TrialPruned()
            else:
                raise e

    return objective

if __name__ == "__main__":
    sampler = optuna.samplers.TPESampler(seed=2049)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        storage="sqlite:///optuna_inr_unmixing_study.db",
        study_name="inr_unmixing_study",
        load_if_exists=True,
    )

    send_pushover_message("Starting Optuna hyperparameter optimization for INR unmixing network.")

    try:
        study.optimize(
            make_objective(),
            n_trials=N_TRIALS,
            n_jobs=N_JOBS,
            timeout=None,
        )
    except Exception as e:
        send_pushover_message(f"Optuna hyperparameter optimization for INR unmixing network failed with error: {e}")
        raise e
    
    best_trial = study.best_trial

    print(f"Best trial: {best_trial.number}")
    print(f"Best trial parameters: {best_trial.params}")
    send_pushover_message(f"Optuna optimization finished with best PSNR: {best_trial.number} for parameters: {best_trial.params}")
