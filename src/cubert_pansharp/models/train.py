from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR
import wandb
import numpy as np
from omegaconf import DictConfig
from omegaconf import OmegaConf
import hydra

from cubert_pansharp.logging import get_logger
from cubert_pansharp.models import SuperResolutionModel
from cubert_pansharp.models.report import build_report_function

logger = get_logger()


def get_optimizer(optimizer_name: str, model: nn.Module, learning_rate: float) -> torch.optim.Optimizer:
    if optimizer_name == "adam":
        optimizer =  torch.optim.Adam(model.parameters(), lr=learning_rate)
    else:
        raise ValueError(f"Optimizer {optimizer_name} not recognized/supported.")
    return optimizer

def get_linear_schedule_with_warmup(optimizer: torch.optim.Optimizer, num_warmup_steps: int, num_training_steps: int, last_epoch=-1):
    def lr_lambda(current_step):
        learning_rate = max(0.0, 1. - (float(current_step) / float(num_training_steps)))
        learning_rate *= min(1.0, float(current_step) / float(num_warmup_steps))
        return learning_rate

    return LambdaLR(optimizer, lr_lambda, last_epoch)

def get_scheduler(scheduler_name: str, optimizer: torch.optim.Optimizer, num_epochs: int, final_lr: float, scheduler_patience: Optional[int] = 30, scheduler_factor: Optional[float] = 0.5, warmup_epochs: Optional[int] = 10):
    if scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=optimizer, T_max=num_epochs, eta_min=final_lr
        )
    elif scheduler_name == "cosine_warm_restarts":
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer=optimizer, T_0=num_epochs // 4, T_mult=1, eta_min=final_lr
        )
    elif scheduler_name == "linear_warmup":
        return get_linear_schedule_with_warmup(
            optimizer=optimizer, num_warmup_steps=warmup_epochs, num_training_steps=num_epochs
        )
    elif scheduler_name == "plateau":
        if scheduler_patience is None or scheduler_factor is None:
            raise ValueError("Scheduler patience and factor must be provided for plateau scheduler.")
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer=optimizer, mode="min", factor=scheduler_factor, patience=scheduler_patience, verbose=True
        )
    elif scheduler_name == "none":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    else:
        raise ValueError(f"Unknown scheduler name: {scheduler_name}. Available options: 'cosine', 'cosine_warm_restarts', 'linear_warmup', 'plateau'.")


def is_metric_better(metric: float, best_metric: float, metric_name: str = "Loss") -> bool:
    return metric < best_metric


def train_superresolution(
    model: SuperResolutionModel,
    device: torch.device,
    dataloader: DataLoader,
    val_dataloader: Optional[DataLoader],
    save_folder: Path,
    cfg: DictConfig,
) -> SuperResolutionModel:
    model = model.to(device)

    if not save_folder.exists():
        save_folder.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created empty directory: {save_folder.as_posix()}.")
    elif not save_folder.is_dir():
        raise NotADirectoryError(f"The provided path {save_folder.as_posix()} is not a directory.")

    optimizer = get_optimizer(cfg.optimizer.name, model, cfg.optimizer.learning_rate)
    scheduler = get_scheduler(cfg.scheduler.name, optimizer, cfg.training.num_epochs, cfg.scheduler.final_lr, cfg.scheduler.patience, cfg.scheduler.factor, cfg.scheduler.warmup_epochs)

    start_epoch = 0

    if cfg.wandb.enable:
        wandb.init(
            project=cfg.wandb.project,
            name=cfg.wandb.name,
            config=OmegaConf.to_container(cfg)
        )

    best_metric = np.inf

    # Build-up report function
    report_fn = None
    if cfg.report.enabled:
        report_fn = build_report_function(cfg.report.report_fn)

    try:
        for epoch in range(start_epoch, cfg.training.num_epochs):
            logger.info("Running training...")
            epoch_stats = model.train_epoch(
                optimizer, dataloader, epoch
            )

            log_message = f"Epoch {epoch+1}/{cfg.training.num_epochs} "
            for stat_name, value in epoch_stats.items():
                if cfg.wandb.enable:
                    wandb.log({f"Train/{stat_name}": value}, step=epoch + 1)
                log_message += f"| {stat_name} = {value} "

            logger.info(log_message)

            results = None
            if val_dataloader is not None:
                if cfg.training.validate_interval and (epoch % cfg.training.validate_interval == 0):
                    logger.info("Running validation...")
                    _, results = model.validate(val_dataloader, epoch)

                    log_message = f"Epoch {epoch+1}/{cfg.training.num_epochs}"
                    for name, value in results.items():
                        if cfg.wandb.enable:
                            wandb.log({f"Val/{name}": value}, step=epoch + 1)
                        log_message += f" | {name} = {value}"

                    logger.info("Validation: " + log_message)

                    scheduler_metric_loss = cfg.scheduler.metric
                    if scheduler_metric_loss not in results:
                        raise ValueError(
                            f"Scheduler metric '{cfg.scheduler.metric}' not found in validation metrics. Available metrics: {list(results.keys())}"
                        )

                    if is_metric_better(results[cfg.scheduler.metric], best_metric, cfg.scheduler.metric):
                        best_metric = results[cfg.scheduler.metric]
                        model.save(save_folder / "model_best.pth")
                        logger.info(f"New best model saved with {cfg.scheduler.metric}: {best_metric:.4f}")

                    # Generate a visual report
                    if report_fn is not None:
                        if (epoch % cfg.report.interval_epoch) == 0:
                            logger.info("Generating visual report on epoch: %d", epoch)
                            report_fn(save_folder, val_dataloader, model, cfg, epoch)

            if cfg.scheduler.name == "plateau" and results is not None:
                scheduler.step(results[cfg.scheduler.metric])
            else:
                scheduler.step()

            if cfg.wandb.enable:
                wandb.log({"Train/Learning_Rate": scheduler.get_last_lr()[0]}, step=epoch + 1)
            logger.info("LR value set to %s", scheduler.get_last_lr()[0])

            # Print the memory consumption of the model
            torch.cuda.synchronize(device)
            memory_allocated = torch.cuda.memory_allocated(device) / (1024 ** 2)  # Convert to MB
            memory_reserved = torch.cuda.memory_reserved(device) / (1024 ** 2)  # Convert to MB
            logger.info(f"Epoch {epoch+1}: Memory allocated: {memory_allocated:.2f} MB, Memory reserved: {memory_reserved:.2f} MB")

            # Save the model at regular intervals if enabled
            if cfg.training.get("save_interval", None) is not None:
                if epoch % cfg.training.save_interval == 0:
                    model_save_path = save_folder / f"model_epoch_{epoch}.pth"
                    model.save(model_save_path)
                    logger.info(f"Model saved at epoch {epoch+1} to: {model_save_path.as_posix()}")


    except KeyboardInterrupt:
        logger.error("Training interrupted by user.")

    logger.info("Model trained successfully.")
    model.eval()

    if save_folder is not None:
        model_final_save_path = save_folder / "model_final.pth"
        logger.info("Saving final model to: %s", model_final_save_path.as_posix())
        model.save(model_final_save_path)
    
    logger.info("Loading the model weights from the best epoch.")
    if best_metric < np.inf:
        model_save_path = save_folder / "model_best.pth"
        if not model_save_path.exists():
            logger.error("Couldn't load the model by its best weights, the file doesn't exist: %s", model_save_path.as_posix())
            return model
        model_weights = torch.load(model_save_path, map_location=device, weights_only=False)  # Weights only to avoid issues with DictConfig serialization
        model.load_state_dict(model_weights["model_state_dict"])
    
    # Saving the final model to wandb
    if cfg.wandb.enable and cfg.wandb.save_final_model:
        wandb.save(model_final_save_path.as_posix())

    wandb.finish()
    return model
