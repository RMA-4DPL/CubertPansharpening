from pathlib import Path
from typing import Callable, Optional

import torch
from torch.utils.data import DataLoader
from omegaconf import DictConfig
import matplotlib
import matplotlib.pyplot as plt
import wandb
from skimage.io import imsave

from cubert_pansharp.models import SuperResolutionModel
from cubert_pansharp.preprocessing.fcc import color_system_cubert_x20

def build_report_function(report_fn_name: str) -> Callable:
    if report_fn_name == "report_fusion_superresolution":
        return report_fusion_superresolution
    elif report_fn_name == "report_fusion_superresolution_plotless":
        return report_fusion_superresolution_plotless
    else:
        raise ValueError(f"Report function {report_fn_name} not recognized/supported.")

def report_fusion_superresolution_plotless(
    save_folder: Path,
    val_dataset: DataLoader,
    model: SuperResolutionModel,
    cfg: DictConfig,
    epoch: Optional[int] = None) -> None:
    model.eval()

    if epoch is not None:
        save_folder = save_folder / f"epoch_{epoch:04d}"
    save_folder.mkdir(parents=True, exist_ok=True)

    batch = next(iter(val_dataset))
    input_hsi, input_msi = batch["lr_hsi"], batch["hr_msi"]

    target = None
    if "hr_hsi" in batch:
        target = batch["hr_hsi"].to(model._device)

    input_hsi = input_hsi.to(model._device)
    input_msi = input_msi.to(model._device)

    if "sample_id" in batch:
        sample_id = batch["sample_id"]
        output = model.inference(input_hsi, input_msi, sample_id)
    else:
        output = model.inference(input_hsi, input_msi)
    
    input_hsi = input_hsi.cpu().numpy().transpose(0, 2, 3, 1)  # Convert to [N, H, W, C]
    input_msi = input_msi.cpu().numpy().transpose(0, 2, 3, 1)  # Convert to [N, H, W, C]
    output = output.cpu().detach().numpy().transpose(0, 2, 3, 1)  # Convert to [N, H, W, C] 

    if target is not None:
        target = target.cpu().numpy().transpose(0, 2, 3, 1)  # Convert to [N, H, W, C]

    color_system = color_system_cubert_x20()

    for i in range(input_hsi.shape[0]):
        input_hsi_rgb = (color_system.spec_to_rgb(input_hsi[i]) * 255).astype("uint8")
        input_msi_rgb = (input_msi[i].squeeze() * 255).astype("uint8")
        output_rgb = (color_system.spec_to_rgb(output[i]) * 255).astype("uint8")
        if target is not None:
            target_rgb = (color_system.spec_to_rgb(target[i]) * 255).astype("uint8")
        
        imsave(save_folder / f"input_hsi_{i}.png", input_hsi_rgb)
        imsave(save_folder / f"input_msi_{i}.png", input_msi_rgb)
        imsave(save_folder / f"output_{i}.png", output_rgb)
        
        if target is not None:
            imsave(save_folder / f"target_{i}.png", target_rgb)



def report_fusion_superresolution(
    save_folder: Path,
    val_dataset: DataLoader,
    model: SuperResolutionModel,
    cfg: DictConfig,
    epoch: Optional[int] = None) -> None:
    matplotlib.use("Agg")

    model.eval()

    save_folder.mkdir(parents=True, exist_ok=True)

    batch = next(iter(val_dataset))
    input_hsi, input_msi = batch["lr_hsi"], batch["hr_msi"]

    target = None
    if "hr_hsi" in batch:
        target = batch["hr_hsi"].to(model._device)

    input_hsi = input_hsi.to(model._device)
    input_msi = input_msi.to(model._device)

    if "sample_id" in batch:
        sample_id = batch["sample_id"]
        output = model.inference(input_hsi, input_msi, sample_id)
    else:
        output = model.inference(input_hsi, input_msi)

    input_hsi = input_hsi.cpu().numpy().transpose(0, 2, 3, 1)  # Convert to [N, H, W, C]
    input_msi = input_msi.cpu().numpy().transpose(0, 2, 3, 1)  # Convert to [N, H, W, C]
    output = output.cpu().detach().numpy().transpose(0, 2, 3, 1)  # Convert to [N, H, W, C]

    if target is not None:
        target = target.cpu().numpy().transpose(0, 2, 3, 1)  # Convert to [N, H, W, C]

    color_system = color_system_cubert_x20()

    ncols = 3 + (1 if target is not None else 0)
    fig, axis = plt.subplots(nrows=input_hsi.shape[0], ncols=ncols, figsize=(5 * ncols, 5 * input_hsi.shape[0]))

    for i in range(input_hsi.shape[0]):
        axis_row = axis[i] if input_hsi.shape[0] > 1 else axis

        axis_row[0].imshow(
            color_system.spec_to_rgb(input_hsi[i]))
        axis_row[0].set_title("Input HSI (RGB Composite)")
        axis_row[0].axis("off")

        axis_row[1].imshow(input_msi[i], cmap="gray")
        axis_row[1].set_title("Input MSI")
        axis_row[1].axis("off")

        axis_row[2].imshow(color_system.spec_to_rgb(output[i]))
        axis_row[2].set_title("Output (RGB Composite)")
        axis_row[2].axis("off")

        if target is not None:
            axis_row[-1].imshow(color_system.spec_to_rgb(target[i]))
            axis_row[-1].imshow(color_system.spec_to_rgb(target[i]))
            axis_row[-1].set_title("Ground Truth HSI (RGB Composite)")
            axis_row[-1].axis("off")
        else:
            axis_row[-1].axis("off")

    fig.tight_layout()

    if epoch is not None:
        save_path = save_folder / "report_fusion_superresolution" / f"epoch_{epoch:04d}.png"
    else:
        save_path = save_folder / "report_fusion_superresolution.png"
    
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(save_path.as_posix())

    if cfg.wandb.enable and cfg.wandb.save_visual_reports:
        save_title = f"Super-Resolution Report {epoch}" if epoch is not None else "Super-Resolution Report"
        wandb.log({save_title: wandb.Image(save_path)})

    plt.close(fig)
