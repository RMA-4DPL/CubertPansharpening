from pathlib import Path
from typing import Callable, Optional

import torch
from torch.utils.data import DataLoader
from omegaconf import DictConfig
import matplotlib
import matplotlib.pyplot as plt
import wandb

from cubert_pansharp.models import SuperResolutionModel
from cubert_pansharp.preprocessing.hsi import hsi_to_rgb, default_srf

def build_report_function(report_fn_name: str) -> Callable:
    if report_fn_name == "report_fusion_superresolution":
        return report_fusion_superresolution
    else:
        raise ValueError(f"Report function {report_fn_name} not recognized/supported.")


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
    input_hsi, input_msi, target = batch["lr_hsi"], batch["hr_msi"], batch["hr_hsi"]

    input_hsi = input_hsi.to(model._device)
    input_msi = input_msi.to(model._device)
    target = target.to(model._device)

    with torch.no_grad():
        output, _ = model(input_hsi, input_msi)

    input_hsi = input_hsi.cpu().numpy().transpose(0, 2, 3, 1)  # Convert to [N, H, W, C]
    input_msi = input_msi.cpu().numpy().transpose(0, 2, 3, 1)  # Convert to [N, H, W, C]
    target = target.cpu().numpy().transpose(0, 2, 3, 1)  # Convert to [N, H, W, C]
    output = output.cpu().detach().numpy().transpose(0, 2, 3, 1)  # Convert to [N, H, W, C]

    srf = default_srf(input_hsi.shape[-1])

    fig, axis = plt.subplots(nrows=input_hsi.shape[0], ncols=4, figsize=(5 * 4, 5 * input_hsi.shape[0]))

    for i in range(input_hsi.shape[0]):
        axis_row = axis[i] if input_hsi.shape[0] > 1 else axis

        axis_row[0].imshow(
            hsi_to_rgb(input_hsi[i], srf) ** 0.4)
        axis_row[0].set_title("Input HSI (RGB Composite)")
        axis_row[0].axis("off")

        axis_row[1].imshow(input_msi[i], cmap="gray")
        axis_row[1].set_title("Input MSI")
        axis_row[1].axis("off")

        axis_row[2].imshow(hsi_to_rgb(output[i], srf) ** 0.4)
        axis_row[2].set_title("Output (RGB Composite)")
        axis_row[2].axis("off")

        axis_row[-1].imshow(hsi_to_rgb(target[i], srf) ** 0.4)
        axis_row[-1].set_title("Ground Truth HSI (RGB Composite)")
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
