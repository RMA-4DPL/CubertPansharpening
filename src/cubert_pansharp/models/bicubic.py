"""Bicubic interpolation model for pansharpening"""

from pathlib import Path
from typing import override

import torch
import torch.nn.functional as F
from tqdm import tqdm
from omegaconf import DictConfig

from cubert_pansharp.models import SuperResolutionModel
from cubert_pansharp.models.metrics import compute_metrics_torch


class BicubicModel(SuperResolutionModel):

    def __init__(self, factor: int = 4):
        super(BicubicModel, self).__init__()
        self.model_cfg = DictConfig({"factor": factor, "name": "bicubic"})
        self.factor = factor
        self._val_dataset_statistics = None
        self.register_buffer("_dummy", torch.empty(0), persistent=False)

    @property
    def _device(self):
        return self._dummy.device

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Older checkpoints saved _dummy as a persistent buffer; drop it so strict loading works
        state_dict.pop(prefix + "_dummy", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @override
    def inference(self, lr_hsi: torch.Tensor, pan: torch.Tensor | None = None):
        with torch.no_grad():
            hr_hsi = self.forward(lr_hsi, pan)
        return hr_hsi

    def forward(self, lr_hsi: torch.Tensor, pan: torch.Tensor | None = None):
        import torch.nn.functional as F

        # Upsample the low-resolution hyperspectral image to match the panchromatic image size
        hr_hsi = F.interpolate(lr_hsi, scale_factor=self.factor, mode='bicubic', align_corners=False)
        return hr_hsi

    def train_epoch(self, *args, **kwargs):
        raise NotImplementedError("BicubicModel does not support training.")
    
    def validate(self, *args, **kwargs):
        raise NotImplementedError("BicubicModel does not support validation.")
    
    def loss(self, output: torch.Tensor, target: torch.Tensor):
        loss_dict = {}
        
        loss = F.mse_loss(output, target)
        loss_dict["Loss"] = loss.item()

        if not self.training:
            if self._val_dataset_statistics is None:
                raise RuntimeError("Validation dataset statistics have not been computed.")
            metrics = compute_metrics_torch(output, target, min_value=self._val_dataset_statistics["min"], max_value=self._val_dataset_statistics["max"])
            loss_dict.update(metrics)

        return loss, loss_dict

    def _compute_val_statistics(self, dataloader: torch.utils.data.DataLoader):
        if self._val_dataset_statistics is not None:
            return

        min_value = torch.inf
        max_value = -torch.inf

        for batch in tqdm(
            dataloader, total=len(dataloader), desc="Computing stats on val dataset..."
        ):
            if "hr_hsi" in batch:
                target = batch["hr_hsi"]
            else:
                target = batch["lr_hsi"]

            min_value = min(min_value, target.min().item())
            max_value = max(max_value, target.max().item())

        self._val_dataset_statistics = {"min": min_value, "max": max_value}
