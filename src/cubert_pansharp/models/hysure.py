import torch
import torch.nn.functional as F
import torch
from omegaconf import DictConfig
from tqdm import tqdm
from typing import override

from cubert_pansharp.models import SuperResolutionModel
from cubert_pansharp.hysure import run_hysure
from cubert_pansharp.models.metrics import compute_metrics_torch

class HySure(SuperResolutionModel):

    def __init__(
        self,
        scale: int = 4,
        endmembers: int = 22,
        lambda_r: float = 0.16922955620984717,
        lambda_b: float = 0.0178002081212689,
        hsize_h: int = 7,
        hsize_w: int = 7,
        shift: int = 0,
        blur_center: int = -1,
        lambda_phi: float = 0.0015677087304921482,
        lambda_m: float = 0.18579845447967172,
        mu: float = 0.006367731976762718,
        basis_type: str = "VCA",
        iters: int = 150
    ):
        super(HySure, self).__init__()
        self.model_cfg = DictConfig({
            "endmembers": endmembers,
            "scale": scale,
            "hsize_h": hsize_h,
            "hsize_w": hsize_w,
            "shift": shift,
            "blur_center": blur_center,
            "name": "hysure",
            "lambda_r": lambda_r,
            "lambda_b": lambda_b,
            "lambda_phi": lambda_phi,
            "lambda_m": lambda_m,
            "mu": mu,
            "basis_type": basis_type,
            "iters": iters
        })
        self.endmembers = endmembers
        self.scale = scale
        self.hsize_h = hsize_h
        self.hsize_w = hsize_w
        self.shift = shift
        self.blur_center = blur_center
        self.lambda_r = lambda_r
        self.lambda_b = lambda_b
        self.lambda_phi = lambda_phi
        self.lambda_m = lambda_m
        self.mu = mu
        self.basis_type = basis_type
        self.iters = iters        

    def forward(self, lr_hsi: torch.Tensor, pan: torch.Tensor | None = None):
        lr_hsi = lr_hsi.permute(0, 2, 3, 1).squeeze(0)
        pan = pan.permute(0, 2, 3, 1).squeeze(0)
        
        lr_hsi_np = lr_hsi.cpu().numpy()
        pan_np = pan.cpu().numpy() if pan is not None else None

        band_indices = list(range(1, lr_hsi_np.shape[2] + 1))

        z, v, r, b = run_hysure(
            lr_hsi_np,
            pan_np,
            downsamp_factor=self.scale,
            intersection=[band_indices],
            contiguous=[band_indices],
            p=self.endmembers,
            lambda_r=self.lambda_r,
            lambda_b=self.lambda_b,
            lambda_phi=self.lambda_phi,
            lambda_m=self.lambda_m,
            mu=self.mu,
            basis_type=self.basis_type,
            iters=self.iters,
            blur_center=self.blur_center,
            shift=self.shift,
            hsize_h=self.hsize_h,
            hsize_w=self.hsize_w,
        )

        hr_hsi = torch.from_numpy(z).to(lr_hsi.device)
        hr_hsi = hr_hsi.unsqueeze(0).permute(0, 3, 1, 2)
        return hr_hsi

    @override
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
    
    @override
    def train_epoch(self, *args, **kwargs):
        raise NotImplementedError("HySure does not support training.")

    @override
    def validate(self, *args, **kwargs):
        raise NotImplementedError("HySure does not support validation.")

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

    @property
    def _device(self):
        return "cpu"

    @override
    def inference(self, hsi: torch.Tensor, msi: torch.Tensor | None = None) -> torch.Tensor:
        self.eval()
        input_device = hsi.device
        with torch.no_grad():
            hsi = hsi.to(self._device)
            if msi is not None:
                msi = msi.to(self._device)
            output = self.forward(hsi, msi)
        return output.to(input_device)
