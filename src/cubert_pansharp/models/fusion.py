from collections import defaultdict
from typing import override
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from cubert_pansharp.models import SuperResolutionModel
from cubert_pansharp.models.degradation import PSFModel, SRFModel, AnisotropicPSFKernel
from cubert_pansharp.models.metrics import compute_metrics_torch, compute_sam_torch, compute_psnr_torch, compute_ssim_torch
from cubert_pansharp.logging import get_logger

logger = get_logger()

class RCAM(nn.Module):
    """Residual channel attention module"""

    def __init__(self, in_channels: int, n_features: int = 64, attention_reduction_ratio: int = 4):
        super().__init__()
        # Pre-computation of certain features.
        self.pre_attention = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=n_features, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=n_features, out_channels=n_features, kernel_size=1),
        )
        # Attention mask computation.
        self.attention_computation = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(
                in_channels=n_features,
                out_channels=n_features // attention_reduction_ratio,
                kernel_size=1,
            ),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=n_features // attention_reduction_ratio,
                out_channels=n_features,
                kernel_size=1,
            ),
            nn.Sigmoid(),
        )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        # We compute a map ready to be applied by attention
        X_pre = self.pre_attention(X)

        # We compute the attention
        attention_map = self.attention_computation(X_pre)

        # We apply the attention by multiplication
        post_attention = X_pre.mul(attention_map)

        # Skip connection for faster convergence.
        return post_attention + X_pre


class DenseBlock(nn.Module):
    """Contains multiple RCAM modules"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_features: int = 64,
        n_rcam: int = 4,
        post_rcam_ksize: int = 3,
        post_rcam_padding: int = 1,
        leaky_relu: bool = False,
    ):
        super().__init__()
        # Number of channels in the input as well as the output.s
        self.in_channels = n_features
        # Number of channels after all the rcam layers are concatenated
        self.rcam_layers_output = n_features * n_rcam
        # The last activation of the network should be a leaky relu network, or it can be stuck to learn some bands.
        self.leaky_relu = leaky_relu

        self.rcam_layers = nn.ModuleList(
            [
                RCAM(
                    in_channels=in_channels if layer_idx == 0 else n_features,
                    n_features=n_features,
                )
                for layer_idx in range(n_rcam)
            ]
        )

        # Post RCAM feature aggregation
        self.post_rcam = nn.Sequential(
            nn.Conv2d(
                in_channels=self.rcam_layers_output,
                out_channels=out_channels,
                kernel_size=post_rcam_ksize,
                padding=post_rcam_padding,
            ),
            nn.LeakyReLU() if leaky_relu else nn.ReLU(),
        )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        rcam_outputs = []

        out_rcam = X
        for rcam_idx, rcam_layer in enumerate(self.rcam_layers):
            out_rcam = rcam_layer(out_rcam)
            rcam_outputs.append(out_rcam)
            logger.layer_debug(f"RCAM Layer N{rcam_idx} output shape: {out_rcam.shape}")

        # We concatenate the results of all the RCAM layers and compute a convolution reaching the output shape
        rcam_outputs = torch.concatenate(rcam_outputs, axis=1)  # type: ignore

        logger.layer_debug(f"Concatenated RCAM output layers: {rcam_outputs.shape}")

        output = self.post_rcam(rcam_outputs)

        logger.layer_debug(f"Post-rcam output shape: {output.shape}")
        return output


class FusionSubnet(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_features: int,
        upsample: int = 2,
        n_dense: int = 4,
        n_rcam: int = 4,
    ):
        super().__init__()

        self.upsample = upsample

        self.pre_db = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=n_features, kernel_size=1),
            nn.ReLU(),
        )

        db_networks = []

        for idx in range(n_dense):
            post_rcam_ksize = 3 if idx != (n_dense - 1) else 1
            post_rcam_padding = 1 if idx != (n_dense - 1) else 0
            leaky_relu = False if idx != (n_dense - 1) else True
            db_out_channels = n_features if idx != (n_dense - 1) else out_channels

            db_networks.append(
                DenseBlock(
                    in_channels=n_features * (idx + 1),
                    out_channels=db_out_channels,
                    n_features=n_features,
                    n_rcam=n_rcam,
                    post_rcam_ksize=post_rcam_ksize,
                    post_rcam_padding=post_rcam_padding,
                    leaky_relu=leaky_relu,
                )
            )

        self.db_networks = nn.Sequential(*db_networks)

        if self.upsample > 1:
            # self.upsample_layer = nn.ConvTranspose2d(
            #     in_channels=out_channels,
            #     out_channels=out_channels,
            #     kernel_size=self.upsample * 2,
            #     stride=self.upsample,
            #     padding=self.upsample // 2,
            #     output_padding=0,
            # )
            self.upsample_layer = nn.Sequential(
                nn.Upsample(scale_factor=upsample, mode='bilinear', align_corners=False),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=True),
            )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        pre_db = self.pre_db(X)

        db_output = None
        db_outputs = [pre_db]

        for db_idx, db in enumerate(self.db_networks):
            db_input = torch.concatenate(db_outputs, dim=1)
            logger.layer_debug(f"Input shape for DB network N{db_idx}: {db_input.shape}")
            db_output = db(db_input)
            logger.layer_debug(f"Ouput shape for DB network N{db_idx}: {db_output.shape}")
            db_outputs.append(db_output)
        if db_output is None:
            raise ValueError(
                "Network has no DB subnets, please set n_dense > 0 in networks's hyper paramters."
            )

        if self.upsample > 1:
            db_output = self.upsample_layer(db_output)

        return db_output


class RCAMFusionNetwork(SuperResolutionModel):

    def __init__(
        self,
        hsi_bands: int,
        hsi_width: int,
        hsi_height: int,
        msi_bands: int,
        msi_width: int,
        msi_height: int,
        upsample_steps: int = 2,
        n_features: int = 64,
        n_dense: int = 4,
        n_rcam: int = 4,
        part_loss_alpha: float = 0.1,
    ):
        super().__init__()

        self.hsi_bands = hsi_bands
        self.hsi_width = hsi_width
        self.hsi_height = hsi_height
        self.msi_bands = msi_bands
        self.msi_width = msi_width
        self.msi_height = msi_height
        self.upsample_steps = upsample_steps
        self.part_loss_alpha = part_loss_alpha
        self.fronzen_subnets = []

        self.upsample_subnets = []

        for upsample_step in range(upsample_steps):
            shuffle_rate = (msi_width * msi_height) // (hsi_width * hsi_height)

            shuffle_rate /= max(1, (upsample_step) * 2**2)
            input_channels = int(hsi_bands + (shuffle_rate * msi_bands))

            # Fusion subnet + upsampling
            self.upsample_subnets.append(
                FusionSubnet(
                    in_channels=input_channels,
                    out_channels=hsi_bands,
                    n_features=n_features,
                    upsample=2,
                    n_dense=n_dense,
                    n_rcam=n_rcam,
                )
            )

        self.upsample_subnets = nn.ModuleList(self.upsample_subnets)

        # Final fusion step
        self.final_subnet = FusionSubnet(
            in_channels=msi_bands + hsi_bands,
            out_channels=hsi_bands,
            n_features=n_features,
            upsample=1,  # No upsampling on the last layer, just some fusion refinement.
            n_dense=n_dense,
            n_rcam=n_rcam,
        )

        self.val_dataset_statistics = None

    def _compute_val_statistics(self, dataloader: torch.utils.data.DataLoader) -> None:
        if self.val_dataset_statistics is not None:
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

        self.val_dataset_statistics = {"min": min_value, "max": max_value}

    def freeze_subnet(self, idx: int) -> None:
        """Freezes a subnetwork, preventing it to update its weights during the training phase. The loss contribution will also be ignored."""
        logger.warning("Subet N°%s is now frozen for training!", idx)
        if (idx < 0) and (idx != -1):
            raise ValueError(
                "Please only provide a positive integer or '-1' for the last fusion layer."
            )
        elif idx > self.upsample_steps:
            raise ValueError(
                f"Upsampling subnet {idx} does not exists, maximum: {self.upsample_steps - 1}"
            )
        elif idx == -1:
            for param in self.final_subnet.parameters():
                param.requires_grad = False
        else:
            for param in self.upsample_subnets[idx].parameters():
                param.requires_grad = False
        self.fronzen_subnets.append(idx)

    def unfreeze(self) -> None:
        """Unfreezes all sub-modules"""
        for upsample_subnet in self.upsample_subnets:
            for param in upsample_subnet.parameters():
                param.requires_grad = True
        for param in self.final_subnet.parameters():
            param.requires_grad = True
        self.fronzen_subnets.clear()

    def loss(
        self,
        outputs: torch.Tensor,
        targets: torch.Tensor,
        epoch: int = 0,
        **kwargs,
    ) -> tuple[torch.Tensor, dict]:
        partial_outputs = kwargs.get("partial_outputs", [])
        partial_targets = kwargs.get("partial_targets", [])

        loss_dict = {}
        loss = F.l1_loss(outputs, targets, reduction="mean")
        loss_dict["Main Loss"] = loss.item()

        if -1 in self.fronzen_subnets:
            loss = torch.as_tensor(
                0
            )  # Remove the contribution of the final network result in the loss fuction.

        for idx, (part_output, part_target) in enumerate(zip(partial_outputs, partial_targets)):
            partial_loss_stage = F.l1_loss(part_output, part_target, reduction="mean")
            if idx not in self.fronzen_subnets:
                loss += partial_loss_stage
            loss_dict[f"Partial Loss #{idx}"] = partial_loss_stage.item()

        loss_dict["Loss"] = loss.item()

        # Additional Validation metrics
        if not self.training:
            if self.val_dataset_statistics is None:
                raise RuntimeError("Validation dataset statistics weren't computed.")
            metrics = compute_metrics_torch(
                outputs,
                targets,
                upsampling_ratio=self.upsample_steps**2,
                max_value=self.val_dataset_statistics["max"],
                min_value=self.val_dataset_statistics["min"],
            )
            loss_dict.update(metrics)

        return loss, loss_dict

    def train_epoch(self, optimizer: torch.optim.Optimizer, dataloader: torch.utils.data.DataLoader, epoch: int = 0) -> dict:
        self.train()

        epoch_stats = defaultdict(float)

        for batch in tqdm(dataloader, total=len(dataloader), desc=f"Training on epoch {epoch + 1}"):
            input_hsi, input_msi = batch["lr_hsi"], batch["hr_msi"]
            input_hsi = input_hsi.to(self._device)
            input_msi = input_msi.to(self._device)

            target = None
            if "hr_hsi" in batch:
                target = batch["hr_hsi"].to(self._device)

            psf = batch.get("psf", None)
            if psf is not None:
                psf = psf.to(self._device)
            srf = batch.get("srf", None)
            if srf is not None:
                srf = srf.to(self._device)
            
            partial_targets = [batch[key].to(self._device) for key in batch.keys() if key.startswith("lr_hsi_div")]
                
            optimizer.zero_grad()

            output, partial_outputs = self(input_hsi, input_msi)

            loss, loss_dict = self.loss(
                output,
                target,
                epoch=epoch,
                partial_outputs=partial_outputs,
                partial_targets=partial_targets,
                psf=psf,
                srf=srf,
                input_msi=input_msi,
                input_hsi=input_hsi,
            )

            loss.backward()

            for key, val in loss_dict.items():
                epoch_stats[key] += val

            optimizer.step()

        for key, val in epoch_stats.items():
            epoch_stats[key] = epoch_stats[key] / len(dataloader)

        return epoch_stats

    def validate(self, dataloader: torch.utils.data.DataLoader, epoch: int) -> tuple[float, dict]:
        self.eval()

        # Statistics on validation data for additional metrics such as PSNR
        self._compute_val_statistics(dataloader)

        epoch_stats = defaultdict(float)

        with torch.no_grad():
            for batch in tqdm(dataloader, total=len(dataloader), desc="Running validation..."):
                input_hsi, input_msi = batch["lr_hsi"], batch["hr_msi"]
                input_hsi = input_hsi.to(self._device)
                input_msi = input_msi.to(self._device)

                target = None
                if "hr_hsi" in batch:
                    target = batch["hr_hsi"].to(self._device)
                
                psf = batch.get("psf", None)
                if psf is not None:
                    psf = psf.to(self._device)
                srf = batch.get("srf", None)
                if srf is not None:
                    srf = srf.to(self._device)

                partial_targets = [
                    batch[key].to(self._device) for key in batch.keys() if key.startswith("lr_hsi_div")
                ]

                output, partial_outputs = self(input_hsi, input_msi)

                _, loss_dict = self.loss(
                    output,
                    target,
                    epoch=epoch,
                    partial_outputs=partial_outputs,
                    partial_targets=partial_targets,
                    psf=psf,
                    srf=srf,
                    input_msi=input_msi,
                    input_hsi=input_hsi,
                )

                for key, val in loss_dict.items():
                    epoch_stats[key] += val

        for key, val in epoch_stats.items():
            epoch_stats[key] = epoch_stats[key] / len(dataloader)

        return epoch_stats["Main Loss"], epoch_stats

    def forward(
        self, hsi: torch.Tensor, msi: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        logger.layer_debug(
            "Received input HSI with shape: %s and MSI with shape: %s",
            hsi.shape,
            msi.shape,
        )

        subfusions = []

        for step in range(self.upsample_steps):
            # Performing pixel shuffling on the MSI, to achieve the same width and height as the hsi by increasing the number of channels
            shuffled_msi = F.pixel_unshuffle(msi, (self.upsample_steps - step) * 2)

            logger.layer_debug(
                "In upsample step %s, shuffled msi has shape: %s.",
                step,
                shuffled_msi.shape,
            )

            # Concatenating both images together before fusion
            hsi_msi = torch.concatenate((shuffled_msi, hsi), axis=1)  # type: ignore

            logger.layer_debug(
                "Concatenated input to upsample step %s has shape: %s",
                step,
                hsi_msi.shape,
            )

            # Perform fusion + upsampling
            hsi = self.upsample_subnets[step](hsi_msi)

            subfusions.append(hsi)

            logger.layer_debug("After upsampling step %s, HSI has shape: %s", step, hsi.shape)

        # Run the last fusion network
        hsi_msi = torch.concatenate((msi, hsi), axis=1)  # type: ignore
        logger.layer_debug(
            "Running final fusion without upsampling from input shape: %s",
            hsi_msi.shape,
        )
        hsi = self.final_subnet(hsi_msi)
        logger.layer_debug("Final fusion output shape: %s", hsi.shape)

        return hsi, subfusions


class RCAMUnsupervisedFusionNetwork(RCAMFusionNetwork):

    def __init__(
        self,
        hsi_bands: int,
        hsi_width: int,
        hsi_height: int,
        msi_bands: int,
        msi_width: int,
        msi_height: int,
        srf_model_path: Path,
        psf_model_path: Path,
        upsample_steps: int = 2,
        n_features: int = 64,
        n_dense: int = 4,
        n_rcam: int = 4,
        part_loss_alpha: float = 0.1,
        freeze_srf: bool = True,
        freeze_psf: bool = True,
    ):
        super().__init__(
            hsi_bands=hsi_bands,
            hsi_width=hsi_width,
            hsi_height=hsi_height,
            msi_bands=msi_bands,
            msi_width=msi_width,
            msi_height=msi_height,
            upsample_steps=upsample_steps,
            n_features=n_features,
            n_dense=n_dense,
            n_rcam=n_rcam,
            part_loss_alpha=part_loss_alpha,
        )
        # Initialize the psf and srf models with the provided weights, and freeze them for training.
        if srf_model_path is not None:
            self.srf_model = SRFModel.from_weights(srf_model_path, n_bands=hsi_bands)
        else:
            self.srf_model = SRFModel(n_bands=hsi_bands)
        
        if psf_model_path is not None:
            self.psf_model = AnisotropicPSFKernel.from_weights(psf_model_path)
        else:
            kernel_size = 7  # Common size for PSF kernels, but can be tuned.
            self.psf_model = AnisotropicPSFKernel(kernel_size=kernel_size)

        if freeze_srf:
            for param in self.srf_model.parameters():
                param.requires_grad = False
        if freeze_psf:
            for param in self.psf_model.parameters():
                param.requires_grad = False

    @override        
    def loss(
        self, outputs: torch.Tensor, targets: torch.Tensor | None, epoch: int = 0, **kwargs
    ) -> tuple[torch.Tensor, dict]:
        partial_outputs = kwargs.get("partial_outputs", [])
        partial_targets = kwargs.get("partial_targets", [])
        # psf = kwargs.get("psf", None)
        # srf = kwargs.get("srf", None)
        input_hsi = kwargs.get("input_hsi", None)
        input_msi = kwargs.get("input_msi", None)

        loss_dict = {}
        loss = 0

        obtained_msi = self.srf_model(outputs)
        # msi_loss = F.mse_loss(obtained_msi, input_msi, reduction="mean")
        msi_loss = F.l1_loss(obtained_msi, input_msi, reduction="mean")
        loss_dict["Main Loss MSI"] = msi_loss.item()
        
        obtained_hsi_lr = self.psf_model(outputs, target_size=input_hsi.shape[2:])
        obtained_hsi_pan = self.srf_model(outputs)
        
        # hsi_loss = F.mse_loss(obtained_hsi_lr, input_hsi, reduction="mean")
        hsi_loss = F.l1_loss(obtained_hsi_lr, input_hsi, reduction="mean")
        loss_dict["Main Loss HSI"] = hsi_loss.item()

        sam_loss = compute_sam_torch(obtained_hsi_lr, input_hsi)
        loss_dict["Main Loss SAM"] = sam_loss.item()

        loss = msi_loss + hsi_loss + (0.5 * sam_loss)

        for idx, (part_output, part_target) in enumerate(zip(partial_outputs, partial_targets)):
            # We compare the output to the panchromatic image
            obtained_msi = self.srf_model(part_output)
            part_input_msi = F.interpolate(input_msi, size=part_target.shape[2:], mode="nearest")
            # msi_loss = F.mse_loss(obtained_msi, part_input_msi, reduction="mean")
            msi_loss = F.l1_loss(obtained_msi, part_input_msi, reduction="mean")
            loss_dict[f"Partial Loss #{idx} MSI"] = msi_loss.item()
            
            obtained_hsi_lr = self.psf_model(part_output, target_size=part_target.shape[2:])
            # hsi_loss = F.mse_loss(obtained_hsi_lr, part_target, reduction="mean")
            hsi_loss = F.l1_loss(obtained_hsi_lr, part_target, reduction="mean")
            # hsi_loss = F.l1_loss(obtained_hsi, part_target, reduction="mean")
            loss_dict[f"Partial Loss #{idx} HSI"] = hsi_loss.item()

            sam_loss = compute_sam_torch(obtained_hsi_lr, part_target)
            loss_dict[f"Partial Loss #{idx} SAM"] = sam_loss.item()

            loss += self.part_loss_alpha * (msi_loss + hsi_loss + (0.5 * sam_loss))

        loss_dict["Loss"] = loss.item()

        if not self.training:
            if self.val_dataset_statistics is None:
                raise RuntimeError("Validation dataset statistics weren't computed.")

            if targets is None:
                logger.warning(
                    "No ground truth target provided for validation, we compute the metrics by "
                    "comparing the outputs spatially degraded by the PSF model to the input HSI. "
                    "The obtained metrics may not be representative of the actual performance of "
                    "the model, since the degradation may not be perfect."
                )

            if targets is None:
                metrics = {
                    "PSNR(PAN)": compute_psnr_torch(obtained_hsi_pan, input_msi, max_value=self.val_dataset_statistics["max"], min_value=self.val_dataset_statistics["min"]),
                    "PSNR(HSI)": compute_psnr_torch(obtained_hsi_lr, input_hsi, upsampling_ratio=self.upsample_steps ** 2, max_value=self.val_dataset_statistics["max"], min_value=self.val_dataset_statistics["min"]),
                    "SSIM": compute_ssim_torch(obtained_hsi_pan, input_msi, max_value=self.val_dataset_statistics["max"], min_value=self.val_dataset_statistics["min"]),
                    "SAM": compute_sam_torch(obtained_hsi_lr, input_hsi)
                }
            else:
                metrics = compute_metrics_torch(targets, outputs, upsampling_ratio=self.upsample_steps ** 2,max_value=self.val_dataset_statistics["max"], min_value=self.val_dataset_statistics["min"])
            loss_dict.update(metrics)
        elif not self.training and targets is None:
            if self.val_dataset_statistics is None:
                raise RuntimeError("Validation dataset statistics weren't computed.")
            # We compute the validation metrics by comparing the degrated output to the input hsi, since we don't have a ground truth target.
            
        return loss, loss_dict
