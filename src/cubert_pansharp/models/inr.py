from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from cubert_pansharp.models import SuperResolutionModel
from cubert_pansharp.models.metrics import compute_metrics_torch

# Helper to build normalized continuous coordinate grids
def get_coordinate_grid(height: int, width: int, device: torch.device):
    # Generate coordinates scaled between -1 and 1
    y = torch.linspace(-1, 1, height, device=device)
    x = torch.linspace(-1, 1, width, device=device)
    grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
    
    # Stack into an (H, W, 2) tensor and flatten to (H*W, 2)
    coords = torch.stack([grid_x, grid_y], dim=-1)
    # return coords.reshape(-1, 2)
    return coords

class CrossAttentionFusion(nn.Module):
    """
    An ultra-lightweight Linear Cross-Attention block.
    Instead of calculating a Pixel x Pixel matrix, it calculates a Channel x Channel matrix.
    Memory footprint drops from 110 GB to less than 1 MB.
    """
    def __init__(self, embed_dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
    def forward(self, band_embed, spatial_features):
        """
        Args:
            band_embed: (B, N, embed_dim) -> Spatial Query tokens (e.g., N pixels)
            spatial_features: (B, S, embed_dim) -> Spatial Key/Value tokens (e.g., S pixels)
        """
        B, N, C = band_embed.shape
        _, S, _ = spatial_features.shape
        
        # 1. Project and reshape to: (B, num_heads, Tokens, head_dim)
        q = self.q_proj(band_embed).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(spatial_features).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(spatial_features).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 2. Apply Softmax to Q and K independently along the Token axis (Linear Attention Trick)
        # This acts as a normalizer so we can change the order of matrix multiplication.
        q = F.softmax(q, dim=-1)
        k = F.softmax(k, dim=-2) # Softmax over Key tokens
        
        # 3. Change order of operations: Multiply K^T and V first!
        # k is (B, heads, S, head_dim) -> k.transpose(-2, -1) is (B, heads, head_dim, S)
        # v is (B, heads, S, head_dim)
        # Context matrix shape: (B, heads, head_dim, head_dim) -> Ultra small! (e.g., 4 x 32 x 32)
        kv_context = torch.matmul(k.transpose(-2, -1), v)
        
        # 4. Multiply Q by the small context matrix
        # q is (B, heads, N, head_dim)
        # out shape: (B, heads, N, head_dim)
        out = torch.matmul(q, kv_context)
        
        # 5. Rearrange back to the original sequence shape
        out = out.transpose(1, 2).contiguous().view(B, N, C)
        
        return self.out_proj(out)
    

class RandomFourierFeatures(nn.Module):
    def __init__(self, in_features=2, mapping_features=64, scale=15.0):
        super().__init__()
        self.register_buffer('B', torch.randn(in_features, mapping_features // 2) * scale)
        
    def forward(self, coords):
        projected = torch.matmul(coords, self.B)
        return torch.cat([torch.sin(projected), torch.cos(projected)], dim=-1)

class MultiBandAbundanceDecoder(nn.Module):
    """
    INR Decoder that handles all pixel coordinates simultaneously.
    Maps (LTE Coordinate Features + Latent Spatial Features) -> K Abundance Channels
    """
    def __init__(self, coord_dim=64, embed_dim=128, hidden_dim=256, num_endmembers=16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(coord_dim + embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            # Output K continuous abundances bounded between 0 and 1 via Softmax or Softplus
            nn.Linear(hidden_dim, num_endmembers)
        )

    def forward(self, coord_features, spatial_features):
        """
        Args:
            coord_features: (B, H_tgt, W_tgt, coord_dim)
            spatial_features: (B, H_tgt, W_tgt, embed_dim)
        """
        x = torch.cat([coord_features, spatial_features], dim=-1)
        abundances = self.mlp(x)
        
        # Enforce physical constraints of spectral unmixing: Non-negativity and Sum-To-One (ANC/ASC)
        return F.softmax(abundances, dim=-1)


class UnmixingINRNet(SuperResolutionModel):
    def __init__(self, hsi_bands=164, msi_bands=1, embed_dim=128, coord_dim=64, num_endmembers=16, feature_scale=15.0):
        super().__init__()
        self.num_endmembers = num_endmembers
        self.num_bands_hsi = hsi_bands
        
        # 1. Image-conditioned Endmember Dictionary Generator
        # Predicts a dynamic mixing matrix E of size (B, num_bands_hsi, num_endmembers)
        self.endmember_extractor = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(hsi_bands, hidden_dim := 256),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hsi_bands * num_endmembers)
        )
        
        # 2. Backbone Feature Extractor
        self.spatial_backbone = nn.Sequential(
            nn.Conv2d(hsi_bands + msi_bands, embed_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # 3. LTE & Implicit Decoder
        self.lte = RandomFourierFeatures(in_features=2, mapping_features=coord_dim, scale=feature_scale)
        self.decoder = MultiBandAbundanceDecoder(coord_dim, embed_dim, hidden_dim=256, num_endmembers=num_endmembers)

        self.val_dataset_statistics = None

    def forward(self, lr_hsi, hr_msi, target_shape=None):
        """
        Args:
            lr_hsi: (B, 164, h, w) Low-res HSI input
            hr_msi: (B, 1, H, W) High-res Guidance image (e.g., panchromatic or single band MSI)
            target_shape: tuple (H_tgt, W_tgt) to scale up to. Defaults to hr_msi shape.
        Returns:
            predicted_hsi: (B, 164, H_tgt, W_tgt) Full-band reconstructed cube
        """
        B, _, h_lr, w_lr = lr_hsi.shape
        H_tgt, W_tgt = target_shape if target_shape is not None else hr_msi.shape[2:]
        
        # --- PHASE 1: DYNAMIC SPECTRAL DICTIONARY EXTRACTION ---
        # Generate the endmembers directly based on global image composition
        endmembers = self.endmember_extractor(lr_hsi) 
        endmembers = endmembers.view(B, self.num_bands_hsi, self.num_endmembers) # (B, 164, K)
        # Ensure endmember spectra are non-negative and physically plausible
        endmembers = F.sigmoid(endmembers) 

        # --- PHASE 2: CONTINUOUS SPATIAL BACKBONE ---
        lr_hsi_up = F.interpolate(lr_hsi, size=(H_tgt, W_tgt), mode='bicubic', align_corners=True)
        feat_map = self.spatial_backbone(torch.cat([lr_hsi_up, hr_msi], dim=1)) # (B, embed_dim, H_tgt, W_tgt)
        
        # --- PHASE 3: LTE COORDINATE EMBEDDING ---
        # Generate target scale grid coordinates
        grid_coords = get_coordinate_grid(H_tgt, W_tgt, device=lr_hsi.device).unsqueeze(0).repeat(B, 1, 1, 1) # (B, H_tgt, W_tgt, 2)
        
        # Calculate coordinate offsets relative to cell sizes for the LTE localized space mapping
        cell_size = torch.tensor([2.0 / W_tgt, 2.0 / H_tgt], device=lr_hsi.device).view(1, 1, 1, 2)
        coords_offset = (grid_coords % cell_size) - (cell_size / 2.0)
        
        # Transform offsets via LTE texture function
        coord_features = self.lte(coords_offset) # (B, H_tgt, W_tgt, coord_dim)
        
        # --- PHASE 4: IMPLICIT ABUNDANCE ESTIMATION ---
        # Permute spatial features to align with the coordinate grids
        spatial_features = feat_map.permute(0, 2, 3, 1) # (B, H_tgt, W_tgt, embed_dim)
        
        # Abundances are evaluated for all target grid pixels simultaneously
        abundances = self.decoder(coord_features, spatial_features) # (B, H_tgt, W_tgt, K)
        
        # --- PHASE 5: LINEAR SPECTRAL UNMIXING RECONSTRUCTION ---
        # Flatten abundances to (B, H_tgt * W_tgt, K)
        abundances_flat = abundances.view(B, H_tgt * W_tgt, self.num_endmembers)
        
        # Linear matrix multiplication: (B, 164, K) x (B, K, H_tgt * W_tgt)
        predicted_flat = torch.bmm(endmembers, abundances_flat.transpose(1, 2)) # (B, 164, H_tgt * W_tgt)
        
        # Reshape back to full continuous high-res spectral cube
        predicted_hsi = predicted_flat.view(B, self.num_bands_hsi, H_tgt, W_tgt)
        
        return predicted_hsi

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

    def train_epoch(self, optimizer: torch.optim.Optimizer, dataloader: torch.utils.data.DataLoader, epoch: int = 0) -> dict:
        self.train()

        epoch_stats = defaultdict(float)

        for batch in tqdm(dataloader, total=len(dataloader), desc=f"Training Epoch {epoch}"):
            input_hsi, input_msi = batch["lr_hsi"].to(self._device), batch["hr_msi"].to(self._device)
    
            target = None
            if "hr_hsi" in batch:
                target = batch["hr_hsi"].to(self._device)

            optimizer.zero_grad()

            output = self(input_hsi, input_msi)

            loss, loss_dict = self.loss(
                output,
                target,
                epoch=epoch
            )

            loss.backward()

            for key, val in loss_dict.items():
                epoch_stats[key] += val

            optimizer.step()

        for key, val in epoch_stats.items():
            epoch_stats[key] = epoch_stats[key] / len(dataloader)

        return epoch_stats

    def validate(self, dataloader: torch.utils.data.DataLoader, epoch: int = 0) -> dict:
        self.eval()

        self._compute_val_statistics(dataloader)
        epoch_stats = defaultdict(float)

        with torch.no_grad():
            for batch in tqdm(dataloader, total=len(dataloader), desc=f"Validating Epoch {epoch}"):
                input_hsi, input_msi = batch["lr_hsi"].to(self._device), batch["hr_msi"].to(self._device)
        
                target = None
                if "hr_hsi" in batch:
                    target = batch["hr_hsi"].to(self._device)

                output = self(input_hsi, input_msi)

                _, loss_dict = self.loss(
                    output,
                    target,
                    epoch=epoch
                )

                for key, val in loss_dict.items():
                    epoch_stats[key] += val

        for key, val in epoch_stats.items():
            epoch_stats[key] = epoch_stats[key] / len(dataloader)

        return epoch_stats["Main Loss"], epoch_stats

    def loss(self, output: torch.Tensor, targets: torch.Tensor, epoch: int = 0) -> tuple[torch.Tensor, dict]:
        """
        Computes the loss between the predicted and target HSI cubes.
        Returns the main loss and a dictionary of additional metrics.
        """
        if targets is None:
            raise ValueError("Targets must be provided for loss computation.")

        # Main loss: Mean Squared Error (MSE)
        mse_loss = F.mse_loss(output, targets)

        # Additional metrics can be added here (e.g., PSNR, SAM, etc.)
        loss_dict = {
            "Loss": mse_loss.item(),
            # Add more metrics as needed
        }

        if not self.training:
            if self.val_dataset_statistics is None:
                raise ValueError("Validation dataset statistics have not been computed.")
            metrics = compute_metrics_torch(
                output,
                targets,
                upsampling_ratio=4,
                max_value=self.val_dataset_statistics["max"],
                min_value=self.val_dataset_statistics["min"]
            )
            loss_dict.update(metrics)

        return mse_loss, loss_dict

    def inference(self, hsi: torch.Tensor, msi: torch.Tensor | None = None) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            hsi = hsi.to(self._device)
            if msi is not None:
                msi = msi.to(self._device)
            output = self.forward(hsi, msi)
        return output