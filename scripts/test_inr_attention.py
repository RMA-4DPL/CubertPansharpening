from tqdm import tqdm
from PIL import Image
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from skimage.io import imsave

from cubert_pansharp.io.dataset import get_dataloader
from cubert_pansharp.utils.device import load_device
from cubert_pansharp.preprocessing.fcc import color_system_cubert_x20
from cubert_pansharp.models.metrics import compute_psnr_torch, compute_ssim_torch, compute_sam_torch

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


class UnmixingINRNet(nn.Module):
    def __init__(self, num_bands_hsi=164, num_bands_msi=1, embed_dim=128, coord_dim=64, num_endmembers=16, scale=15.0):
        super().__init__()
        self.num_endmembers = num_endmembers
        self.num_bands_hsi = num_bands_hsi
        
        # 1. Image-conditioned Endmember Dictionary Generator
        # Predicts a dynamic mixing matrix E of size (B, num_bands_hsi, num_endmembers)
        self.endmember_extractor = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(num_bands_hsi, hidden_dim := 256),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_bands_hsi * num_endmembers)
        )
        
        # 2. Backbone Feature Extractor
        self.spatial_backbone = nn.Sequential(
            nn.Conv2d(num_bands_hsi + num_bands_msi, embed_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # 3. LTE & Implicit Decoder
        self.lte = RandomFourierFeatures(in_features=2, mapping_features=coord_dim, scale=scale)
        self.decoder = MultiBandAbundanceDecoder(coord_dim, embed_dim, hidden_dim=256, num_endmembers=num_endmembers)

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


if __name__ == "__main__":

    N_EPOCHS = 1000
    N_EPOCHS_WARMUP = N_EPOCHS / 10
    BASE_LR = 1e-3
    SCALE = 44.338110213243745
    HIDDEN_DIM = 296
    N_BANDS = 164
    NUM_ENDMEMBERS = 22

    device = load_device()

    dataset_path = Path("~/ssd/UniBwM/cubert_scenario_30m/data_aligned_400_wald_full").expanduser()
    training_splits_path = Path("~/ssd/UniBwM/cubert_scenario_30m/train_splits.txt").expanduser()
    validation_splits_path = Path("~/ssd/UniBwM/cubert_scenario_30m/val_splits.txt").expanduser()


    np.random.seed(2049)
    torch.manual_seed(2049)

    train_dataloader = get_dataloader(
        root_dir=dataset_path,
        batch_size=1,
        device=device,
        selected_files=training_splits_path,
        shuffle=True,
        num_workers=1
    )

    val_dataloader = get_dataloader(
        root_dir=dataset_path,
        batch_size=1,
        device=device,
        selected_files=validation_splits_path,
        shuffle=False,
        num_workers=1
    )

    color_system = color_system_cubert_x20()

    train_batch = next(iter(train_dataloader))

    train_gif_frames = []

    model = UnmixingINRNet(num_bands_hsi=N_BANDS, num_endmembers=NUM_ENDMEMBERS).to(device)
    optimizer = Adam(model.parameters(), lr=BASE_LR)
    criterion = nn.MSELoss()

    def get_linear_schedule_with_warmup(optimizer: torch.optim.Optimizer, num_warmup_steps: int, num_training_steps: int, last_epoch=-1):
        def lr_lambda(current_step):
            learning_rate = max(0.0, 1. - (float(current_step) / float(num_training_steps)))
            learning_rate *= min(1.0, float(current_step) / float(num_warmup_steps))
            return learning_rate

        return LambdaLR(optimizer, lr_lambda, last_epoch)

    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=N_EPOCHS_WARMUP, num_training_steps=N_EPOCHS)
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS, eta_min=BASE_LR * 1e-2)

    # X4 resolution
    coords = get_coordinate_grid(height=408, width=408, device=device)

    hsi, msi, gt = train_batch["lr_hsi"].to(device), train_batch["hr_msi"].to(device), train_batch["hr_hsi"].to(device)

    pbar = tqdm(range(1, N_EPOCHS + 1), desc="Training")

    for epoch in pbar:
        model.train()

        coords_flattened = coords.reshape(1, -1, 2)
    
        output = model(hsi, msi)
    
        loss = F.mse_loss(output, gt)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        scheduler.step()

        pbar.set_postfix({"loss": loss.item(), "lr": scheduler.get_last_lr()[0]})

        if epoch % 1 == 0:
            train_gif_frames.append(
                Image.fromarray((
                    color_system.spec_to_rgb(
                        output.detach().cpu().numpy().squeeze().transpose(1, 2, 0)) * 255
                    ).astype(np.uint8)
                )
            )

    gif_path = Path.cwd() / f"results/inr_training_{type(model).__name__}_SCALE={SCALE}_NEPOCH={N_EPOCHS}_BASELR={BASE_LR}.gif"
    train_gif_frames[0].save(
        gif_path.as_posix(),
        save_all=True,
        append_images=train_gif_frames[1:],
        duration=100,
        loop=0
    )

    # We compute the full image and statistics
    output_fcc = color_system.spec_to_rgb(output.detach().cpu().numpy().squeeze().transpose(1, 2, 0))
    imsave(
        Path.cwd() / f"results/inr_prediction_{type(model).__name__}_SCALE={SCALE}_NEPOCH={N_EPOCHS}_BASELR={BASE_LR}.png",
        (output_fcc * 255).astype(np.uint8)
    )

    psnr = compute_psnr_torch(output, gt, max_value=1.0, min_value=0.0).item()
    ssim = compute_ssim_torch(output, gt, max_value=1.0, min_value=0.0).item()
    sam = compute_sam_torch(output, gt).item()

    print(f"Final Metrics: PSNR={psnr:.4f}, SSIM={ssim:.4f}, SAM={sam:.4f}")
