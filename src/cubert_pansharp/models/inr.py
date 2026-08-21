from pathlib import Path
from collections import defaultdict
import math
import copy
from typing import override
import hashlib

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from tqdm import tqdm

from cubert_pansharp.models import SuperResolutionModel
from cubert_pansharp.models.metrics import compute_metrics_torch, compute_sam_torch, compute_psnr_torch, compute_ssim_torch
from cubert_pansharp.models.degradation import AnisotropicPSFKernel, GaussianSRFModel, SRFModel
from cubert_pansharp.models.cbam import CBAMBlock
from cubert_pansharp.models.mossfuse import cal_decomp_loss
from cubert_pansharp.logging import get_logger

logger = get_logger()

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


class LinearCrossAttention(nn.Module):
    """
    Efficient Linear Cross-Attention where the MSI guides the HSI features.
    Swaps matrix multiplication order so memory scales linearly O(N) instead of quadratically O(N^2).
    """
    def __init__(self, embed_dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
    def forward(self, hsi_feats, msi_feats):
        """
        Args:
            hsi_feats: (B, C, H, W) -> Acts as Query
            msi_feats: (B, C, H, W) -> Acts as Key/Value
        """
        B, C, H, W = hsi_feats.shape
        N = H * W
        
        # Flatten spatial dimensions to tokens: (B, N, C)
        q_in = hsi_feats.flatten(2).transpose(1, 2)
        kv_in = msi_feats.flatten(2).transpose(1, 2)
        
        # Project and split into multi-heads: (B, heads, Tokens, head_dim)
        q = self.q_proj(q_in).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Linear Attention Trick: Apply softmax independently to Q and K
        q = F.softmax(q, dim=-1)
        k = F.softmax(k, dim=-2) 
        
        # Compute Context: K^T * V -> Shape: (B, heads, head_dim, head_dim)
        context = torch.matmul(k.transpose(-2, -1), v)
        
        # Apply Context to Queries: Q * Context -> Shape: (B, heads, N, head_dim)
        out = torch.matmul(q, context)
        
        # Re-assemble shapes back to (B, C, H, W)
        out = out.transpose(1, 2).contiguous().view(B, N, C).transpose(1, 2).view(B, C, H, W)
        
        return self.out_proj(out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class LinearJointAttention(nn.Module):
    """
    Symmetrical Joint Attention where HSI and MSI features are projected
    into a unified token pool to mutually influence each other.
    """
    def __init__(self, embed_dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
    def forward(self, hsi_feats, msi_feats):
        """
        Args:
            hsi_feats: (B, C, H, W)
            msi_feats: (B, C, H, W)
        """
        B, C, H, W = hsi_feats.shape
        N = H * W
        
        # Flatten spatial dimensions to tokens: (B, N, C)
        hsi_in = hsi_feats.flatten(2).transpose(1, 2)
        msi_in = msi_feats.flatten(2).transpose(1, 2)
        
        # Concatenate them along the token axis! Total tokens = 2 * N
        # This creates a unified spatial-spectral landscape
        joint_in = torch.cat([hsi_in, msi_in], dim=1) # (B, 2*N, C)
        
        # Project into multi-heads: (B, heads, 2*N, head_dim)
        q = self.q_proj(joint_in).view(B, 2*N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(joint_in).view(B, 2*N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(joint_in).view(B, 2*N, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Linear Attention Trick
        q = F.softmax(q, dim=-1)
        k = F.softmax(k, dim=-2) 
        
        # Compute Context Matrix over the joint space
        context = torch.matmul(k.transpose(-2, -1), v) # (B, heads, head_dim, head_dim)
        
        # Apply Context
        out = torch.matmul(q, context) # (B, heads, 2*N, head_dim)
        
        # Reconstruct back to sequence shape
        out = out.transpose(1, 2).contiguous().view(B, 2*N, C)
        
        # Split the attended features back into their respective domains
        hsi_out, msi_out = torch.split(out, N, dim=1)
        
        # Convert back to images: (B, C, H, W)
        hsi_out = hsi_out.transpose(1, 2).view(B, C, H, W)
        msi_out = msi_out.transpose(1, 2).view(B, C, H, W)
        
        # Combine the mutually refined representations via addition
        fused = self.out_proj((hsi_out + msi_out).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return fused


class ChannelAttentionEndmemberExtractor(nn.Module):
    """
    Extracts a global dictionary of K distinct endmembers for an image
    using Cross-Channel Attention to capture global band correlations.
    """
    def __init__(self, num_bands_hsi=164, num_endmembers=16, hidden_dim=256):
        super().__init__()
        self.num_bands_hsi = num_bands_hsi
        self.num_endmembers = num_endmembers
        
        # Linear projections operating across the channel dimension
        self.q_proj = nn.Linear(num_bands_hsi, num_bands_hsi)
        self.k_proj = nn.Linear(num_bands_hsi, num_bands_hsi)
        self.v_proj = nn.Linear(num_bands_hsi, num_bands_hsi)
        
        # Scaling factor for attention stability
        self.scale = 1.0 / math.sqrt(num_bands_hsi)
        
        # Final MLP to map the attended spectral features to K endmembers
        self.mlp = nn.Sequential(
            nn.Linear(num_bands_hsi, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_bands_hsi * num_endmembers)
        )
        
    def forward(self, lr_hsi):
        """
        Args:
            lr_hsi: (B, 164, h, w)
        Returns:
            endmembers: (B, 164, K)
        """
        B, C, h, w = lr_hsi.shape
        N = h * w  # Number of pixels acting as feature dimensions
        
        # 1. Reshape to (B, Pixels, Channels) so channels are our tokens
        x = lr_hsi.flatten(2).transpose(1, 2) # (B, N, 164)
        
        # 2. Project to Queries, Keys, and Values
        # We average along the spatial axis *after* the projection to get global token states
        q = self.q_proj(x).mean(dim=1) # (B, 164)
        k = self.k_proj(x)            # (B, N, 164)
        v = self.v_proj(x)            # (B, N, 164)
        
        # 3. Cross-Channel Attention: Query (Global) x Key^T (Spatial-dense)
        # q is (B, 164, 1), k.transpose is (B, 164, N)
        # attn_weights shape: (B, 164, N) -> Weights indicating which pixels matter for each band
        attn_weights = torch.bmm(q.unsqueeze(1), k.transpose(1, 2)) * self.scale
        attn_weights = F.softmax(attn_weights, dim=-1)
        
        # 4. Context Aggregation: Multiply weights by Values
        # (B, 164, N) x (B, N, 164) -> (B, 164, 164) Global Spectral Context Matrix
        spectral_context = torch.bmm(attn_weights, v)
        
        # 5. Extract the dictionary via the MLP wrapper
        # We pass the diagonal or mean of the context, or simply pool it down to a vector
        global_spectral_vector = spectral_context.mean(dim=1) # (B, 164)
        
        # Map to the final flattened dictionary size (B, 164 * K)
        dict_flat = self.mlp(global_spectral_vector)
        
        # Reshape to final Endmember Matrix format: (B, 164, K)
        endmembers = dict_flat.view(B, self.num_bands_hsi, self.num_endmembers)
        
        # Sigmoid bounds the spectra physically between 0 and 1
        return torch.sigmoid(endmembers)


class HierarchicalSpectralEmbed(nn.Module):
    """Deep hierarchical embedding for High-Dimensional Low-Res HSI.
    Uses 1x1 spectral bottlenecks, depthwise separable spatial convolutions, 
    and channel attention.
    """
    def __init__(self, in_bands=164, embed_dim=128):
        super().__init__()
        mid_dim = max(in_bands // 2, embed_dim)
        
        # Step 1: Non-linear spectral bottleneck
        self.spectral_bottleneck = nn.Sequential(
            nn.Conv2d(in_bands, mid_dim, kernel_size=1),
            nn.GroupNorm(8, mid_dim),
            nn.GELU(),
            nn.Conv2d(mid_dim, embed_dim, kernel_size=1),
            nn.GroupNorm(8, embed_dim),
            nn.GELU()
        )
        
        # Step 2: Spatial contextual extraction (Depthwise Separable)
        self.spatial_context = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
            nn.GroupNorm(8, embed_dim),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
            nn.GroupNorm(8, embed_dim)
        )
        
        # Step 3: Spectral Channel Attention (Squeeze-and-Excitation)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(embed_dim, embed_dim // 4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(embed_dim // 4, embed_dim, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.spectral_bottleneck(x)
        res = x
        x = self.spatial_context(x)
        x = x * self.se(x)
        return F.gelu(x + res)


class MultiScaleSpatialEmbed(nn.Module):
    """Multi-scale spatial feature extractor for High-Res Single-Band/Multi-Band MSI.
    Extracts micro-edges and macro-structures simultaneously.
    """
    def __init__(self, in_bands=1, embed_dim=128):
        super().__init__()
        branch_dim = embed_dim // 4
        
        # Branch 1: 1x1 point features
        self.b1 = nn.Sequential(
            nn.Conv2d(in_bands, branch_dim, kernel_size=1),
            nn.GroupNorm(2, branch_dim),
            nn.GELU()
        )
        # Branch 2: 3x3 local fine edges
        self.b2 = nn.Sequential(
            nn.Conv2d(in_bands, branch_dim, kernel_size=3, padding=1),
            nn.GroupNorm(2, branch_dim),
            nn.GELU()
        )
        # Branch 3: 5x5 broader structural edges
        self.b3 = nn.Sequential(
            nn.Conv2d(in_bands, branch_dim, kernel_size=5, padding=2),
            nn.GroupNorm(2, branch_dim),
            nn.GELU()
        )
        # Branch 4: Dilated 3x3 context (rate=2)
        self.b4 = nn.Sequential(
            nn.Conv2d(in_bands, branch_dim, kernel_size=3, padding=2, dilation=2),
            nn.GroupNorm(2, branch_dim),
            nn.GELU()
        )
        
        # Feature integration layer
        self.out_proj = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, embed_dim),
            nn.GELU()
        )

    def forward(self, x):
        feat = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
        return self.out_proj(feat)

class HighFrequencyEdgeExtractor(nn.Module):
    """Extracts high-frequency structural edge maps from high-res guidance image (MSI)."""

    def __init__(self, in_channels=1):
        super().__init__()
        sobel_x = (
            torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
            .view(1, 1, 3, 3)
            .repeat(in_channels, 1, 1, 1)
        )
        sobel_y = (
            torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
            .view(1, 1, 3, 3)
            .repeat(in_channels, 1, 1, 1)
        )

        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def forward(self, x):
        # Compute spatial gradients along x and y
        grad_x = F.conv2d(x, self.sobel_x, padding=1, groups=x.shape[1])
        grad_y = F.conv2d(x, self.sobel_y, padding=1, groups=x.shape[1])
        edge_map = torch.sqrt(grad_x**2 + grad_y**2 + 1e-6)
        return edge_map


class AttentionGuidedBackbone(nn.Module):
    """
    Advanced Backbone Feature Extractor utilizing Cross-Attention fusion 
    between HSI/MSI modalities followed by CBAM structural refinement.
    """
    def __init__(self, hsi_bands=164, msi_bands=1, embed_dim=128):
        super().__init__()
        
        # Separate mapping layers to bring both modalities into the same feature depth
        self.hsi_embed = nn.Sequential(
            nn.Conv2d(hsi_bands, embed_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.msi_embed = nn.Sequential(
            nn.Conv2d(msi_bands, embed_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        # self.hsi_embed = HierarchicalSpectralEmbed(in_bands=hsi_bands, embed_dim=embed_dim)
        # self.msi_embed = MultiScaleSpatialEmbed(in_bands=msi_bands, embed_dim=embed_dim)

        self.edge_extractor = HighFrequencyEdgeExtractor(in_channels=msi_bands)
        self.edge_proj = nn.Sequential(
            nn.Conv2d(msi_bands, embed_dim // 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=1),
            nn.Sigmoid(),
        )
        
        # Cross-Attention block to let MSI guide HSI features
        self.cross_attention = LinearJointAttention(embed_dim=embed_dim, num_heads=4)
        
        # Refinement network using sequential CBAM blocks
        self.refinement = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            CBAMBlock(channels=embed_dim),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            CBAMBlock(channels=embed_dim)
        )

    def forward(self, lr_hsi_up, hr_msi):
        """
        Args:
            lr_hsi_up: (B, hsi_bands, H_tgt, W_tgt) -> Upsampled HSI
            hr_msi: (B, msi_bands, H_tgt, W_tgt) -> High-res guidance image
        """
        # Project both modalities into the shared embedding dimension space
        hsi_features = self.hsi_embed(lr_hsi_up)  # (B, embed_dim, H_tgt, W_tgt)
        msi_features = self.msi_embed(hr_msi)    # (B, embed_dim, H_tgt, W_tgt)

        # Edge extraction
        edge_map = self.edge_extractor(hr_msi)
        edge_gate = self.edge_proj(edge_map)

        # Fuse the modalities via cross-attention (MSI provides spatial/structural context)
        fused_features = self.cross_attention(hsi_features, msi_features)
        
        # Residual connection to preserve the underlying spectral features
        fused_features = fused_features + hsi_features + (msi_features * edge_gate)
        
        # 3. Apply CBAM-driven spatial and channel attention blocks
        out_features = self.refinement(fused_features)
        
        return out_features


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
            nn.Linear(coord_dim + embed_dim + 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            # Output K continuous abundances bounded between 0 and 1 via Softmax or Softplus
            nn.Linear(hidden_dim, num_endmembers)
        )
        # Temperature material which controls the hardness of edges after being applied to a softmax operation
        self.temperature = nn.Parameter(torch.tensor(0.5))

    def forward(self, coord_features, spatial_features, cell_size_feat):
        """
        Args:
            coord_features: (B, H_tgt, W_tgt, coord_dim)
            spatial_features: (B, H_tgt, W_tgt, embed_dim)
            cell_size_feat: (B, H_tgt, W_tgt, 2)
        """
        x = torch.cat([coord_features, spatial_features, cell_size_feat], dim=-1)
        logits = self.mlp(x)
        
        # Enforce physical constraints of spectral unmixing: Non-negativity and Sum-To-One (ANC/ASC)
        abundances = F.softmax(logits / torch.clamp(self.temperature, min=0.1), dim=-1)
        return abundances


class LinearJointUnmixingModule(nn.Module):
    """Ultra-lightweight Linear Joint Attention for Endmembers (K) and Abundances (N_pixels).

    Memory Complexity: O(N * K^2) instead of standard Softmax O(N^2).
    Linear scaling with spatial resolution (N = H * W).
    """

    def __init__(self, num_endmembers=45, eps=1e-6):
        super().__init__()
        self.num_endmembers = num_endmembers
        self.eps = eps

        # Projections across the small endmember slot dimension (K)
        self.q_proj = nn.Linear(num_endmembers, num_endmembers, bias=False)
        self.k_proj = nn.Linear(num_endmembers, num_endmembers, bias=False)
        self.v_proj = nn.Linear(num_endmembers, num_endmembers, bias=False)
        self.out_proj = nn.Linear(num_endmembers, num_endmembers, bias=False)

        # Non-negative kernel function for linear attention: phi(x) = elu(x) + 1
        self.kernel = lambda x: F.elu(x) + 1.0

        # Zero-initialized blend scale so model starts 100% as standard linear unmixing
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, endmembers, abundances_flat):
        """Args:

            endmembers: (B, C_hsi, K) Endmember spectral matrix
            abundances_flat: (B, N_pixels, K) Continuous high-res abundances
        Returns:
            predicted_flat: (B, C_hsi, N_pixels) Reconstructed HSI cube
        """
        B, C_hsi, K = endmembers.shape
        _, N_pixels, _ = abundances_flat.shape

        # 1. Base Linear Physical Unmixing: (B, C_hsi, K) x (B, K, N_pixels) -> (B, C_hsi, N_pixels)
        base_reconstruction = torch.bmm(
            endmembers, abundances_flat.transpose(1, 2)
        )

        # 2. Linear Attention Kernel Projections
        # Q, K_val, V_val shapes: (B, N_pixels, K)
        Q = self.kernel(self.q_proj(abundances_flat))
        K_val = self.kernel(self.k_proj(abundances_flat))
        V_val = self.v_proj(abundances_flat)

        # 3. Associative Multiplication Trick: Compute (K_val^T @ V_val) FIRST
        # Shape: (B, K, N_pixels) @ (B, N_pixels, K) -> (B, K, K) [Tiny matrix!]
        kv_context = torch.bmm(K_val.transpose(1, 2), V_val)

        # Normalization denominator sum over spatial dimension: (B, K, 1)
        k_sum = K_val.sum(dim=1, keepdim=True).transpose(1, 2)

        # 4. Multiply Q by the compressed (K x K) context: (B, N_pixels, K) @ (B, K, K) -> (B, N_pixels, K)
        num = torch.bmm(Q, kv_context)
        den = torch.bmm(Q, k_sum) + self.eps

        attn_out = self.out_proj(num / den)  # (B, N_pixels, K)

        # 5. Map linear joint features back through endmember dictionary: (B, C_hsi, K) x (B, K, N_pixels)
        refined_flat = torch.bmm(endmembers, attn_out.transpose(1, 2))

        # 6. Residual output starting strictly from standard physical base
        predicted_flat = base_reconstruction + self.gamma * refined_flat

        return predicted_flat


class UnmixingINRNet(SuperResolutionModel):

    def __init__(self, hsi_bands=164, msi_bands=1, embed_dim=128, num_blocks=4, coord_dim=64, num_endmembers=16, base_omega=30.0):
        super().__init__()
        self.num_endmembers = num_endmembers
        self.num_bands_hsi = hsi_bands
        
        # 1. Image-conditioned Endmember Dictionary Generator
        # Predicts a dynamic mixing matrix E of size (B, num_bands_hsi, num_endmembers)
        self.endmember_extractor = ChannelAttentionEndmemberExtractor(
            num_bands_hsi=hsi_bands,
            num_endmembers=num_endmembers,
            hidden_dim=256
        )

        self.spatial_backbone = AttentionGuidedBackbone(
            hsi_bands=hsi_bands,
            msi_bands=msi_bands,
            embed_dim=embed_dim
        )
        
        # 3. LTE & Implicit Decoder
        self.lte = RandomFourierFeatures(in_features=2, mapping_features=coord_dim, scale=base_omega)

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

        # --- PHASE 2: CONTINUOUS SPATIAL BACKBONE ---
        lr_hsi_up = F.interpolate(lr_hsi, size=(H_tgt, W_tgt), mode='bicubic', align_corners=True)

        feat_map = self.spatial_backbone(lr_hsi_up, hr_msi)
        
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

        # edge_density = self.edge_estimator(hr_msi).permute(0, 2, 3, 1)
        
        # Abundances are evaluated for all target grid pixels simultaneously
        # abundances = self.decoder(coords_offset, cell_size, spatial_features, edge_density) # (B, H_tgt, W_tgt, K)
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
                epoch=epoch,
                input_hsi=input_hsi,
                input_msi=input_msi,
            )

            loss.backward()

            for key, val in loss_dict.items():
                epoch_stats[key] += val

            optimizer.step()

        for key, val in epoch_stats.items():
            epoch_stats[key] = epoch_stats[key] / len(dataloader)

        return epoch_stats

    def validate(self, dataloader: torch.utils.data.DataLoader, epoch: int = 0, **kwargs) -> dict:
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
                    epoch=epoch,
                    input_hsi=input_hsi,
                    input_msi=input_msi,
                )

                for key, val in loss_dict.items():
                    epoch_stats[key] += val

        for key, val in epoch_stats.items():
            epoch_stats[key] = epoch_stats[key] / len(dataloader)

        return epoch_stats["Main Loss"], epoch_stats

    def loss(self, output: torch.Tensor, targets: torch.Tensor, epoch: int = 0, **kwargs) -> tuple[torch.Tensor, dict]:
        """
        Computes the loss between the predicted and target HSI cubes.
        Returns the main loss and a dictionary of additional metrics.
        """
        if targets is None:
            raise ValueError("Targets must be provided for loss computation.")

        # Main loss: Mean Squared Error (MSE)
        l1_loss = F.l1_loss(output, targets)
        sam_loss = compute_sam_torch(output, targets)

        loss = l1_loss + (0.1 * sam_loss)

        # Additional metrics can be added here (e.g., PSNR, SAM, etc.)
        loss_dict = {
            "Loss": loss.item(),
            "L1": l1_loss.item(),
            "SAM": sam_loss.item(),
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

        return loss, loss_dict

    def inference(self, hsi: torch.Tensor, msi: torch.Tensor | None = None) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            hsi = hsi.to(self._device)
            if msi is not None:
                msi = msi.to(self._device)
            # output, _, _, _, _ = self.forward(hsi, msi)
            output = self.forward(hsi, msi)
        return output


class UnsupervisedUnmixingINRNet(UnmixingINRNet):
    """
    A variant of the UnmixingINRNet that is designed for unsupervised training scenarios.
    It can be trained without direct access to high-resolution ground truth HSI data.
    """
    def __init__(
        self,
        hsi_bands=164,
        msi_bands=1,
        embed_dim=128,
        num_blocks=4,
        coord_dim=64,
        num_endmembers=16,
        base_omega=30.0,
        srf_model_path: Path | None = None,
        psf_model_path: Path | None = None,
        psf_kernel_size: int = 7,
        freeze_srf: bool = False,
        freeze_psf: bool = False,
        srf_model_type: str = "linear",
        scale: int = 4,
    ):
        super().__init__(hsi_bands, msi_bands, embed_dim, num_blocks, coord_dim, num_endmembers, base_omega)
        self.scale = scale

        if psf_model_path is not None:
            self.psf_model = AnisotropicPSFKernel.from_weights(psf_model_path)
        else:
            self.psf_model = AnisotropicPSFKernel(kernel_size=psf_kernel_size)

        if srf_model_type == "gaussian":
            if srf_model_path is not None:
                self.srf_model = GaussianSRFModel.from_weights(srf_model_path, n_bands=hsi_bands)
            else:
                self.srf_model = GaussianSRFModel(n_bands=hsi_bands)
        elif srf_model_type == "linear":
            if srf_model_path is not None:
                self.srf_model = SRFModel.from_weights(srf_model_path, n_bands=hsi_bands)
            else:
                self.srf_model = SRFModel(n_bands=hsi_bands)
        else:
            raise ValueError(f"Unsupported srf_model_type: \"{srf_model_type}\", chose either \"linear\" or \"gaussian\".")

        if freeze_psf:
            for param in self.psf_model.parameters():
                param.requires_grad = False

        if freeze_srf:
            for param in self.srf_model.parameters():
                param.requires_grad = False


    def loss(self, output: torch.Tensor, targets: torch.Tensor | None, epoch:int = 0, **kwargs) -> tuple[torch.Tensor, dict]:
        """
        Computes the loss for unsupervised training.
        Since targets may not be available, we rely on self-supervised or proxy losses.
        """
        loss_dict = {}

        input_hsi = kwargs.get("input_hsi", None)
        input_msi = kwargs.get("input_msi", None)

        hsi_reconstructed = self.psf_model(output, target_size=input_hsi.shape[-2:])
        msi_reconstructed = self.srf_model(output)

        loss_hsi = F.l1_loss(hsi_reconstructed, input_hsi)
        loss_sam = compute_sam_torch(hsi_reconstructed, input_hsi)
        loss_msi = F.l1_loss(msi_reconstructed, input_msi)

        loss = loss_hsi + loss_msi + (0.1 * loss_sam)
        
        # If targets are provided, compute supervised loss
        loss_dict.update({
            "Loss": loss.item(),
            "Loss HSI": loss_hsi.item(),
            "Loss MSI": loss_msi.item(),
            "SAM": loss_sam.item(),
        })

        if not self.training:
            if self.val_dataset_statistics is None:
                raise RuntimeError("Validation dataset statistics have not been computed.")
            
            if targets is None:
                logger.warning(
                    "No ground truth target provided for validation, we compute the metrics by "
                    "comparing the outputs spatially degraded by the PSF model to the input HSI. "
                    "The obtained metrics may not be representative of the actual performance of "
                    "the model, since the degradation may not be perfect."
                )

            if targets is None:
                metrics = {
                    "PSNR(PAN)": compute_psnr_torch(msi_reconstructed, input_msi, max_value=self.val_dataset_statistics["max"], min_value=self.val_dataset_statistics["min"]),
                    "PSNR(HSI)": compute_psnr_torch(hsi_reconstructed, input_hsi, max_value=self.val_dataset_statistics["max"], min_value=self.val_dataset_statistics["min"]),
                    "SSIM": compute_ssim_torch(msi_reconstructed, input_msi, max_value=self.val_dataset_statistics["max"], min_value=self.val_dataset_statistics["min"]),
                    "SAM": compute_sam_torch(hsi_reconstructed, input_hsi)
                }
            else:
                metrics = compute_metrics_torch(targets, output, upsampling_ratio=self.scale, max_value=self.val_dataset_statistics["max"], min_value=self.val_dataset_statistics["min"])
            loss_dict.update(metrics)
        elif not self.training and targets is None:
            if self.val_dataset_statistics is None:
                raise RuntimeError("Validation dataset statistics weren't computed.")

        return loss, loss_dict


class UnsupervisedUnmixingINRNetV2(UnsupervisedUnmixingINRNet):
    def __init__(
        self,
        hsi_bands=164,
        msi_bands=1,
        embed_dim=128,
        num_blocks=4,
        coord_dim=64,
        num_endmembers=16,
        base_omega=30.0,
        srf_model_path: Path | None = None,
        psf_model_path: Path | None = None,
        psf_kernel_size: int = 7,
        freeze_srf: bool = False,
        freeze_psf: bool = False,
        srf_model_type: str = "linear",
        scale: int = 4,
    ):
        nn.Module.__init__(self)

        self.num_endmembers = num_endmembers
        self.num_bands_hsi = hsi_bands
        
        # 1. Image-conditioned Endmember Dictionary Generator
        # Predicts a dynamic mixing matrix E of size (B, num_bands_hsi, num_endmembers)
        self.endmember_extractor = ChannelAttentionEndmemberExtractor(
            num_bands_hsi=hsi_bands,
            num_endmembers=num_endmembers,
            hidden_dim=256
        )

        self.cross_attn_unmix = LinearJointUnmixingModule(
            num_endmembers=num_endmembers,
        )

        self.spatial_backbone = AttentionGuidedBackbone(
            hsi_bands=hsi_bands,
            msi_bands=msi_bands,
            embed_dim=embed_dim
        )
        
        # 3. LTE & Implicit Decoder
        self.lte = RandomFourierFeatures(in_features=2, mapping_features=coord_dim, scale=base_omega)

        # Decoder with implicit neural representation
        self.decoder = MultiBandAbundanceDecoder(coord_dim, embed_dim, hidden_dim=256, num_endmembers=num_endmembers)
        
        self.residual_refinement = nn.Sequential(
            nn.Conv2d(hsi_bands + msi_bands, embed_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(embed_dim, hsi_bands, kernel_size=3, padding=1)
        )

        # Zero-initialize the final layer so training starts purely from the linear base
        nn.init.zeros_(self.residual_refinement[-1].weight)
        nn.init.zeros_(self.residual_refinement[-1].bias)

        self.val_dataset_statistics = None

        self.scale = scale

        if psf_model_path is not None:
            self.psf_model = AnisotropicPSFKernel.from_weights(psf_model_path)
        else:
            self.psf_model = AnisotropicPSFKernel(kernel_size=psf_kernel_size)

        if srf_model_type == "gaussian":
            if srf_model_path is not None:
                self.srf_model = GaussianSRFModel.from_weights(srf_model_path, n_bands=hsi_bands)
            else:
                self.srf_model = GaussianSRFModel(n_bands=hsi_bands)
        elif srf_model_type == "linear":
            if srf_model_path is not None:
                self.srf_model = SRFModel.from_weights(srf_model_path, n_bands=hsi_bands)
            else:
                self.srf_model = SRFModel(n_bands=hsi_bands)
        else:
            raise ValueError(f"Unsupported srf_model_type: \"{srf_model_type}\", chose either \"linear\" or \"gaussian\".")

        if freeze_psf:
            for param in self.psf_model.parameters():
                param.requires_grad = False

        if freeze_srf:
            for param in self.srf_model.parameters():
                param.requires_grad = False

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

        # --- PHASE 2: CONTINUOUS SPATIAL BACKBONE ---
        lr_hsi_up = F.interpolate(lr_hsi, size=(H_tgt, W_tgt), mode='bicubic', align_corners=True)
        feat_map = self.spatial_backbone(lr_hsi_up, hr_msi)
        
        # --- PHASE 3: LTE COORDINATE EMBEDDING ---
        # Generate target scale grid coordinates
        grid_coords = get_coordinate_grid(H_tgt, W_tgt, device=lr_hsi.device).unsqueeze(0).repeat(B, 1, 1, 1) # (B, H_tgt, W_tgt, 2)
        
        # Calculate coordinate offsets relative to cell sizes for the LTE localized space mapping
        cell_size = torch.tensor([2.0 / W_tgt, 2.0 / H_tgt], device=lr_hsi.device).view(1, 1, 1, 2).repeat(B, H_tgt, W_tgt, 1)
        # coords_offset = (grid_coords % cell_size) - (cell_size / 2.0)
        
        # Transform offsets via LTE texture function
        coord_features = self.lte(grid_coords) # (B, H_tgt, W_tgt, coord_dim)
        
        # --- PHASE 4: IMPLICIT ABUNDANCE ESTIMATION ---
        # Permute spatial features to align with the coordinate grids
        spatial_features = feat_map.permute(0, 2, 3, 1) # (B, H_tgt, W_tgt, embed_dim)

        # edge_density = self.edge_estimator(hr_msi).permute(0, 2, 3, 1)
        
        # Abundances are evaluated for all target grid pixels simultaneously
        # abundances = self.decoder(coords_offset, cell_size, spatial_features, edge_density) # (B, H_tgt, W_tgt, K)
        abundances = self.decoder(coord_features, spatial_features, cell_size) # (B, H_tgt, W_tgt, K)
        
        # --- PHASE 5: LINEAR SPECTRAL UNMIXING RECONSTRUCTION ---
        # Flatten abundances to (B, H_tgt * W_tgt, K)
        abundances_flat = abundances.view(B, H_tgt * W_tgt, self.num_endmembers)
        
        # Linear matrix multiplication: (B, 164, K) x (B, K, H_tgt * W_tgt)
        # predicted_flat = torch.bmm(endmembers, abundances_flat.transpose(1, 2)) # (B, 164, H_tgt * W_tgt)
        
        # Reshape back to full continuous high-res spectral cube
        # predicted_hsi = predicted_flat.view(B, self.num_bands_hsi, H_tgt, W_tgt)

        predicted_flat = self.cross_attn_unmix(endmembers, abundances_flat)  # (B, 164, H_tgt * W_tgt)
        predicted_hsi = predicted_flat.view(B, self.num_bands_hsi, H_tgt, W_tgt)

        # Add the output of the residual output
        predicted_hsi = predicted_hsi + self.residual_refinement(torch.cat([lr_hsi_up, hr_msi], dim=1))
        
        return predicted_hsi

    @override
    def validate(self, dataloader: torch.utils.data.DataLoader, epoch: int = 0, adapt: bool = False) -> dict:
        self.eval()

        self._compute_val_statistics(dataloader)
        epoch_stats = defaultdict(float)

        for batch in tqdm(dataloader, total=len(dataloader), desc=f"Validating Epoch {epoch}"):
            input_hsi, input_msi = batch["lr_hsi"].to(self._device), batch["hr_msi"].to(self._device)
    
            target = None
            if "hr_hsi" in batch:
                target = batch["hr_hsi"].to(self._device)

            if adapt:
                output = self.adapt_and_predict(input_hsi, input_msi, num_steps=50, lr=1e-4)
            else:
                with torch.no_grad():
                    output = self(input_hsi, input_msi)

            _, loss_dict = self.loss(
                output,
                target,
                epoch=epoch,
                input_hsi=input_hsi,
                input_msi=input_msi,
            )

            for key, val in loss_dict.items():
                epoch_stats[key] += val

        for key, val in epoch_stats.items():
            epoch_stats[key] = epoch_stats[key] / len(dataloader)

        return epoch_stats["Main Loss"], epoch_stats

    def adapt_and_predict(self, lr_hsi, hr_msi, num_steps=50, lr=5e-4, target_shape=None):
        adapted_model = copy.deepcopy(self)
        
        # 1. Set entire model to eval mode first (freezes BatchNorm/Dropout statistics)
        adapted_model.train()

        # 2. Freeze everything by default
        for param in adapted_model.parameters():
            param.requires_grad = False

        # 3. Unfreeze only endmember extractor & implicit decoder (avoid residual shortcut)
        for param in adapted_model.spatial_backbone.parameters():
            param.requires_grad = True
        for param in adapted_model.endmember_extractor.parameters():
            param.requires_grad = True
        for param in adapted_model.decoder.parameters():
            param.requires_grad = True

        trainable_params = [p for p in adapted_model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)

        for _ in range(num_steps):
            optimizer.zero_grad()

            # Forward pass in eval mode for backbone stability
            pred_hsi = adapted_model(lr_hsi, hr_msi, target_shape=target_shape)

            # Compute physical consistency loss
            loss, _ = adapted_model.loss(pred_hsi, targets=None, input_hsi=lr_hsi, input_msi=hr_msi)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

        # Final forward pass
        with torch.no_grad():
            pred_hsi = adapted_model(lr_hsi, hr_msi, target_shape=target_shape)

        return pred_hsi

    @override
    def inference(self, hsi: torch.Tensor, msi: torch.Tensor | None = None, adapt: bool = False) -> torch.Tensor:
        self.eval()
        if adapt:
            return self.adapt_and_predict(hsi, msi, num_steps=50, lr=1e-3)
        else:
            with torch.no_grad():
                return self(hsi, msi)


class InstanceInvariantSpatialBackbone(nn.Module):
    """
    Spatial backbone using Instance Normalization to strip site-specific style/contrast variations.
    """
    def __init__(self, hsi_bands=164, msi_bands=1, embed_dim=128):
        super().__init__()
        in_channels = hsi_bands + msi_bands
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, kernel_size=3, padding=1),
            nn.InstanceNorm2d(embed_dim, affine=True),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.InstanceNorm2d(embed_dim, affine=True),
            nn.GELU()
        )

    def forward(self, lr_hsi_up, hr_msi):
        x = torch.cat([lr_hsi_up, hr_msi], dim=1)
        return self.stem(x)


class EndmemberCache(nn.Module):
    def __init__(self, num_endmembers=16, num_bands_hsi=164, init_method="quantiles"):
        super().__init__()
        self.num_endmembers = num_endmembers
        self.num_bands_hsi = num_bands_hsi
        self.init_method = init_method
        self.endmember_cache = nn.ParameterDict()

    @staticmethod
    def compute_hsi_hash(lr_hsi_single: torch.Tensor) -> str:
        """
        Computes a fast, deterministic, cross-platform hash for an input HSI tensor.
        
        Args:
            lr_hsi_single: Tensor of shape (C, H, W) or (1, C, H, W)
        Returns:
            A clean parameter key string (e.g., 'h_a1b2c3d4e5f67890')
        """
        if lr_hsi_single.ndim == 4:
            lr_hsi_single = lr_hsi_single.squeeze(0)

        C, H, W = lr_hsi_single.shape

        # Sample a 16x16 spatial grid across the image
        grid_h = torch.linspace(0, H - 1, steps=min(16, H)).long()
        grid_w = torch.linspace(0, W - 1, steps=min(16, W)).long()
        subsample = lr_hsi_single[:, grid_h][:, :, grid_w]

        # Per-channel min and max stats
        ch_mins = lr_hsi_single.amin(dim=(1, 2))
        ch_maxs = lr_hsi_single.amax(dim=(1, 2))

        # Build compact fingerprint
        fingerprint = torch.cat([
            subsample.flatten(),
            ch_mins,
            ch_maxs
        ], dim=0)

        # Quantize floats to 16-bit integers to guarantee cross-platform reproducibility
        quantized = (fingerprint * 10000.0).to(torch.int32).cpu().numpy()

        hasher = hashlib.sha256(quantized.tobytes())
        return f"h_{hasher.hexdigest()[:16]}"

    @classmethod
    def init_endmembers_kmeans(cls, lr_hsi_single: torch.Tensor, num_endmembers: int) -> torch.Tensor:
        """
        Initializes K endmembers using spectral cluster centroids.
        """
        C, H, W = lr_hsi_single.shape
        pixels = lr_hsi_single.reshape(C, -1).T  # (N, C)
        
        # Randomly select K initial seeds
        seed_ids = torch.randperm(pixels.shape[0])[:num_endmembers]
        centroids = pixels[seed_ids].clone()  # (K, C)
        
        # 5 quick Lloyd iterations on GPU
        for _ in range(5):
            dists = torch.cdist(pixels, centroids)  # (N, K)
            labels = torch.argmin(dists, dim=1)     # (N,)
            for k in range(num_endmembers):
                mask = (labels == k)
                if mask.sum() > 0:
                    centroids[k] = pixels[mask].mean(dim=0)

        # Return shape (1, C, K)
        return centroids.T.unsqueeze(0)

    @classmethod
    def init_endmembers_quantiles(cls, lr_hsi_single: torch.Tensor, num_endmembers: int) -> torch.Tensor:
        lr_3d = lr_hsi_single.squeeze(0) if lr_hsi_single.ndim == 4 else lr_hsi_single
        C, H, W = lr_3d.shape
        lr_flat = lr_3d.reshape(C, -1)  # (C, N)

        # Select pixels at evenly spaced quantiles of overall brightness/energy
        # to ensure endmembers cover full range from darkest to brightest material.
        pixel_energies = torch.norm(lr_flat, dim=0) # (N,)
        sorted_indices = torch.argsort(pixel_energies)

        # Sample K endmembers evenly from lowest to highest energy pixels
        sample_positions = torch.linspace(0, lr_flat.shape[-1] - 1, steps=self.num_endmembers).long()
        selected_pixel_ids = sorted_indices[sample_positions]

        # Extract initial endmembers (1, C, K)
        E_init = lr_flat[:, selected_pixel_ids].unsqueeze(0).clone()
        
        # Enforce initial positive bounds
        E_init = F.relu(E_init) + 1e-4

        return E_init

    def get_or_init(self, lr_hsi_single: torch.Tensor) -> nn.Parameter:
        """
        Retrieves cached endmembers solely based on the image tensor hash.
        """
        cache_key = self.compute_hsi_hash(lr_hsi_single)

        if cache_key in self.endmember_cache:
            return self.endmember_cache[cache_key]

        logger.info("Initializing endmembers for new HSI input (cache key: %s)", cache_key)

        if self.init_method == "kmeans":
            E_init = self.init_endmembers_kmeans(lr_hsi_single, self.num_endmembers)
        elif self.init_method == "quantiles":
            E_init = self.init_endmembers_quantiles(lr_hsi_single, self.num_endmembers)
        else:
            raise ValueError(f"Unsupported init_method: {self.init_method}. Choose 'kmeans' or 'quantiles'.")

        param = nn.Parameter(E_init)
        self.endmember_cache[cache_key] = param
        return param

    def get_batch_endmembers(self, lr_hsi_batch: torch.Tensor):
        """
        Retrieves/initializes endmembers for a batch of low-res HSI images.

        Args:
            lr_hsi_batch: Tensor of shape (B, C, H, W)
        Returns:
            E_batch_tensor: (B, C, K) concatenated tensor for computation graph
            E_param_list: list of leaf nn.Parameter objects for the optimizer
        """
        E_param_list = []
        for i in range(lr_hsi_batch.shape[0]):
            e_param = self.get_or_init(lr_hsi_batch[i])
            E_param_list.append(e_param)
        
        E_batch_tensor = torch.cat(E_param_list, dim=0)
        return E_batch_tensor, E_param_list

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        """
        Pre-instantiates cached parameter tensors during state_dict loading.
        """
        dict_attr = "endmember_cache" if hasattr(self, "endmember_cache") else "cache"
        target_dict = getattr(self, dict_attr)
        sub_prefix = f"{prefix}{dict_attr}."

        for key, tensor in list(state_dict.items()):
            if key.startswith(sub_prefix):
                param_key = key[len(sub_prefix):]
                if param_key not in target_dict:
                    target_dict[param_key] = nn.Parameter(torch.empty_like(tensor))

        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )


def compute_endmember_diversity_loss(E_bounded: torch.Tensor) -> torch.Tensor:
    """
    Penalizes high cosine similarity between endmember vectors.
    E_bounded shape: (B, C, K)
    """
    B, C, K = E_bounded.shape
    # Normalize along spectral dimension C
    E_norm = F.normalize(E_bounded, p=2, dim=1) # (B, C, K)
    
    # Gram matrix of cosine similarities between all endmember pairs
    # Shape: (B, K, K)
    cos_sim = torch.bmm(E_norm.transpose(1, 2), E_norm)
    
    # Identity matrix to mask self-similarity
    I = torch.eye(K, device=E_bounded.device).unsqueeze(0)
    
    # Penalize off-diagonal elements
    off_diag_sim = (cos_sim - I).pow(2)
    return off_diag_sim.mean()

class UnsupervisedUnmixingINRNetV3(SuperResolutionModel):
    def __init__(
        self,
        hsi_bands=164,
        msi_bands=1,
        embed_dim=128,
        num_blocks=4,
        coord_dim=64,
        num_endmembers=16,
        base_omega=30.0,
        srf_model_path: Path | None = None,
        psf_model_path: Path | None = None,
        psf_kernel_size: int = 7,
        freeze_srf: bool = False,
        freeze_psf: bool = False,
        srf_model_type: str = "linear",
        scale: int = 4,
        validate_adapt: bool = False,
        endmember_init_method: str = "quantiles"
    ):
        super(UnsupervisedUnmixingINRNetV3, self).__init__()
    
        self.num_endmembers = num_endmembers
        self.num_bands_hsi = hsi_bands
        self.scale = scale
        self.validate_adapt = validate_adapt

        self.cache = EndmemberCache(num_endmembers=num_endmembers, num_bands_hsi=hsi_bands, init_method=endmember_init_method)

        self.spatial_backbone = InstanceInvariantSpatialBackbone(
            hsi_bands=hsi_bands,
            msi_bands=msi_bands,
            embed_dim=embed_dim
        )
        
        self.lte = RandomFourierFeatures(in_features=2, mapping_features=coord_dim, scale=base_omega)
        self.decoder = MultiBandAbundanceDecoder(coord_dim, embed_dim, hidden_dim=256, num_endmembers=num_endmembers)

        # self.cross_attn_unmix = LinearJointUnmixingModule(
        #     num_endmembers=num_endmembers,
        # )

        # self.spatial_backbone = AttentionGuidedBackbone(
        #     hsi_bands=hsi_bands,
        #     msi_bands=msi_bands,
        #     embed_dim=embed_dim
        # )
        
        if psf_model_path is not None:
            self.psf_model = AnisotropicPSFKernel.from_weights(psf_model_path)
        else:
            self.psf_model = AnisotropicPSFKernel(kernel_size=psf_kernel_size)

        if srf_model_type == "gaussian":
            self.srf_model = GaussianSRFModel.from_weights(srf_model_path, n_bands=hsi_bands) if srf_model_path else GaussianSRFModel(n_bands=hsi_bands)
        else:
            self.srf_model = SRFModel.from_weights(srf_model_path, n_bands=hsi_bands) if srf_model_path else SRFModel(n_bands=hsi_bands)

        if freeze_psf:
            for param in self.psf_model.parameters():
                param.requires_grad = False

        if freeze_srf:
            for param in self.srf_model.parameters():
                param.requires_grad = False

        self.val_dataset_statistics = None

    def forward(self, lr_hsi, hr_msi, E_latent: torch.Tensor, target_shape=None):
        """
        Args:
            lr_hsi: (B, 164, h, w) Low-res HSI input
            hr_msi: (B, 1, H, W) High-res Guidance PAN image
            E_latent: (B, 164, K) Explicit optimizable endmember tensor.
        """
        B, _, h_lr, w_lr = lr_hsi.shape
        H_tgt, W_tgt = target_shape if target_shape is not None else hr_msi.shape[2:]

        # Enforce physical Non-Negativity on Endmembers (ANC)
        E_bounded = F.relu(E_latent)

        # --- PHASE 1: SPATIAL FEATURE EXTRACTION & COORDINATES ---
        lr_hsi_up = F.interpolate(lr_hsi, size=(H_tgt, W_tgt), mode='bicubic', align_corners=True)
        feat_map = self.spatial_backbone(lr_hsi_up, hr_msi) # (B, embed_dim, H_tgt, W_tgt)
        
        grid_coords = get_coordinate_grid(H_tgt, W_tgt, device=lr_hsi.device).unsqueeze(0).repeat(B, 1, 1, 1)
        cell_size = torch.tensor([2.0 / W_tgt, 2.0 / H_tgt], device=lr_hsi.device).view(1, 1, 1, 2).repeat(B, H_tgt, W_tgt, 1)
        coord_features = self.lte(grid_coords)

        # --- PHASE 2: IMPLICIT ABUNDANCE MAPS (ANC + ASC CONSTRAINED) ---
        spatial_features = feat_map.permute(0, 2, 3, 1) # (B, H_tgt, W_tgt, embed_dim)
        raw_abundances = self.decoder(coord_features, spatial_features, cell_size) # (B, H_tgt, W_tgt, K)
        
        abundances = F.relu(raw_abundances)
        abundances = abundances / (abundances.sum(dim=-1, keepdim=True) + 1e-8)  # Normalize to sum to 1

        # --- PHASE 3: PHYSICAL RECONSTRUCTION MATRIX MULTIPLICATION ---
        # predicted_flat = self.cross_attn_unmix(E_bounded, abundances.view(B, H_tgt * W_tgt, self.num_endmembers)) # (B, 164, H_tgt * W_tgt)
        abundances_flat = abundances.view(B, H_tgt * W_tgt, self.num_endmembers) # (B, N, K)
        predicted_flat = torch.bmm(E_bounded, abundances_flat.transpose(1, 2)) # (B, 164, N)
        
        predicted_hsi = predicted_flat.view(B, self.num_bands_hsi, H_tgt, W_tgt)
        return predicted_hsi, E_bounded

    def adapt_and_predict(self, lr_hsi, hr_msi, num_steps=1000, lr_inr=1e-3, lr_e=5e-2, target_shape=None):
        """
        Instance-specific zero-shot adaptation loop on Target Dataset scenes.
        Optimizes BOTH the spatial INR parameters and instance endmembers E directly.
        """
        # Clone model to prevent leakages across validation batches
        adapted_model = copy.deepcopy(self)
        adapted_model.train()

        E_param, E_list = adapted_model.cache.get_batch_endmembers(lr_hsi)

        # 2. Exclude cache parameters from the main network parameter set
        cache_param_ids = {id(p) for p in adapted_model.cache.parameters()}
        inr_params = [p for p in adapted_model.parameters() if id(p) not in cache_param_ids and p.requires_grad]

        # 3. Instantiate AdamW without parameter overlap
        optimizer = torch.optim.AdamW([
            {"params": inr_params, "lr": lr_inr},
            {"params": E_list, "lr": lr_e}
        ], weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_steps, eta_min=1e-5)

        for step in range(num_steps):
            optimizer.zero_grad()

            pred_hsi, E_bounded = adapted_model(lr_hsi, hr_msi, E_latent=E_param, target_shape=target_shape)

            loss, _ = adapted_model.loss(
                pred_hsi,
                None,
                epoch=step,
                input_hsi=lr_hsi,
                input_msi=hr_msi,
                E_bounded=E_bounded
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapted_model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            # scheduler.zero_grad()

        # Final evaluation pass
        adapted_model.eval()
        with torch.no_grad():
            pred_hsi, E_bounded = adapted_model(lr_hsi, hr_msi, E_latent=E_param, target_shape=target_shape)

        return pred_hsi, E_bounded

    def train_epoch(self, optimizer: torch.optim.Optimizer, dataloader: torch.utils.data.DataLoader, epoch: int = 0) -> dict:
        self.train()

        epoch_stats = defaultdict(float)

        for batch in tqdm(dataloader, total=len(dataloader), desc=f"Training Epoch {epoch}"):
            input_hsi, input_msi = batch["lr_hsi"].to(self._device), batch["hr_msi"].to(self._device)

            E_latent, E_list = self.cache.get_batch_endmembers(input_hsi)  # (B, 164, K)
            opt_endmembers = torch.optim.AdamW(E_list, lr=5e-3, weight_decay=1e-4)
                
            target = None
            if "hr_hsi" in batch:
                target = batch["hr_hsi"].to(self._device)

            optimizer.zero_grad()
            opt_endmembers.zero_grad()

            output, E_bounded = self(input_hsi, input_msi, E_latent=E_latent)

            loss, loss_dict = self.loss(
                output,
                target,
                epoch=epoch,
                input_hsi=input_hsi,
                input_msi=input_msi,
                E_bounded=E_bounded
            )

            loss.backward()

            # torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            # torch.nn.utils.clip_grad_norm_(E_param_list, max_norm=1.0)

            for key, val in loss_dict.items():
                epoch_stats[key] += val

            optimizer.step()
            opt_endmembers.step()

        for key, val in epoch_stats.items():
            epoch_stats[key] = epoch_stats[key] / len(dataloader)

        return epoch_stats

    @override
    def validate(self, dataloader: torch.utils.data.DataLoader, epoch: int = 0) -> dict:
        self.eval()

        self._compute_val_statistics(dataloader)
        epoch_stats = defaultdict(float)

        for batch in tqdm(dataloader, total=len(dataloader), desc=f"Validating Epoch {epoch}"):
            input_hsi, input_msi = batch["lr_hsi"].to(self._device), batch["hr_msi"].to(self._device)

            E_latent, _ = self.cache.get_batch_endmembers(input_hsi)  # (B, 164, K)
 
            target = None
            if "hr_hsi" in batch:
                target = batch["hr_hsi"].to(self._device)

            if self.validate_adapt:
                output, E_bounded = self.adapt_and_predict(input_hsi, input_msi)
            else:
                with torch.no_grad():
                    output, E_bounded = self(input_hsi, input_msi, E_latent)

            _, loss_dict = self.loss(
                output,
                target,
                epoch=epoch,
                input_hsi=input_hsi,
                input_msi=input_msi,
                E_bounded=E_bounded,
            )

            for key, val in loss_dict.items():
                epoch_stats[key] += val

        for key, val in epoch_stats.items():
            epoch_stats[key] = epoch_stats[key] / len(dataloader)

        return epoch_stats["Main Loss"], epoch_stats

    @override
    def inference(self, hsi: torch.Tensor, msi: torch.Tensor | None = None, adapt: bool = False) -> torch.Tensor:
        self.eval()
        if adapt:
            return self.adapt_and_predict(hsi, msi)[0]
        else:
            with torch.no_grad():
                E_latent, _ = self.cache.get_batch_endmembers(hsi)
                return self(hsi, msi, E_latent)[0]

    def loss(self, output: torch.Tensor, targets: torch.Tensor | None, epoch:int = 0, **kwargs) -> tuple[torch.Tensor, dict]:
        """
        Computes the loss for unsupervised training.
        Since targets may not be available, we rely on self-supervised or proxy losses.
        """
        loss_dict = {}

        input_hsi = kwargs.get("input_hsi", None)
        input_msi = kwargs.get("input_msi", None)
        E_bounded = kwargs.get("E_bounded", None)

        hsi_reconstructed = self.psf_model(output, target_size=input_hsi.shape[-2:])
        msi_reconstructed = self.srf_model(output)

        loss_hsi = F.l1_loss(hsi_reconstructed, input_hsi)
        loss_sam = compute_sam_torch(hsi_reconstructed, input_hsi)
        loss_msi = F.l1_loss(msi_reconstructed, input_msi)
        loss_div = compute_endmember_diversity_loss(E_bounded)

        loss = loss_hsi + loss_msi + (0.1 * loss_sam) + (0.05 * loss_div)
        
        # If targets are provided, compute supervised loss
        loss_dict.update({
            "Loss": loss.item(),
            "Loss HSI": loss_hsi.item(),
            "Loss MSI": loss_msi.item(),
            "SAM": loss_sam.item(),
        })

        if not self.training:
            if self.val_dataset_statistics is None:
                raise RuntimeError("Validation dataset statistics have not been computed.")
            
            if targets is None:
                logger.warning(
                    "No ground truth target provided for validation, we compute the metrics by "
                    "comparing the outputs spatially degraded by the PSF model to the input HSI. "
                    "The obtained metrics may not be representative of the actual performance of "
                    "the model, since the degradation may not be perfect."
                )

            if targets is None:
                metrics = {
                    "PSNR(PAN)": compute_psnr_torch(msi_reconstructed, input_msi, max_value=self.val_dataset_statistics["max"], min_value=self.val_dataset_statistics["min"]),
                    "PSNR(HSI)": compute_psnr_torch(hsi_reconstructed, input_hsi, max_value=self.val_dataset_statistics["max"], min_value=self.val_dataset_statistics["min"]),
                    "SSIM": compute_ssim_torch(msi_reconstructed, input_msi, max_value=self.val_dataset_statistics["max"], min_value=self.val_dataset_statistics["min"]),
                    "SAM": compute_sam_torch(hsi_reconstructed, input_hsi)
                }
            else:
                metrics = compute_metrics_torch(targets, output, upsampling_ratio=self.scale, max_value=self.val_dataset_statistics["max"], min_value=self.val_dataset_statistics["min"])
            loss_dict.update(metrics)
        elif not self.training and targets is None:
            if self.val_dataset_statistics is None:
                raise RuntimeError("Validation dataset statistics weren't computed.")

        return loss, loss_dict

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
