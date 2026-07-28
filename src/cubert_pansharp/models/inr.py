from pathlib import Path
from collections import defaultdict
import math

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


class SpectralAttention(nn.Module):
    """Channel/Spectral-wise Attention mechanism (Restormer / SWT Block)"""
    def __init__(self, channels):
        super().__init__()
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=False)
        self.qkv_dw = nn.Conv2d(channels * 3, channels * 3, kernel_size=3, padding=1, groups=channels * 3, bias=False)
        self.project_out = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.temperature = nn.Parameter(torch.ones(1, 1, 1))

    def forward(self, x):
        b, c, h, w = x.shape
        # Depthwise conv + projection for Q, K, V
        qkv = self.qkv_dw(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        
        # Flatten spatial dimensions to perform spectral/channel self-attention
        q = q.view(b, c, h * w)
        k = k.view(b, c, h * w)
        v = v.view(b, c, h * w)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        # Transposed Attention across Channels: (B, C, HW) x (B, HW, C) -> (B, C, C)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = F.softmax(attn, dim=-1)

        out = (attn @ v).view(b, c, h, w)
        return self.project_out(out)


class GatedFeedForward(nn.Module):
    """Gated Dconv Feed-Forward Network (GDFN)"""
    def __init__(self, channels, expansion_factor=2.66):
        super().__init__()
        hidden_channels = int(channels * expansion_factor)
        self.project_in = nn.Conv2d(channels, hidden_channels * 2, kernel_size=1, bias=False)
        self.dwconv = nn.Conv2d(hidden_channels * 2, hidden_channels * 2, kernel_size=3, padding=1, groups=hidden_channels * 2, bias=False)
        self.project_out = nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=False)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        out = F.gelu(x1) * x2  # Gating mechanism
        return self.project_out(out)


class SWTBlock(nn.Module):
    """Spectral-Wise Transformer (SWT) Block"""
    def __init__(self, channels):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels) # Applied over channel dim
        self.attn = SpectralAttention(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = GatedFeedForward(channels)

    def forward(self, x):
        # Permute for LayerNorm over channel dimension
        x = x + self.attn(self.norm1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
        x = x + self.ffn(self.norm2(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
        return x


class BaseEncoder(nn.Module):
    """
    Base Encoder ($E^B$) in MossFuse
    Extracts base features using 4 stacked SWT blocks.
    """
    def __init__(self, in_channels, embed_dim=64, num_blocks=4):
        super().__init__()
        # Initial projection to feature dimension
        self.in_proj = nn.Conv2d(in_channels, embed_dim, kernel_size=3, padding=1)
        
        # 4 Spectral-Wise Transformer blocks as specified in MossFuse
        self.blocks = nn.Sequential(*[SWTBlock(embed_dim) for _ in range(num_blocks)])

    def forward(self, x):
        x = self.in_proj(x)
        features = self.blocks(x)
        return features
    
class ModalityComplementaryBackbone(nn.Module):

    def __init__(self, hsi_bands=164, msi_bands=1, embed_dim=64, num_blocks=4):
        super().__init__()

        # Separate encoders for HSI and MSI
        self.hsi_encoder = BaseEncoder(hsi_bands, embed_dim, num_blocks)
        self.msi_encoder = BaseEncoder(msi_bands, embed_dim, num_blocks)

        self.hsi_complementary_encoder = BaseEncoder(embed_dim, embed_dim, num_blocks)
        self.msi_complementary_encoder = BaseEncoder(embed_dim, embed_dim, num_blocks)
        self.shared_encoder = BaseEncoder(embed_dim, embed_dim, num_blocks)

        # We skip the self supervised constraint, for now

        self.modality_aggregation = LinearJointAttention(embed_dim=2 * embed_dim, num_heads=4)
        self.refinement = nn.Sequential(
            nn.Conv2d(2 * embed_dim, embed_dim, kernel_size=3, padding=1),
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
        # 1. Extract base features from both modalities
        hsi_base_feats = self.hsi_encoder(lr_hsi_up)
        msi_base_feats = self.msi_encoder(hr_msi)

        # 2. Extract complementary features for each modality
        comp_hsi_feats = self.hsi_complementary_encoder(hsi_base_feats)
        comp_msi_feats = self.msi_complementary_encoder(msi_base_feats)

        # 3. Extract shared features from the complementary representations
        shared_feats_hsi = self.shared_encoder(comp_hsi_feats)
        shared_feats_msi = self.shared_encoder(comp_msi_feats)

        shared_feats = shared_feats_hsi + shared_feats_msi  # Combine shared features from both modalities

        # 4. Aggregate the modalities using joint attention
        fused_feats = self.modality_aggregation(torch.cat([hsi_base_feats, shared_feats], dim=1), torch.cat([msi_base_feats, shared_feats], dim=1))

        # 5. Refine the fused features using CBAM blocks
        out_features = self.refinement(fused_feats)

        return out_features, comp_hsi_feats, comp_msi_feats, shared_feats_hsi, shared_feats_msi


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
        # 1. Project both modalities into the shared embedding dimension space
        hsi_features = self.hsi_embed(lr_hsi_up)  # (B, embed_dim, H_tgt, W_tgt)
        msi_features = self.msi_embed(hr_msi)    # (B, embed_dim, H_tgt, W_tgt)
        
        # 2. Fuse the modalities via cross-attention (MSI provides spatial/structural context)
        fused_features = self.cross_attention(hsi_features, msi_features)
        
        # Residual connection to preserve the underlying spectral features
        fused_features = fused_features + hsi_features
        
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


class EdgeConditionedSirenLayer(nn.Module):
    """
    A SIREN layer where the sine wave frequency multiplier omega_0 
    is dynamically modulated by the high-res structural guidance map.
    """
    def __init__(self, in_features, out_features, is_first=False, base_omega=30.0):
        super().__init__()
        self.base_omega = base_omega
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features)
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.linear.in_features, 1 / self.linear.in_features)
            else:
                bounds = math.sqrt(6 / self.linear.in_features) / self.base_omega
                self.linear.weight.uniform_(-bounds, bounds)
            if self.linear.bias is not None:
                self.linear.bias.zero_()

    def forward(self, x, local_frequency_map):
        """
        Args:
            x: (B, H, W, in_features)
            local_frequency_map: (B, H, W, 1) -> Values around 1.0 for edges, lower for flat areas
        """
        # Dynamic frequency modulation prevents high-frequency hallucinations in flat zones
        omega = self.base_omega * local_frequency_map
        return torch.sin(omega * self.linear(x))


class UnsupervisedSirenDecoder(nn.Module):
    """
    Modulated SIREN decoder built specifically to maintain spatial consistency
    under indirect, unsupervised supervision loop environments.
    """
    def __init__(self, coord_dim=2, embed_dim=128, hidden_dim=256, num_endmembers=16, base_omega=30.0):
        super().__init__()
        # Pass scale information (cell_size) into the input to force scale-invariance
        in_features = coord_dim + embed_dim + 2 
        
        self.layer1 = EdgeConditionedSirenLayer(in_features, hidden_dim, is_first=True, base_omega=base_omega)
        self.layer2 = EdgeConditionedSirenLayer(hidden_dim, hidden_dim, is_first=False, base_omega=base_omega)
        self.final_layer = nn.Linear(hidden_dim, num_endmembers)

        self.init_weights()

    def init_weights(self):
        nn.init.zeros_(self.final_layer.weight)
        nn.init.zeros_(self.final_layer.bias)

    def forward(self, coords_offset, cell_size, spatial_features, edge_density):
        # Concatenate coordinate positions, feature representations, and scale-factors 
        # Broad-casting cell size directly assists multi-scale generalization
        B, H, W, _ = coords_offset.shape
        cell_size_map = cell_size.expand(B, H, W, -1)
        
        x = torch.cat([coords_offset, cell_size_map, spatial_features], dim=-1)
        
        # Sequentially evaluate features alongside dynamic frequency steering maps
        h1 = self.layer1(x, edge_density)
        h2 = self.layer2(h1, edge_density)
        
        abundances = self.final_layer(h2)
        return F.softmax(abundances, dim=-1)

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

        # self.backbone = ModalityComplementaryBackbone(
        #     hsi_bands=hsi_bands,
        #     msi_bands=msi_bands,
        #     embed_dim=embed_dim,
        #     num_blocks=num_blocks,
        # )

        # self.edge_estimator = nn.Sequential(
        #     nn.Conv2d(msi_bands, 32, kernel_size=3, padding=1),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(32, 1, kernel_size=3, padding=1),
        #     nn.Sigmoid()
        # )
        
        # 3. LTE & Implicit Decoder
        self.lte = RandomFourierFeatures(in_features=2, mapping_features=coord_dim, scale=base_omega)

        self.decoder = MultiBandAbundanceDecoder(coord_dim, embed_dim, hidden_dim=256, num_endmembers=num_endmembers)
        # self.decoder = UnsupervisedSirenDecoder(2, embed_dim, hidden_dim=256, num_endmembers=num_endmembers, base_omega=base_omega)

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
        # feat_map, hsi_comp_feats, msi_comp_feats, shared_feats_hsi, shared_feats_msi = self.backbone(lr_hsi_up, hr_msi)
        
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
        
        # return predicted_hsi, hsi_comp_feats, msi_comp_feats, shared_feats_hsi, shared_feats_msi # + TF.gaussian_blur(lr_hsi_up, kernel_size=[3, 3], sigma=[0.5, 0.5])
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

            # output, comp_hsi_feats, comp_msi_feats, shared_feats_hsi, shared_feats_msi = self(input_hsi, input_msi)
            output = self(input_hsi, input_msi)

            loss, loss_dict = self.loss(
                output,
                target,
                epoch=epoch,
                input_hsi=input_hsi,
                input_msi=input_msi,
                # comp_hsi_feats=comp_hsi_feats,
                # comp_msi_feats=comp_msi_feats,
                # shared_feats_hsi=shared_feats_hsi,
                # shared_feats_msi=shared_feats_msi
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

                # output, comp_hsi_feats, comp_msi_feats, shared_feats_hsi, shared_feats_msi = self(input_hsi, input_msi)
                output = self(input_hsi, input_msi)

                _, loss_dict = self.loss(
                    output,
                    target,
                    epoch=epoch,
                    input_hsi=input_hsi,
                    input_msi=input_msi,
                    # comp_hsi_feats=comp_hsi_feats,
                    # comp_msi_feats=comp_msi_feats,
                    # shared_feats_hsi=shared_feats_hsi,
                    # shared_feats_msi=shared_feats_msi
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

        # comp_hsi_feats = kwargs.get("comp_hsi_feats", None)
        # comp_msi_feats = kwargs.get("comp_msi_feats", None)
        # shared_feats_hsi = kwargs.get("shared_feats_hsi", None)
        # shared_feats_msi = kwargs.get("shared_feats_msi", None)

        # subspace_clustering = cal_decomp_loss(
        #     shared_feats_msi,
        #     comp_msi_feats,
        #     shared_feats_hsi,
        #     comp_hsi_feats
        # )

        loss = l1_loss + (0.1 * sam_loss) # + (0.1 * subspace_clustering)

        # Additional metrics can be added here (e.g., PSNR, SAM, etc.)
        loss_dict = {
            "Loss": loss.item(),
            "L1": l1_loss.item(),
            "SAM": sam_loss.item(),
            # "Subspace clustering": subspace_clustering.item()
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

        # comp_hsi_feats = kwargs.get("comp_hsi_feats", None)
        # comp_msi_feats = kwargs.get("comp_msi_feats", None)
        # shared_feats_hsi = kwargs.get("shared_feats_hsi", None)
        # shared_feats_msi = kwargs.get("shared_feats_msi", None)

        # subspace_clustering = cal_decomp_loss(
        #     shared_feats_msi,
        #     comp_msi_feats,
        #     shared_feats_hsi,
        #     comp_hsi_feats
        # )

        loss_hsi = F.l1_loss(hsi_reconstructed, input_hsi)
        loss_sam = compute_sam_torch(hsi_reconstructed, input_hsi)
        loss_msi = F.l1_loss(msi_reconstructed, input_msi)

        # loss = loss_hsi + loss_msi + (0.1 * loss_sam) + (0.1 * subspace_clustering)
        loss = loss_hsi + loss_msi + (0.1 * loss_sam)
        
        # If targets are provided, compute supervised loss
        loss_dict.update({
            "Loss": loss.item(),
            "Loss HSI": loss_hsi.item(),
            "Loss MSI": loss_msi.item(),
            "SAM": loss_sam.item(),
            # "Subspace clustering": subspace_clustering.item(),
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
                    "PSNR(HSI)": compute_psnr_torch(hsi_reconstructed, input_hsi, upsampling_ratio=self.upsample_steps ** 2, max_value=self.val_dataset_statistics["max"], min_value=self.val_dataset_statistics["min"]),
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

if __name__ == "__main__":
    # Example input: Batch=2, Channels=31 (e.g. HSI or MSI), 64x64 spatial
    dummy_input = torch.randn(2, 31, 64, 64)
    encoder = BaseEncoder(in_channels=31, embed_dim=64, num_blocks=4)
    out_features = encoder(dummy_input)
    
    print("Input shape:   ", dummy_input.shape)
    print("Base Features: ", out_features.shape)  # Should be [2, 64, 64, 64]
