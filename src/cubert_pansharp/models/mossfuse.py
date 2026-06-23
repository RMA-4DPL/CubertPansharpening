# Source code from: https://github.com/dusongcheng/MossFuse/

import numbers
from collections import defaultdict
from pathlib import Path
from typing import override

from einops import rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from timm.models.layers import DropPath, to_2tuple
from tqdm import tqdm

from cubert_pansharp.models import SuperResolutionModel
from cubert_pansharp.models.degradation import AnisotropicPSFKernel, SRFModel
from cubert_pansharp.models.metrics import compute_metrics_torch, compute_psnr_torch, compute_sam_torch, compute_ssim_torch


##########################################################################
## Layer Norm
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


def cal_cos_loss(l1, l2):
    l1 = l1.view(-1)
    l2 = l2.view(-1)
    similarity = F.cosine_similarity(l1, l2, dim=-1)
    return similarity


def cal_decomp_loss(RGB_spatial_spectral, RGB_spatial, HSI_spatial_spectral, HSI_spectral):
    positive = torch.exp(cal_cos_loss(RGB_spatial_spectral, HSI_spatial_spectral))
    negative = torch.exp(cal_cos_loss(RGB_spatial_spectral, RGB_spatial)) + torch.exp(cal_cos_loss(HSI_spatial_spectral, HSI_spectral)) + torch.exp(cal_cos_loss(RGB_spatial, HSI_spectral))
    decomp_loss = -torch.log(positive/(positive+negative))
    return decomp_loss


def cc(a, b):
    """
    Standard Cosine Similarity Loss helper (used for 'cc_unsim' in your code)
    """
    if a.dim() > 2:
        a = a.view(a.size(0), -1)
        b = b.view(b.size(0), -1)
    return (1 - F.cosine_similarity(a, b, dim=1)).mean()


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias

class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)

##########################################################################
## Gated-Dconv Feed-Forward Network (GDFN)
class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim*ffn_expansion_factor)

        self.project_in = nn.Conv2d(
            dim, hidden_features*2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3,
                                stride=1, padding=1, groups=hidden_features*2, bias=bias)

        self.project_out = nn.Conv2d(
            hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


##########################################################################
## Multi-DConv Head Transposed Self-Attention (MDTA)
class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                        head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out

class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))

        return x


##########################################################################
## Overlapped image patch embedding with 3x3 Conv
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()

        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3,
                              stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)
        return x


class Spatial_Attention(nn.Module):
    def __init__(self, dim=32, expansion_factor=2):
        super(Spatial_Attention, self).__init__()
        self.spatial_atten = nn.Sequential(
            nn.Conv2d(dim, dim//8, kernel_size=1, stride=1, padding=0, bias=False),
            nn.ReLU(inplace = True),
            nn.Conv2d(dim//8, dim//8, kernel_size=1, stride=1, padding=0, bias=False),
            nn.ReLU(inplace = True),
            nn.Conv2d(dim//8, 1, kernel_size=1, stride=1, padding=0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        x_att = self.spatial_atten(x)
        return x_att


class Spectral_Attention(nn.Module):
    def __init__(self, dim=32, expansion_factor=2):
        super(Spectral_Attention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.spectral_atten = nn.Sequential(
            nn.Linear(dim, dim//8, bias=False),
            nn.GELU(),
            nn.Linear(dim//8, dim//8, bias=False),
            nn.GELU(),
            nn.Linear(dim//8, dim, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.spectral_atten(y).view(b, c, 1, 1)
        return y.expand_as(x)


class Cross_Spatial_Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Cross_Spatial_Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.Spatial_Att = Spatial_Attention(dim)
        self.Spectral_Att = Spectral_Attention(dim)
        self.DWConv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)

    def forward(self, x, y):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        spatial_att = self.Spatial_Att(y)
        q = q*spatial_att

        q = rearrange(q, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                        head=self.num_heads, h=h, w=w)
        out_spectral_att = self.Spectral_Att(out)

        y = self.DWConv(y)*out_spectral_att

        out = self.project_out(out+y)
        return out


class Cross_Spectral_Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Cross_Spectral_Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.Spatial_Att = Spatial_Attention(dim)
        self.Spectral_Att = Spectral_Attention(dim)
        self.DWConv = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=bias)

    def forward(self, x, y):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        spectral_att = self.Spectral_Att(y)
        q = q*spectral_att

        q = rearrange(q, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)',
                      head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                        head=self.num_heads, h=h, w=w)
        out_spatial_att = self.Spatial_Att(out)

        y = self.DWConv(y)*out_spatial_att

        out = self.project_out(out+y)
        return out


class Spatial_Aware_Aggregation(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(Spatial_Aware_Aggregation, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Cross_Spatial_Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x, y):
        x = x + self.attn(self.norm1(x), y)
        x = x + self.ffn(self.norm2(x))
        return x


class Spectral_Aware_Aggregation(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(Spectral_Aware_Aggregation, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Cross_Spectral_Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x, y):
        x = x + self.attn(self.norm1(x), y)
        x = x + self.ffn(self.norm2(x))
        return x


def kernel_generator(Q,
                     kernel_size: int,
                     scale_factor: int,
                     shift='center'):
    """
    modified version of https://github.com/zsyOAOA/BSRDM
    """
    mask = torch.tensor([[1.0, 0.0],
                         [1.0, 1.0]], dtype=torch.float32).to(Q.device)
    M = Q * mask
    INV_SIGMA = torch.mm(M.t(), M)

    # Set expectation position (shifting kernel for aligned image)
    if shift.lower() == 'left':
        MU = kernel_size // 2 - 0.5 * (scale_factor - 1)
    elif shift.lower() == 'center':
        MU = kernel_size // 2
    elif shift.lower() == 'right':
        MU = kernel_size // 2 + 0.5 * (scale_factor - 1)

    # Create meshgrid for Gaussian
    X, Y = torch.meshgrid(torch.arange(kernel_size), torch.arange(kernel_size))
    Z = torch.stack((X, Y), dim=2).unsqueeze(3).to(Q.device)  # k x k x 2 x 1

    # Calcualte Gaussian for every pixel of the kernel
    ZZ = Z - MU
    ZZ = ZZ.type(torch.float32)
    ZZ_t = ZZ.permute(0, 1, 3, 2)  # k x k x 1 x 2
    raw_kernel = torch.exp(-0.5 * torch.squeeze(ZZ_t.matmul(INV_SIGMA).matmul(ZZ)))

    # Normalize the kernel and return
    kernel = raw_kernel / torch.sum(raw_kernel)  # k x k

    return kernel.unsqueeze(0).unsqueeze(0)

class GaussianKernel(nn.Module):
    def __init__(self, kernel_size, scale_factor):
        super(GaussianKernel, self).__init__()
        self.kernel_size = kernel_size
        self.scale_factor = scale_factor

        self.KernelParam = nn.Parameter(5 * torch.eye(2, 2))

    def re_init(self):
        self.KernelParam = nn.Parameter(5 * torch.eye(2, 2))

    def forward(self, Z):
        """
        :param Z: [batchsize, bands, block_height, block_width]
        :return:
        """
        _,c,_,_ = Z.shape
        self.KernelAdaption = kernel_generator(self.KernelParam, self.kernel_size, self.scale_factor, shift='center')
        X_r = F.conv2d(Z, self.KernelAdaption.repeat(c, 1, 1, 1), groups=c)
        X_r = X_r[:, :, 0::self.scale_factor, 0::self.scale_factor]

        return X_r, self.KernelAdaption[0,0,:,:]

class BlurDown(object):
    def __init__(self, ratio):
        self.ratio = ratio
        #self.shift_h = shift_h
        #self.shift_w = shift_w
        #self.stride = stride

    def __call__(self, input_tensor, psf):
        if psf.dim() == 2:
            psf = psf.unsqueeze(0).unsqueeze(0)
        psf = psf.repeat(input_tensor.shape[1], 1, 1, 1) #8X1X8X8
        output_tensor = F.conv2d(input_tensor, psf, None, (self.ratio, self.ratio),  groups=input_tensor.shape[1]) #ratio为步长 None代表bias为0，padding默认为无
        return output_tensor

class SRF_Down(object):
    def __init__(self):
        pass
    def __call__(self, input_tensor, srf):
        if srf.dim() == 2:
            srf = srf.unsqueeze(2).unsqueeze(3)
        output_tensor = F.conv2d(input_tensor, srf, None)
        return output_tensor

class BlindNet(nn.Module):
    def __init__(self, hs_bands=31, ms_bands=3, ker_size=7, ratio=8):
        super().__init__()
        self.hs_bands = hs_bands
        self.ms_bands = ms_bands
        self.ker_size = ker_size #8
        self.ratio = ratio #8
        
        #psf = torch.rand([1, 1, self.ker_size, self.ker_size]) #0-1均匀分布
        # psf = torch.ones([1, 1, self.ker_size, self.ker_size]) * (1.0 / (self.ker_size ** 2))
        # self.psf = nn.Parameter(psf)
        
        #srf = torch.rand([self.ms_bands, self.hs_bands, 1, 1]) #0-1均匀分布
        # srf = torch.ones([self.ms_bands, self.hs_bands, 1, 1]) * (1.0 / self.hs_bands) 
        srf = torch.ones([self.ms_bands, self.hs_bands, 1, 1])
        self.srf = nn.Parameter(srf)
        self.blur_down = GaussianKernel(ker_size, ratio)

    def forward(self, lr_hsi, hr_msi):
        
        srf_div = torch.sum(self.srf, dim=1, keepdim=True) # 8 x 1x 1 x 1
        srf_div = torch.div(1.0, srf_div)     #8 x 1x 1 x 1
        srf_div = torch.transpose(srf_div, 0, 1)

        lr_msi_fhsi = F.conv2d(lr_hsi, self.srf, None) #(1,8,30, 30)
        lr_msi_fhsi = torch.mul(lr_msi_fhsi, srf_div)
        lr_msi_fhsi = torch.clamp(lr_msi_fhsi, 0.0, 1.0)
        lr_msi_fmsi, psf = self.blur_down(hr_msi)
        lr_msi_fmsi = torch.clamp(lr_msi_fmsi, 0.0, 1.0)
        return_srf = torch.div(self.srf, torch.sum(self.srf, dim=1, keepdim=True))[:,:,0,0]
        return_psf = psf

        return lr_msi_fhsi, lr_msi_fmsi, return_srf, return_psf

class GRNwithNHWC(nn.Module):
    """ GRN (Global Response Normalization) layer
    Originally proposed in ConvNeXt V2 (https://arxiv.org/abs/2301.00808)
    This implementation is more efficient than the original (https://github.com/facebookresearch/ConvNeXt-V2)
    We assume the inputs to this layer are (N, H, W, C)
    """
    def __init__(self, dim, use_bias=True):
        super().__init__()
        self.use_bias = use_bias
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        if self.use_bias:
            self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x):
        Gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        Nx = Gx / (Gx.mean(dim=-1, keepdim=True) + 1e-6)
        if self.use_bias:
            return (self.gamma * Nx + 1) * x + self.beta
        else:
            return (self.gamma * Nx + 1) * x


class NCHWtoNHWC(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x.permute(0, 2, 3, 1)


class NHWCtoNCHW(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x.permute(0, 3, 1, 2)

#================== This function decides which conv implementation (the native or iGEMM) to use
#   Note that iGEMM large-kernel conv impl will be used if
#       -   you attempt to do so (attempt_to_use_large_impl=True), and
#       -   it has been installed (follow https://github.com/AILab-CVC/UniRepLKNet), and
#       -   the conv layer is depth-wise, stride = 1, non-dilated, kernel_size > 5, and padding == kernel_size // 2
def get_conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias,
               attempt_use_lk_impl=True):
    kernel_size = to_2tuple(kernel_size)
    if padding is None:
        padding = (kernel_size[0] // 2, kernel_size[1] // 2)
    else:
        padding = to_2tuple(padding)
    need_large_impl = kernel_size[0] == kernel_size[1] and kernel_size[0] > 5 and padding == (kernel_size[0] // 2, kernel_size[1] // 2)

    if attempt_use_lk_impl and need_large_impl:
        print('---------------- trying to import iGEMM implementation for large-kernel conv')
        try:
            from depthwise_conv2d_implicit_gemm import DepthWiseConv2dImplicitGEMM
            print('---------------- found iGEMM implementation ')
        except:
            DepthWiseConv2dImplicitGEMM = None
            print('---------------- found no iGEMM. use original conv. follow https://github.com/AILab-CVC/UniRepLKNet to install it.')
        if DepthWiseConv2dImplicitGEMM is not None and need_large_impl and in_channels == out_channels \
                and out_channels == groups and stride == 1 and dilation == 1:
            print(f'===== iGEMM Efficient Conv Impl, channels {in_channels}, kernel size {kernel_size} =====')
            return DepthWiseConv2dImplicitGEMM(in_channels, kernel_size, bias=bias)
    return nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride,
                     padding=padding, dilation=dilation, groups=groups, bias=bias)


def get_bn(dim, use_sync_bn=False):
    if use_sync_bn:
        return nn.SyncBatchNorm(dim)
    else:
        return nn.BatchNorm2d(dim)

class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation Block proposed in SENet (https://arxiv.org/abs/1709.01507)
    We assume the inputs to this layer are (N, C, H, W)
    """
    def __init__(self, input_channels, internal_neurons):
        super(SEBlock, self).__init__()
        self.down = nn.Conv2d(in_channels=input_channels, out_channels=internal_neurons,
                              kernel_size=1, stride=1, bias=True)
        self.up = nn.Conv2d(in_channels=internal_neurons, out_channels=input_channels,
                            kernel_size=1, stride=1, bias=True)
        self.input_channels = input_channels
        self.nonlinear = nn.ReLU(inplace=True)

    def forward(self, inputs):
        x = F.adaptive_avg_pool2d(inputs, output_size=(1, 1))
        x = self.down(x)
        x = self.nonlinear(x)
        x = self.up(x)
        x = F.sigmoid(x)
        return inputs * x.view(-1, self.input_channels, 1, 1)

def fuse_bn(conv, bn):
    conv_bias = 0 if conv.bias is None else conv.bias
    std = (bn.running_var + bn.eps).sqrt()
    return conv.weight * (bn.weight / std).reshape(-1, 1, 1, 1), bn.bias + (conv_bias - bn.running_mean) * bn.weight / std

def convert_dilated_to_nondilated(kernel, dilate_rate):
    identity_kernel = torch.ones((1, 1, 1, 1)).to(kernel.device)
    if kernel.size(1) == 1:
        #   This is a DW kernel
        dilated = F.conv_transpose2d(kernel, identity_kernel, stride=dilate_rate)
        return dilated
    else:
        #   This is a dense or group-wise (but not DW) kernel
        slices = []
        for i in range(kernel.size(1)):
            dilated = F.conv_transpose2d(kernel[:,i:i+1,:,:], identity_kernel, stride=dilate_rate)
            slices.append(dilated)
        return torch.cat(slices, dim=1)

def merge_dilated_into_large_kernel(large_kernel, dilated_kernel, dilated_r):
    large_k = large_kernel.size(2)
    dilated_k = dilated_kernel.size(2)
    equivalent_kernel_size = dilated_r * (dilated_k - 1) + 1
    equivalent_kernel = convert_dilated_to_nondilated(dilated_kernel, dilated_r)
    rows_to_pad = large_k // 2 - equivalent_kernel_size // 2
    merged_kernel = large_kernel + F.pad(equivalent_kernel, [rows_to_pad] * 4)
    return merged_kernel


class DilatedReparamBlock(nn.Module):
    """
    Dilated Reparam Block proposed in UniRepLKNet (https://github.com/AILab-CVC/UniRepLKNet)
    We assume the inputs to this block are (N, C, H, W)
    """
    def __init__(self, channels, kernel_size, deploy, use_sync_bn=False, attempt_use_lk_impl=True):
        super().__init__()
        self.lk_origin = get_conv2d(channels, channels, kernel_size, stride=1,
                                    padding=kernel_size//2, dilation=1, groups=channels, bias=deploy,
                                    attempt_use_lk_impl=attempt_use_lk_impl)
        self.attempt_use_lk_impl = attempt_use_lk_impl

        #   Default settings. We did not tune them carefully. Different settings may work better.
        if kernel_size == 17:
            self.kernel_sizes = [5, 9, 3, 3, 3]
            self.dilates = [1, 2, 4, 5, 7]
        elif kernel_size == 15:
            self.kernel_sizes = [5, 7, 3, 3, 3]
            self.dilates = [1, 2, 3, 5, 7]
        elif kernel_size == 13:
            self.kernel_sizes = [5, 7, 3, 3, 3]
            self.dilates = [1, 2, 3, 4, 5]
        elif kernel_size == 11:
            self.kernel_sizes = [5, 5, 3, 3, 3]
            self.dilates = [1, 2, 3, 4, 5]
        elif kernel_size == 9:
            self.kernel_sizes = [5, 5, 3, 3]
            self.dilates = [1, 2, 3, 4]
        elif kernel_size == 7:
            self.kernel_sizes = [5, 3, 3]
            self.dilates = [1, 2, 3]
        elif kernel_size == 5:
            self.kernel_sizes = [3, 3]
            self.dilates = [1, 2]
        else:
            raise ValueError('Dilated Reparam Block requires kernel_size >= 5')

        if not deploy:
            self.origin_bn = get_bn(channels, use_sync_bn)
            for k, r in zip(self.kernel_sizes, self.dilates):
                self.__setattr__('dil_conv_k{}_{}'.format(k, r),
                                 nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=k, stride=1,
                                           padding=(r * (k - 1) + 1) // 2, dilation=r, groups=channels,
                                           bias=False))
                self.__setattr__('dil_bn_k{}_{}'.format(k, r), get_bn(channels, use_sync_bn=use_sync_bn))

    def forward(self, x):
        if not hasattr(self, 'origin_bn'):      # deploy mode
            return self.lk_origin(x)
        out = self.origin_bn(self.lk_origin(x))
        for k, r in zip(self.kernel_sizes, self.dilates):
            conv = self.__getattr__('dil_conv_k{}_{}'.format(k, r))
            bn = self.__getattr__('dil_bn_k{}_{}'.format(k, r))
            out = out + bn(conv(x))
        return out

    def merge_dilated_branches(self):
        if hasattr(self, 'origin_bn'):
            origin_k, origin_b = fuse_bn(self.lk_origin, self.origin_bn)
            for k, r in zip(self.kernel_sizes, self.dilates):
                conv = self.__getattr__('dil_conv_k{}_{}'.format(k, r))
                bn = self.__getattr__('dil_bn_k{}_{}'.format(k, r))
                branch_k, branch_b = fuse_bn(conv, bn)
                origin_k = merge_dilated_into_large_kernel(origin_k, branch_k, r)
                origin_b += branch_b
            merged_conv = get_conv2d(origin_k.size(0), origin_k.size(0), origin_k.size(2), stride=1,
                                    padding=origin_k.size(2)//2, dilation=1, groups=origin_k.size(0), bias=True,
                                    attempt_use_lk_impl=self.attempt_use_lk_impl)
            merged_conv.weight.data = origin_k
            merged_conv.bias.data = origin_b
            self.lk_origin = merged_conv
            self.__delattr__('origin_bn')
            for k, r in zip(self.kernel_sizes, self.dilates):
                self.__delattr__('dil_conv_k{}_{}'.format(k, r))
                self.__delattr__('dil_bn_k{}_{}'.format(k, r))


class UniRepLKNetBlock(nn.Module):

    def __init__(self,
                 dim,
                 kernel_size,
                 drop_path=0.,
                 layer_scale_init_value=1e-6,
                 deploy=False,
                 attempt_use_lk_impl=True,
                 with_cp=False,
                 use_sync_bn=False,
                 ffn_factor=4):
        super().__init__()
        self.with_cp = with_cp
        if deploy:
            print('------------------------------- Note: deploy mode')
        if self.with_cp:
            print('****** note with_cp = True, reduce memory consumption but may slow down training ******')

        if kernel_size == 0:
            self.dwconv = nn.Identity()
        elif kernel_size >= 7:
            self.dwconv = DilatedReparamBlock(dim, kernel_size, deploy=deploy,
                                              use_sync_bn=use_sync_bn,
                                              attempt_use_lk_impl=attempt_use_lk_impl)

        else:
            assert kernel_size in [3, 5]
            self.dwconv = get_conv2d(dim, dim, kernel_size=kernel_size, stride=1, padding=kernel_size // 2,
                                     dilation=1, groups=dim, bias=deploy,
                                     attempt_use_lk_impl=attempt_use_lk_impl)

        if deploy or kernel_size == 0:
            self.norm = nn.Identity()
        else:
            self.norm = get_bn(dim, use_sync_bn=use_sync_bn)

        self.se = SEBlock(dim, dim // 4)

        ffn_dim = int(ffn_factor * dim)
        self.pwconv1 = nn.Sequential(
            NCHWtoNHWC(),
            nn.Linear(dim, ffn_dim))
        self.act = nn.Sequential(
            nn.GELU(),
            GRNwithNHWC(ffn_dim, use_bias=not deploy))
        if deploy:
            self.pwconv2 = nn.Sequential(
                nn.Linear(ffn_dim, dim),
                NHWCtoNCHW())
        else:
            self.pwconv2 = nn.Sequential(
                nn.Linear(ffn_dim, dim, bias=False),
                NHWCtoNCHW(),
                get_bn(dim, use_sync_bn=use_sync_bn))

        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim),
                                  requires_grad=True) if (not deploy) and layer_scale_init_value is not None \
                                                         and layer_scale_init_value > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def compute_residual(self, x):
        y = self.se(self.norm(self.dwconv(x)))
        y = self.pwconv2(self.act(self.pwconv1(y)))
        if self.gamma is not None:
            y = self.gamma.view(1, -1, 1, 1) * y
        return self.drop_path(y)

    def forward(self, inputs):

        def _f(x):
            return x + self.compute_residual(x)

        if self.with_cp and inputs.requires_grad:
            out = checkpoint.checkpoint(_f, inputs)
        else:
            out = _f(inputs)
        return out

    def reparameterize(self):
        if hasattr(self.dwconv, 'merge_dilated_branches'):
            self.dwconv.merge_dilated_branches()
        if hasattr(self.norm, 'running_var'):
            std = (self.norm.running_var + self.norm.eps).sqrt()
            if hasattr(self.dwconv, 'lk_origin'):
                self.dwconv.lk_origin.weight.data *= (self.norm.weight / std).view(-1, 1, 1, 1)
                self.dwconv.lk_origin.bias.data = self.norm.bias + (
                            self.dwconv.lk_origin.bias - self.norm.running_mean) * self.norm.weight / std
            else:
                conv = nn.Conv2d(self.dwconv.in_channels, self.dwconv.out_channels, self.dwconv.kernel_size,
                                 padding=self.dwconv.padding, groups=self.dwconv.groups, bias=True)
                conv.weight.data = self.dwconv.weight * (self.norm.weight / std).view(-1, 1, 1, 1)
                conv.bias.data = self.norm.bias - self.norm.running_mean * self.norm.weight / std
                self.dwconv = conv
            self.norm = nn.Identity()
        if self.gamma is not None:
            final_scale = self.gamma.data
            self.gamma = None
        else:
            final_scale = 1
        if self.act[1].use_bias and len(self.pwconv2) == 3:
            grn_bias = self.act[1].beta.data
            self.act[1].__delattr__('beta')
            self.act[1].use_bias = False
            linear = self.pwconv2[0]
            grn_bias_projected_bias = (linear.weight.data @ grn_bias.view(-1, 1)).squeeze()
            bn = self.pwconv2[2]
            std = (bn.running_var + bn.eps).sqrt()
            new_linear = nn.Linear(linear.in_features, linear.out_features, bias=True)
            new_linear.weight.data = linear.weight * (bn.weight / std * final_scale).view(-1, 1)
            linear_bias = 0 if linear.bias is None else linear.bias.data
            linear_bias += grn_bias_projected_bias
            new_linear.bias.data = (bn.bias + (linear_bias - bn.running_mean) * bn.weight / std) * final_scale
            self.pwconv2 = nn.Sequential(new_linear, self.pwconv2[1])


class Encoder_MSI(nn.Module):
    def __init__(self,
                 inp_channels=3,
                 out_channels=32,
                 dim=64,
                 num_blocks=4,
                 heads=[8, 8, 8],
                 ffn_expansion_factor=2,
                 bias=False,
                 LayerNorm_type='WithBias',
                 ):

        super(Encoder_MSI, self).__init__()

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        self.encoder_level1 = nn.Sequential(*[TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor,
                                            bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks)])
        self.baseFeature = nn.Sequential(UniRepLKNetBlock(dim=dim, kernel_size=7, attempt_use_lk_impl=False),
                                         UniRepLKNetBlock(dim=dim, kernel_size=0, attempt_use_lk_impl=False),
                                         UniRepLKNetBlock(dim=dim, kernel_size=0, attempt_use_lk_impl=False),
                                         TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
                                         )
        self.detailFeature = nn.Sequential(UniRepLKNetBlock(dim=dim, kernel_size=7, attempt_use_lk_impl=False),
                                         UniRepLKNetBlock(dim=dim, kernel_size=0, attempt_use_lk_impl=False),
                                         UniRepLKNetBlock(dim=dim, kernel_size=0, attempt_use_lk_impl=False)
                                         )
             
    def forward(self, inp_img):
        inp_enc_level1 = self.patch_embed(inp_img)
        out_enc_level1 = self.encoder_level1(inp_enc_level1)
        base_feature = self.baseFeature(out_enc_level1)
        detail_feature = self.detailFeature(out_enc_level1)
        return base_feature, detail_feature, out_enc_level1


class Encoder_HSI(nn.Module):
    def __init__(self,
                 inp_channels=31,
                 out_channels=32,
                 dim=64,
                 num_blocks=[4, 4],
                 heads=[8, 8, 8],
                 ffn_expansion_factor=2,
                 bias=False,
                 LayerNorm_type='WithBias',
                 ):

        super(Encoder_HSI, self).__init__()

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        self.encoder_level1 = nn.Sequential(*[TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor,
                                            bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks)])
        self.baseFeature = nn.Sequential(TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type),
                                         UniRepLKNetBlock(dim=dim, kernel_size=7, attempt_use_lk_impl=False),
                                         UniRepLKNetBlock(dim=dim, kernel_size=0, attempt_use_lk_impl=False),
                                         UniRepLKNetBlock(dim=dim, kernel_size=0, attempt_use_lk_impl=False)
                                         )
        self.detailFeature = TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
             
    def forward(self, inp_img):
        inp_enc_level1 = self.patch_embed(inp_img)
        out_enc_level1 = self.encoder_level1(inp_enc_level1)
        base_feature = self.baseFeature(out_enc_level1)
        detail_feature = self.detailFeature(out_enc_level1)
        return base_feature, detail_feature, out_enc_level1

class Decoder_MSI(nn.Module):
    def __init__(self,
                 inp_channels=32,
                 out_channels=3,
                 dim=64,
                 num_blocks=4,
                 heads=[8, 8, 8],
                 ffn_expansion_factor=2,
                 bias=False,
                 LayerNorm_type='WithBias',
                 ):

        super(Decoder_MSI, self).__init__()
        self.reduce_channel = nn.Conv2d(int(dim*2), int(dim), kernel_size=1, bias=bias)
        self.fuse = Spatial_Aware_Aggregation(dim=dim, num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        self.encoder_level2 = nn.Sequential(*[TransformerBlock(dim=dim, num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor,
                                            bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks-1)])
        self.output = nn.Sequential(
            nn.Conv2d(int(dim), int(dim)//2, kernel_size=3,
                      stride=1, padding=1, bias=bias),
            nn.LeakyReLU(),
            nn.Conv2d(int(dim)//2, out_channels, kernel_size=3,
                      stride=1, padding=1, bias=bias),)
        self.sigmoid = nn.Sigmoid()              
    def forward(self, base_feature, detail_feature):
        out_enc_level0 = self.fuse(base_feature, detail_feature)
        out_enc_level1 = self.encoder_level2(out_enc_level0)
        out_enc_level1 = self.output(out_enc_level1)
        return out_enc_level0, out_enc_level1


class Decoder_HSI(nn.Module):
    def __init__(self,
                 inp_channels=32,
                 out_channels=31,
                 dim=64,
                 num_blocks=[4, 4],
                 heads=[8, 8, 8],
                 ffn_expansion_factor=2,
                 bias=False,
                 LayerNorm_type='WithBias',
                 ):

        super(Decoder_HSI, self).__init__()
        self.reduce_channel = nn.Conv2d(int(dim*2), int(dim), kernel_size=1, bias=bias)
        self.fuse = Spectral_Aware_Aggregation(dim=dim, num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        self.encoder_level2 = nn.Sequential(*[TransformerBlock(dim=dim, num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor,
                                            bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks-1)])
        self.output = nn.Sequential(
            nn.Conv2d(int(dim), int(dim)//2, kernel_size=3,
                      stride=1, padding=1, bias=bias),
            nn.LeakyReLU(),
            nn.Conv2d(int(dim)//2, out_channels, kernel_size=3,
                      stride=1, padding=1, bias=bias),)
        self.sigmoid = nn.Sigmoid()              
    def forward(self, base_feature, detail_feature):
        out_enc_level0 = self.fuse(base_feature, detail_feature)
        out_enc_level1 = self.encoder_level2(out_enc_level0)
        out_enc_level1 = self.output(out_enc_level1)
        return out_enc_level0, out_enc_level1


class Decoder_LR(nn.Module):
    def __init__(self,
                 inp_channels=32,
                 out_channels=3,
                 dim=64,
                 num_blocks=[4, 4],
                 heads=[8, 8, 8],
                 ffn_expansion_factor=2,
                 bias=False,
                 LayerNorm_type='WithBias',
                 ):

        super(Decoder_LR, self).__init__()
        self.reduce_channel = nn.Conv2d(int(dim*2), int(dim), kernel_size=1, bias=bias)
        self.encoder_level2 = nn.Sequential(*[TransformerBlock(dim=dim, num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor,
                                            bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks)])
        self.output = nn.Sequential(
            nn.Conv2d(int(dim), int(dim)//2, kernel_size=3,
                      stride=1, padding=1, bias=bias),
            nn.LeakyReLU(),
            nn.Conv2d(int(dim)//2, out_channels, kernel_size=3,
                      stride=1, padding=1, bias=bias),)
        self.sigmoid = nn.Sigmoid()              
    def forward(self, base_feature, detail_feature):
        out_enc_level0 = torch.cat((base_feature, detail_feature), dim=1)
        out_enc_level0 = self.reduce_channel(out_enc_level0)
        out_enc_level1 = self.encoder_level2(out_enc_level0)
        out_enc_level1 = self.output(out_enc_level1)
        return out_enc_level1


class Decoder_HR(nn.Module):
    def __init__(self,
                 inp_channels=32,
                 out_channels=31,
                 dim=64,
                 num_blocks=[2],
                 heads=[8, 8, 8],
                 ffn_expansion_factor=2,
                 bias=False,
                 LayerNorm_type='WithBias',
                 ):

        super(Decoder_HR, self).__init__()
        self.fuse = nn.Conv2d(int(dim*2), int(dim), kernel_size=1, bias=bias)
        self.fuse1 = Spatial_Aware_Aggregation(dim=dim, num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        self.fuse2 = Spectral_Aware_Aggregation(dim=dim, num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        self.encoder_level2 = nn.Sequential(*[TransformerBlock(dim=dim, num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor,
                                            bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks)])
        self.output = nn.Sequential(
            nn.Conv2d(int(dim), int(dim)//2, kernel_size=3,
                      stride=1, padding=1, bias=bias),
            nn.LeakyReLU(),
            nn.Conv2d(int(dim)//2, out_channels, kernel_size=3,
                      stride=1, padding=1, bias=bias),)
    def forward(self, base_feature1, base_feature2, detail_feature_spatial, detail_feature_spectral):
        base_feature = self.fuse(torch.concat([base_feature1, base_feature2],1))
        out_enc_level0 = self.fuse1(base_feature, detail_feature_spatial)
        out_enc_level0 = self.fuse2(out_enc_level0, detail_feature_spectral)
        out_enc_level1 = self.encoder_level2(out_enc_level0)
        out_enc_level1 = self.output(out_enc_level1)
        return out_enc_level1



class MossFuse(SuperResolutionModel):
    def __init__(
            self,
            hsi_bands: int,
            msi_bands: int,
            dim: int = 48,
            num_blocks: int =1,
            scale: int = 2,
            srf_model_path: Path | None = None,
            psf_model_path: Path | None = None,
            psf_kernel_size: int = 7,
            freeze_srf: bool = False,
            freeze_psf: bool = False
        ):
        super(MossFuse, self).__init__()
        self.scale = scale
        self.encoder_msi = Encoder_MSI(inp_channels=msi_bands, dim=dim, num_blocks=num_blocks)   # HR-MSI Encoder
        self.encoder_hsi = Encoder_HSI(inp_channels=hsi_bands, dim=dim, num_blocks=num_blocks)   # LR-HSI Encoder
        self.decoder_msi = Decoder_MSI(out_channels=msi_bands, dim=dim, num_blocks=num_blocks)   # HR-MSI Decoder (self-supervised)
        self.decoder_hsi = Decoder_HSI(out_channels=hsi_bands, dim=dim, num_blocks=num_blocks)   # LR-HSI Encoder (self-supervised)
        if srf_model_path is not None:
            self.srf_model = SRFModel.from_weights(srf_model_path, n_bands=hsi_bands)
        else:
            self.srf_model = SRFModel(n_bands=hsi_bands)

        if psf_model_path is not None:
            self.psf_model = AnisotropicPSFKernel.from_weights(psf_model_path)
        else:
            self.psf_model = AnisotropicPSFKernel(kernel_size=psf_kernel_size)
        
        if freeze_srf:
            for param in self.srf_model.parameters():
                param.requires_grad = False
        if freeze_psf:
            for param in self.psf_model.parameters():
                param.requires_grad = False


        self.decoder_lr = Decoder_LR(out_channels=msi_bands, dim=dim, num_blocks=num_blocks)     # LR-MSI Encoder (self-supervised)
        self.decoder_hr = Decoder_HR(out_channels=hsi_bands, dim=dim, num_blocks=num_blocks)     # HR-HSI Encoder (fusion result)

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


    def loss(
        self,
        features_msi_base: torch.Tensor,
        features_msi_details: torch.Tensor,
        features_hsi_base: torch.Tensor,
        features_hsi_details: torch.Tensor,
        msi_out: torch.Tensor,
        hsi_out: torch.Tensor,
        lr_msi_fhsi: torch.Tensor,
        lr_msi_fmsi: torch.Tensor,
        lr_msi_out: torch.Tensor,
        # srf: torch.Tensor,
        # psf: torch.Tensor,
        gt_hsi: torch.Tensor | None,
        hr_hsi: torch.Tensor,
        hsi_fhsi: torch.Tensor,
        msi_fhsi: torch.Tensor,
        input_hsi: torch.Tensor,
        input_msi: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        
        loss_dict = {}
        
        # Subspace clustering loss
        loss_decomp = cal_decomp_loss(features_msi_base, features_msi_details, features_hsi_base, features_hsi_details)
        loss_dict["Subspace Clustering Loss"] = loss_decomp.item()

        # Degradation estimation loss
        loss_de = F.l1_loss(lr_msi_fhsi, lr_msi_fmsi)
        loss_dict["Degradation Estimation Loss"] = loss_de.item()

        # Modality aggregation loss
        loss_ma = F.l1_loss(hsi_fhsi, input_hsi) + F.l1_loss(msi_fhsi, input_msi)
        loss_dict["Modality Aggregation Loss"] = loss_ma.item()

        # Self-supervised constriant loss
        loss_sct_1 = \
            F.l1_loss(msi_out, input_msi) + \
            F.l1_loss(hsi_out[:,:,(self.scale//2-1)::self.scale,(self.scale//2-1)::self.scale], input_hsi)

        lr_msi_fhsi = F.interpolate(lr_msi_fhsi, scale_factor=self.scale, mode="bilinear")
        lr_msi_fmsi = F.interpolate(lr_msi_fmsi, scale_factor=self.scale, mode="bilinear")
        loss_sct_2 = F.l1_loss(lr_msi_fhsi, lr_msi_out) + F.l1_loss(lr_msi_fmsi, lr_msi_out)

        loss_dict["Self-supervised Constraint Loss"] = loss_sct_1.item() + loss_sct_2.item()

        loss = loss_ma + 0.1 * loss_decomp + loss_sct_1 + loss_sct_2 + loss_de
        loss_dict["Loss"] = loss.item()

        obtained_hsi_lr = None
        if gt_hsi is None:
            obtained_hsi_lr = self.psf_model(
                hr_hsi,
                target_size=(input_hsi.shape[2], input_hsi.shape[3])
            )
        obtained_hsi_pan = None
        if gt_hsi is None:
            obtained_hsi_pan = self.srf_model(hr_hsi)

        if not self.training:
            if self._val_dataset_statistics is None:
                raise RuntimeError("Validation dataset statistics weren't computed.")                
            if gt_hsi is None:
                metrics = {
                    "PSNR(PAN)": compute_psnr_torch(obtained_hsi_pan, input_msi, max_value=self._val_dataset_statistics["max"], min_value=self._val_dataset_statistics["min"]).item(),
                    "PSNR(HSI)": compute_psnr_torch(obtained_hsi_lr, input_hsi, max_value=self._val_dataset_statistics["max"], min_value=self._val_dataset_statistics["min"]).item(),
                    "SSIM": compute_ssim_torch(obtained_hsi_pan, input_msi, max_value=self._val_dataset_statistics["max"], min_value=self._val_dataset_statistics["min"]).item(),
                    "SAM": compute_sam_torch(obtained_hsi_lr, input_hsi).item()
                }
            else:
                metrics = compute_metrics_torch(hr_hsi, hsi_out, upsampling_ratio=self.scale, max_value=self._val_dataset_statistics["max"], min_value=self._val_dataset_statistics["min"])
            loss_dict.update(metrics)

        return loss, loss_dict


    def train_epoch(self, optimizer: torch.optim.Optimizer, dataloader: torch.utils.data.DataLoader, epoch: int = 0) -> dict:
        self.train()

        epoch_stats = defaultdict(float)

        for batch in tqdm(dataloader, total=len(dataloader), desc=f"Training on epoch {epoch + 1}"):
            input_hsi, input_msi = batch["lr_hsi"].to(self._device), batch["hr_msi"].to(self._device)
            
            if "hr_hsi" in batch:
                gt_hsi = batch["hr_hsi"].to(self._device)
            else:
                gt_hsi = None

            self.zero_grad()
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                optimizer.zero_grad()

                (
                    features_msi_base,
                    features_msi_details,
                    features_hsi_base,
                    features_hsi_details,
                    msi_reconstructed,
                    hsi_reconstructed,
                    lr_msi_fhsi,
                    lr_msi_fmsi,
                    lr_msi_out,
                    srf,
                    psf,
                    hr_hsi,
                    hsi_fhsi,
                    msi_fhsi
                ) = self(input_hsi, input_msi)

                loss, loss_dict = self.loss(
                    features_msi_base,
                    features_msi_details,
                    features_hsi_base,
                    features_hsi_details,
                    msi_reconstructed,
                    hsi_reconstructed,
                    lr_msi_fhsi,
                    lr_msi_fmsi,
                    lr_msi_out,
                    gt_hsi,
                    hr_hsi,
                    hsi_fhsi,
                    msi_fhsi,
                    input_hsi,
                    input_msi
                )

            loss.backward()
            
            for key, val in loss_dict.items():
                epoch_stats[key] += val
            
            optimizer.step()
        
        for key, val in epoch_stats.items():
            epoch_stats[key] = val / len(dataloader)
        
        return epoch_stats


    def validate(self, dataloader: torch.utils.data.DataLoader, epoch: int = 0) -> tuple[float, dict]:
        self.eval()

        self._compute_val_statistics(dataloader)

        epoch_stats = defaultdict(float)

        with torch.no_grad():
            for batch in tqdm(dataloader, total=len(dataloader), desc=f"Validating on epoch {epoch + 1}"):
                input_hsi, input_msi = batch["lr_hsi"].to(self._device), batch["hr_msi"].to(self._device)
                
                if "hr_hsi" in batch:
                    gt_hsi = batch["hr_hsi"].to(self._device)
                else:
                    gt_hsi = None

                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    (
                        features_msi_base,
                        features_msi_details,
                        features_hsi_base,
                        features_hsi_details,
                        msi_out,
                        hsi_out,
                        lr_msi_fhsi,
                        lr_msi_fmsi,
                        lr_msi_out,
                        srf,
                        psf,
                        hr_hsi,
                        hsi_fhsi,
                        msi_fhsi
                    ) = self(input_hsi, input_msi)
                    
                    _, loss_dict = self.loss(
                        features_msi_base,
                        features_msi_details,
                        features_hsi_base,
                        features_hsi_details,
                        msi_out,
                        hsi_out,
                        lr_msi_fhsi,
                        lr_msi_fmsi,
                        lr_msi_out,
                        gt_hsi,
                        hr_hsi,
                        hsi_fhsi,
                        msi_fhsi,
                        input_hsi,
                        input_msi
                    )
                for key, val in loss_dict.items():
                    epoch_stats[key] += val

        for key, val in epoch_stats.items():
            epoch_stats[key] = val / len(dataloader)

        return epoch_stats["Val/Main Loss"], epoch_stats

    def forward(self, hsi, msi):
        HSI_ = torch.nn.functional.interpolate(hsi, scale_factor=(self.scale, self.scale), mode='bilinear')
        MSI_E = self.encoder_msi(msi)
        HSI_E = self.encoder_hsi(HSI_)

        # Degradation estimation
        lr_msi_fhsi = self.srf_model(hsi)
        lr_msi_fmsi = self.psf_model(msi, target_size=hsi.shape[2:])
        srf = self.srf_model.get_srf_weights().view(1, -1, 1, 1)
        psf = self.psf_model.get_kernel()

        # Self-supervised constraint
        _, MSI_D = self.decoder_msi(MSI_E[0], MSI_E[1])
        _, HSI_D = self.decoder_hsi(HSI_E[0], HSI_E[1])
        # What is this one? LR-HSI or LR-MSI?
        LR_D = self.decoder_lr(MSI_E[0], HSI_E[0])
        
        # lr_msi_fhsi = torch.nn.functional.interpolate(lr_msi_fhsi, scale_factor=(32,32), mode='bilinear')
        # lr_msi_fmsi = torch.nn.functional.interpolate(lr_msi_fmsi, scale_factor=(32,32), mode='bilinear')
        # Modality aggregation
        HR_HSI = self.decoder_hr(MSI_E[0], HSI_E[0], MSI_E[1], HSI_E[1])

        # Obtaining the degraded versions of the inputs for self-supervised constraint
        msi_fhsi = self.srf_model(HR_HSI)
        hsi_fhsi = self.psf_model(HR_HSI, target_size=hsi.shape[2:])

        return (
            MSI_E[0],
            MSI_E[1],
            HSI_E[0],
            HSI_E[1],
            MSI_D,
            HSI_D,
            lr_msi_fhsi,
            lr_msi_fmsi,
            LR_D,
            srf,
            psf,
            HR_HSI,
            hsi_fhsi,
            msi_fhsi
        )
    
    @override
    def inference(self, hsi: torch.Tensor, msi: torch.Tensor | None = None) -> torch.Tensor:
        assert msi is not None, "MSI input is required for inference"
        
        self.eval()
        hsi = hsi.to(self._device)
        msi = msi.to(self._device)

        with torch.no_grad():
            HSI_ = torch.nn.functional.interpolate(hsi, scale_factor=(self.scale, self.scale), mode='bilinear')
            MSI_E = self.encoder_msi(msi)
            HSI_E = self.encoder_hsi(HSI_)

            # Modality aggregation
            HR_HSI = self.decoder_hr(MSI_E[0], HSI_E[0], MSI_E[1], HSI_E[1])

        return HR_HSI
