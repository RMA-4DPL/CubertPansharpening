import math
import enum
from inspect import isfunction
from functools import partial
from pathlib import Path
from collections import OrderedDict, defaultdict
from typing import override

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import grad
from tqdm import tqdm

from cubert_pansharp.models import SuperResolutionModel
from cubert_pansharp.models.metrics import compute_psnr_torch, compute_sam_torch, compute_ssim_torch


class Para(nn.Module):
    def __init__(self, ks, B):
        super(Para, self).__init__()
        self.kernel = nn.Parameter(torch.ones((ks*ks), dtype=torch.float32))
        self.R = nn.Parameter(torch.ones((B), dtype=torch.float32))
        self.ks = ks

    def forward(self,):
        return F.softmax(self.kernel, dim=0).reshape(self.ks,self.ks),  F.softmax(self.R, dim=0)
    
class estKR(nn.Module):
    def __init__(self, ms, pan, ks):
        super(estKR, self).__init__()
        # load data

        self.pan = pan
        self.ms = ms
        _,C,_,_ = self.ms.shape

        self.ks = ks
        self.C = C

    def start_est(self, scale_factor = 1/4, ite=15000):
        scale = int(1/scale_factor)
        device = self.pan.device
        para = Para(self.ks, self.C).to(device)

        para.train()
        optimizer = torch.optim.SGD(para.parameters(), lr=500)
        with torch.enable_grad():
            for ii in range(ite):
                kernel, R = para()

                kernel = kernel.unsqueeze(0).unsqueeze(0)
                R = R.unsqueeze(0).unsqueeze(0).unsqueeze(-1)
                
                pd = int((self.ks - 1)/2) 
                blurpan = F.conv2d(self.pan, kernel, None, (1, 1), (pd, pd), groups=1)
                blurpan = blurpan[:, :, ::scale , :: scale]

                pms = torch.matmul(self.ms.permute(0,2,3,1), R).permute(0,3,1,2)

                optimizer.zero_grad()
                loss = F.mse_loss(blurpan, pms)
                loss.backward()
                optimizer.step()
            
            if ii%500 == 0:
                print(f"Iter: [{ii+1:4d}] -- Loss: {loss.item():.3e}")
        
        print(f"Iter: [{ii+1:4d}] -- Loss: {loss.item():.3e}")
        R = R.detach().cpu()
        print(R.sum())
        kernel = kernel.detach().cpu().squeeze(0).squeeze(0)
        return kernel, R

def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d

class PositionalEncoding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, noise_level):
        count = self.dim // 2
        step = torch.arange(count, dtype=noise_level.dtype,
                            device=noise_level.device) / count
        encoding = noise_level.unsqueeze(
            1) * torch.exp(-math.log(1e4) * step.unsqueeze(0))
        encoding = torch.cat(
            [torch.sin(encoding), torch.cos(encoding)], dim=-1)
        return encoding


class FeatureWiseAffine(nn.Module):
    def __init__(self, in_channels, out_channels, use_affine_level=False):
        super(FeatureWiseAffine, self).__init__()
        self.use_affine_level = use_affine_level
        self.noise_func = nn.Sequential(
            nn.Linear(in_channels, out_channels*(1+self.use_affine_level))
        )

    def forward(self, x, noise_embed):
        batch = x.shape[0]
        if self.use_affine_level:
            gamma, beta = self.noise_func(noise_embed).view(
                batch, -1, 1, 1).chunk(2, dim=1)
            x = (1 + gamma) * x + beta
        else:
            x = x + self.noise_func(noise_embed).view(batch, -1, 1, 1)
        return x


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class Upsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x):
        return self.conv(self.up(x))


class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)


# building block modules


class Block(nn.Module):
    def __init__(self, dim, dim_out, groups=32, dropout=0):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(groups, dim),
            Swish(),
            nn.Dropout(dropout) if dropout != 0 else nn.Identity(),
            nn.Conv2d(dim, dim_out, 3, padding=1)
        )

    def forward(self, x):
        return self.block(x)


class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, noise_level_emb_dim=None, dropout=0, use_affine_level=False, norm_groups=32):
        super().__init__()
        self.noise_func = FeatureWiseAffine(
            noise_level_emb_dim, dim_out, use_affine_level)

        self.block1 = Block(dim, dim_out, groups=norm_groups)
        self.block2 = Block(dim_out, dim_out, groups=norm_groups, dropout=dropout)
        self.res_conv = nn.Conv2d(
            dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb):
        b, c, h, w = x.shape
        h = self.block1(x)
        h = self.noise_func(h, time_emb)
        h = self.block2(h)
        return h + self.res_conv(x)


class SelfAttention(nn.Module):
    def __init__(self, in_channel, n_head=1, norm_groups=32):
        super().__init__()

        self.n_head = n_head

        self.norm = nn.GroupNorm(norm_groups, in_channel)
        self.qkv = nn.Conv2d(in_channel, in_channel * 3, 1, bias=False)
        self.out = nn.Conv2d(in_channel, in_channel, 1)

    def forward(self, input):
        batch, channel, height, width = input.shape
        n_head = self.n_head
        head_dim = channel // n_head

        norm = self.norm(input)
        qkv = self.qkv(norm).view(batch, n_head, head_dim * 3, height, width)
        query, key, value = qkv.chunk(3, dim=2)  # bhdyx

        attn = torch.einsum(
            "bnchw, bncyx -> bnhwyx", query, key
        ).contiguous() / math.sqrt(channel)
        attn = attn.view(batch, n_head, height, width, -1)
        attn = torch.softmax(attn, -1)
        attn = attn.view(batch, n_head, height, width, height, width)

        out = torch.einsum("bnhwyx, bncyx -> bnchw", attn, value).contiguous()
        out = self.out(out.view(batch, channel, height, width))

        return out + input


class ResnetBlocWithAttn(nn.Module):
    def __init__(self, dim, dim_out, *, noise_level_emb_dim=None, norm_groups=32, dropout=0, with_attn=False):
        super().__init__()
        self.with_attn = with_attn
        self.res_block = ResnetBlock(
            dim, dim_out, noise_level_emb_dim, norm_groups=norm_groups, dropout=dropout)
        if with_attn:
            self.attn = SelfAttention(dim_out, norm_groups=norm_groups)

    def forward(self, x, time_emb):
        x = self.res_block(x, time_emb)
        if(self.with_attn):
            x = self.attn(x)
        return x

def Reverse(lst):
    return [ele for ele in reversed(lst)]

class UNet(nn.Module):
    def __init__(
        self,
        in_channel=6,
        out_channel=3,
        inner_channel=32,
        norm_groups=32,
        channel_mults=(1, 2, 4, 8, 8),
        attn_res=(8),
        res_blocks=3,
        dropout=0,
        with_noise_level_emb=True,
        image_size=128
    ):
        super().__init__()

        if with_noise_level_emb:
            noise_level_channel = inner_channel
            self.noise_level_mlp = nn.Sequential(
                PositionalEncoding(inner_channel),
                nn.Linear(inner_channel, inner_channel * 4),
                Swish(),
                nn.Linear(inner_channel * 4, inner_channel)
            )
        else:
            noise_level_channel = None
            self.noise_level_mlp = None

        num_mults = len(channel_mults)
        pre_channel = inner_channel
        feat_channels = [pre_channel]
        now_res = image_size

        self.init_conv      = nn.Conv2d(in_channels=in_channel, out_channels=inner_channel, kernel_size=3, padding=1)
        downs = []
        for ind in range(num_mults):
            is_last = (ind == num_mults - 1)
            use_attn = (now_res in attn_res)
            channel_mult = inner_channel * channel_mults[ind]
            for _ in range(0, res_blocks):
                downs.append(ResnetBlocWithAttn(
                    pre_channel, channel_mult, noise_level_emb_dim=noise_level_channel, norm_groups=norm_groups, dropout=dropout, with_attn=use_attn))
                feat_channels.append(channel_mult)
                pre_channel = channel_mult
            if not is_last:
                downs.append(Downsample(pre_channel))
                feat_channels.append(pre_channel)
                now_res = now_res//2
        self.downs = nn.ModuleList(downs)

        self.mid = nn.ModuleList([
            ResnetBlocWithAttn(pre_channel, pre_channel, noise_level_emb_dim=noise_level_channel, norm_groups=norm_groups,
                               dropout=dropout, with_attn=True),
            ResnetBlocWithAttn(pre_channel, pre_channel, noise_level_emb_dim=noise_level_channel, norm_groups=norm_groups,
                               dropout=dropout, with_attn=False)
        ])

        ups = []
        for ind in reversed(range(num_mults)):
            is_last = (ind < 1)
            use_attn = (now_res in attn_res)
            channel_mult = inner_channel * channel_mults[ind]
            for _ in range(0, res_blocks+1):
                ups.append(ResnetBlocWithAttn(
                    pre_channel+feat_channels.pop(), channel_mult, noise_level_emb_dim=noise_level_channel, norm_groups=norm_groups,
                        dropout=dropout, with_attn=use_attn))
                pre_channel = channel_mult
            if not is_last:
                ups.append(Upsample(pre_channel))
                now_res = now_res*2

        self.ups = nn.ModuleList(ups)

        self.final_conv = Block(pre_channel, default(out_channel, in_channel), groups=norm_groups)

    def forward(self, x, time, feat_need=False):
        t = self.noise_level_mlp(time) if exists(
            self.noise_level_mlp) else None

        # First downsampling layer
        x  = self.init_conv(x)

        # Diffusion encoder
        feats = [x]
        for layer in self.downs:
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(x, t)
            else:
                x = layer(x)
            feats.append(x)
        
        if feat_need:
            fe = feats.copy()

        # Passing through middle layer
        for layer in self.mid:
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(x, t)
            else:
                x = layer(x)

        # Saving decoder features for CD Head
        if feat_need:
            fd = []

        # Diffiusion decoder
        for layer in self.ups:
            if isinstance(layer, ResnetBlocWithAttn):
                skip = feats.pop()
                if skip.shape[2:] != x.shape[2:]:
                    skip = F.interpolate(skip, size=x.shape[2:], mode="nearest")
                x = layer(torch.cat((x, skip), dim=1), t)
                if feat_need:
                    fd.append(x)
            else:
                x = layer(x)

        # Final Diffusion layer
        x = self.final_conv(x)

        # Output encoder and decoder features if feat_need
        if feat_need:
            return fe, Reverse(fd)
        else:
            return x


def _warmup_beta(linear_start, linear_end, n_timestep, warmup_frac):
    betas = linear_end * np.ones(n_timestep, dtype=np.float64)
    warmup_time = int(n_timestep * warmup_frac)
    betas[:warmup_time] = np.linspace(
        linear_start, linear_end, warmup_time, dtype=np.float64)
    return betas

def make_beta_schedule(schedule, n_timestep, linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3):
    if schedule == 'quad':
        betas = np.linspace(linear_start ** 0.5, linear_end ** 0.5,
                            n_timestep, dtype=np.float64) ** 2
    elif schedule == 'linear':
        betas = np.linspace(linear_start, linear_end,
                            n_timestep, dtype=np.float64)
    elif schedule == 'warmup10':
        betas = _warmup_beta(linear_start, linear_end,
                             n_timestep, 0.1)
    elif schedule == 'warmup50':
        betas = _warmup_beta(linear_start, linear_end,
                             n_timestep, 0.5)
    elif schedule == 'const':
        betas = linear_end * np.ones(n_timestep, dtype=np.float64)
    elif schedule == 'jsd':  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1. / np.linspace(n_timestep,
                                 1, n_timestep, dtype=np.float64)
    elif schedule == "cosine":
        timesteps = (
            torch.arange(n_timestep + 1, dtype=torch.float64) /
            n_timestep + cosine_s
        )
        alphas = timesteps / (1 + cosine_s) * math.pi / 2
        alphas = torch.cos(alphas).pow(2)
        alphas = alphas / alphas[0]
        betas = 1 - alphas[1:] / alphas[:-1]
        betas = betas.clamp(max=0.999)
    elif schedule == "exp":
        k = 10
        alphas_cumprod = np.exp(-k * np.arange(n_timestep+1)/n_timestep)
        alphas_cumprod = np.flip(1-alphas_cumprod)
        alphas_cumprod = (alphas_cumprod - alphas_cumprod.min())/(alphas_cumprod.max() - alphas_cumprod.min())*(1-1e-3)+1e-3
        alphas = alphas_cumprod[1:]/alphas_cumprod[:-1]
        betas = 1-alphas
    else:
        raise NotImplementedError(schedule)
    return betas

def get_named_beta_schedule(schedule_name, num_diffusion_timesteps):
    """
    Get a pre-defined beta schedule for the given name.

    The beta schedule library consists of beta schedules which remain similar
    in the limit of num_diffusion_timesteps.
    Beta schedules may be added, but should not be removed or changed once
    they are committed to maintain backwards compatibility.
    """
    if schedule_name == "linear":
        # Linear schedule from Ho et al, extended to work for any number of
        # diffusion steps.
        scale = 1000 / num_diffusion_timesteps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        return np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )
    elif schedule_name == "cosine":
        return betas_for_alpha_bar(
            num_diffusion_timesteps,
            lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2,
        )
    else:
        raise NotImplementedError(f"unknown beta schedule: {schedule_name}")


def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    """
    Create a beta schedule that discretizes the given alpha_t_bar function,
    which defines the cumulative product of (1-beta) over time from t = [0,1].

    :param num_diffusion_timesteps: the number of betas to produce.
    :param alpha_bar: a lambda that takes an argument t from 0 to 1 and
                      produces the cumulative product of (1-beta) up to that
                      part of the diffusion process.
    :param max_beta: the maximum beta to use; use values lower than 1 to
                     prevent singularities.
    """
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)


class ModelMeanType(enum.Enum):
    """
    Which type of output the model predicts.
    """

    PREVIOUS_X = enum.auto()  # the model predicts x_{t-1}
    START_X = enum.auto()  # the model predicts x_0
    EPSILON = enum.auto()  # the model predicts epsilon


class ModelVarType(enum.Enum):
    """
    What is used as the model's output variance.

    The LEARNED_RANGE option has been added to allow the model to predict
    values between FIXED_SMALL and FIXED_LARGE, making its job easier.
    """

    LEARNED = enum.auto()
    FIXED_SMALL = enum.auto()
    FIXED_LARGE = enum.auto()
    LEARNED_RANGE = enum.auto()


class LossType(enum.Enum):
    MSE = enum.auto()  # use raw MSE loss (and KL when learning variances)
    RESCALED_MSE = (
        enum.auto()
    )  # use raw MSE loss (with RESCALED_KL when learning variances)
    KL = enum.auto()  # use the variational lower-bound
    RESCALED_KL = enum.auto()  # like KL, but rescale to estimate the full VLB

    def is_vb(self):
        return self == LossType.KL or self == LossType.RESCALED_KL

class Param(torch.nn.Module):
    def __init__(self, data):
        super(Param, self).__init__()
        self.E = nn.Parameter(data=data)
    
    def forward(self,):
        return self.E

class Sgdopt(torch.nn.Module): 
    def __init__(self, init):
        super(Sgdopt, self).__init__()
        self.X = torch.nn.parameter.Parameter(init)

    def forward(self,):
        return self.X
    
class GaussianDiffusion:
    """
    Utilities for training and sampling diffusion models.

    Ported directly from here, and then adapted over time to further experimentation.
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/diffusion_utils_2.py#L42

    :param betas: a 1-D numpy array of betas for each diffusion timestep,
                  starting at T and going to 1.
    :param model_mean_type: a ModelMeanType determining what the model outputs.
    :param model_var_type: a ModelVarType determining how variance is output.
    """

    def __init__(
        self,
        *,
        betas,
        accsteps
    ):

        # Use float64 for accuracy.
        betas = np.array(betas, dtype=np.float64)
        self.betas = betas

        assert len(betas.shape) == 1, "betas must be 1-D"
        assert (betas > 0).all() and (betas <= 1).all()

        self.num_timesteps = int(betas.shape[0])

        alphas = 1.0 - betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0)

        # accelerate
        assert self.num_timesteps%accsteps == 0
        self.alphas_cumprod = self.alphas_cumprod[::int(self.num_timesteps/accsteps)]
        assert len(self.alphas_cumprod) == accsteps
        self.num_timesteps = accsteps
        alphas = np.append(self.alphas_cumprod[0], self.alphas_cumprod[1:]/self.alphas_cumprod[:-1])
        betas = 1.0 - alphas
        
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1]) 
        self.alphas_cumprod_next = np.append(self.alphas_cumprod[1:], 0.0)
        self.sqrt_alphas_cumprod_prev = np.sqrt(np.append(1., self.alphas_cumprod)) # 比timesteps多了一位
        self.sqrt_one_minus_alphas_cumprod_prev = np.sqrt(1.0 - self.alphas_cumprod_prev) 
        assert self.alphas_cumprod_prev.shape == (self.num_timesteps,)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = np.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (    # DDPM原文第(7)式这个tilde(beta)
            betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        # easy beta
        # self.posterior_variance = (
        #     betas
        # )
        
        # log calculation clipped because the posterior variance is 0 at the
        # beginning of the diffusion chain.
        self.posterior_log_variance_clipped = np.log(
            np.append(self.posterior_variance[1], self.posterior_variance[1:])
        )
        self.posterior_mean_coef1 = (
            betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev)
            * np.sqrt(alphas)
            / (1.0 - self.alphas_cumprod)
        )

    def q_mean_variance(self, x_start, t):
        mean = (
            _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
        )
        variance = _extract_into_tensor(1.0 - self.alphas_cumprod, t, x_start.shape)
        log_variance = _extract_into_tensor(
            self.log_one_minus_alphas_cumprod, t, x_start.shape
        )
        return mean, variance, log_variance

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        assert noise.shape == x_start.shape
        return (
            _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + _extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
            * noise
        )

    def q_posterior_mean_variance(self, x_start, x_t, t):
        assert x_start.shape == x_t.shape
        posterior_mean = (
            _extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + _extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = _extract_into_tensor(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = _extract_into_tensor(
            self.posterior_log_variance_clipped, t, x_t.shape
        )
        assert (
            posterior_mean.shape[0]
            == posterior_variance.shape[0]
            == posterior_log_variance_clipped.shape[0]
            == x_start.shape[0]
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(
        self, model, x, t, clip_denoised=True, denoised_fn=None
    ):
        B = x.shape[0]
        noise_level = torch.FloatTensor([self.sqrt_alphas_cumprod_prev[int(t.item())+1]]).repeat(B, 1).to(x.device)   
   
        Ch,ms = x.shape[1],x.shape[-1] 

        model_output = []
        for b in range(Ch//3):
            out = model(x[:,b*3:b*3+3,:,:], noise_level)
            dh = out.shape[2] - ms
            dw = out.shape[3] - ms
            start_h = dh // 2
            start_w = dw // 2
            model_output.append(out[:,:,start_h:start_h+ms, start_w:start_w+ms])
        if Ch%3 != 0:
            out = model(x[:,-3:,:,:], noise_level)[:, -(Ch%3):, :,:]
            dh = out.shape[2] - ms
            dw = out.shape[3] - ms
            start_h = dh // 2
            start_w = dw // 2
            model_output.append(out[:,:,start_h:start_h+ms, start_w:start_w+ms])

        model_output = torch.cat(model_output, dim=1)

        # model_output = model(x, noise_level) 

        def process_xstart(x):
            if denoised_fn is not None:
                x = denoised_fn(x)
            if clip_denoised:
                return x.clamp(-1, 1)
            return x
        
        pred_xstart = process_xstart(   
                self._predict_xstart_from_eps(x_t=x, t=t, eps=model_output)
                )
        model_mean, _, posterior_log_variance = self.q_posterior_mean_variance(
                x_start=pred_xstart, x_t=x, t=t
            )

        return {
            "mean": model_mean,
            "log_variance": posterior_log_variance,
            "pred_xstart": pred_xstart,
        }

    def _predict_xstart_from_eps(self, x_t, t, eps):
        assert x_t.shape == eps.shape
        return (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * eps
        )

    def _predict_xstart_from_xprev(self, x_t, t, xprev):
        assert x_t.shape == xprev.shape
        return (  # (xprev - coef2*x_t) / coef1
            _extract_into_tensor(1.0 / self.posterior_mean_coef1, t, x_t.shape) * xprev
            - _extract_into_tensor(
                self.posterior_mean_coef2 / self.posterior_mean_coef1, t, x_t.shape
            )
            * x_t
        )

    def _predict_eps_from_xstart(self, x_t, t, pred_xstart):
        return (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - pred_xstart
        ) / _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)

    def sample_loop(
        self,
        model,
        shape,
        Rr, 
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        model_condition=None,
        param=None,
        save_root=None,
        sample_method= None,
        res = None,
    ):
        finalX = None
        finalE = None
        

        for (sample, E, add_res) in self.sample_loop_progressive(
            model,
            shape,
            Rr,
            noise=noise,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_condition=model_condition,
            param=param,
            save_root=save_root,
            sample_method=sample_method,
            res = res
        ):
            finalX = sample
            finalE = E
            add_res = add_res
             
        return finalX["sample"], finalE, add_res

    def sample_loop_progressive(self,
        model,
        shape,
        Rr, 
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        model_condition=None,
        param=None,
        save_root=None,
        sample_method = None,
        res = None
        ):
        Bb, Cc, Hh, Ww = shape
        Rr = Rr
        
        device = next(model.parameters()).device
        assert isinstance(shape, (tuple, list))
        
        Eband = param['Band']

        if noise is not None:
            img = noise.clone()
            del noise
        else:
            img = torch.randn((Bb, Rr, Hh, Ww), device=device) # size [B, r, H, W]

        indices = list(range(self.num_timesteps))[::-1] 
        indices = tqdm(indices)
        
        LRHS = model_condition["LRHS"]
        PAN = model_condition["PAN"]

        blur = partial(F.conv2d, weight=param['kernel'], padding=int((param['k_s'] - 1)/2), groups=Cc) 
        down = lambda x : x[:,:,::param['scale'], ::param['scale']]

        ## estimate coefficient matrix E (on cpu)
        bimg = torch.index_select(LRHS, 1, Eband).reshape(Bb, Rr, -1).cpu() # base tensor from LRHS
        # estimate coefficient matrix E by solving least square problem
        t1 = torch.matmul(bimg, bimg.transpose(1,2)) + 1e-4*torch.eye(Rr).type(bimg.dtype)
        t2 = torch.matmul(LRHS.reshape(Bb, Cc, -1).cpu(), bimg.transpose(1,2))
        E = torch.matmul(t2, torch.inverse(t1)).to(device)  

        LRHS_l = torch.matmul(E, bimg.to(device)).reshape(*LRHS.shape) # Y_l: low rank component of LRHS
        res_l = LRHS - LRHS_l # D(B(R)): downsampled blured residual part
        del bimg, t1, t2

        # Set residual part R
        if res == "opt":  # optimize ||D(B(R)) - res_l||_F^2 to get R
            print('Estimate residual by optimization!')
            SGDopt = Sgdopt(F.interpolate(res_l, [Hh, Ww], mode='bicubic')).to(device)
            optimizer = torch.optim.SGD(SGDopt.parameters(), lr=3)
            for i in range(100):
                add_res = SGDopt()
                loss = torch.sum(torch.pow(down(blur(add_res)) - res_l.to(device), 2))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            add_res = SGDopt().detach()
        elif res == "itp": # interpolate res_l to get R
            print('Estimate residual by interpolatation!')
            add_res = F.interpolate(res_l, [Hh, Ww], mode='bicubic').to(device)
        else: # R=0
            print('No residual !')
            add_res = 0

        for i in indices:
            t = torch.tensor(i * shape[0], device=device)

            # re-instantiate requires_grad for backpropagation
            img = img.requires_grad_()

            # Algorithm 1 line 2: sample A_{t-1} from p(A_{t-1}|A_t)
            if sample_method == 'ddpm':
                out = self.ddpm_sample(
                    model,
                    img,
                    t,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn
                )
        
            baseA = (out["pred_xstart"] +1)/2  # base tensor A = \hat{A}_0 (img ranges in [-1,1]. here we move out["pred_xstart"] back to range [0,1])

            xhat_1 = torch.matmul(E, baseA.reshape(Bb, Rr, -1)).reshape(*shape) + add_res  # \hat{X}_0 = Ax_3 E + R

            xhat_2 = blur(xhat_1) 
            xhat_3 = down(xhat_2) # D(B(\hat{X}))
            norm1 = torch.norm(LRHS - xhat_3) # ||Y - D(B(Ax_3 E + R))||

            xhat_4 = torch.matmul((xhat_1).permute(0,2,3,1), param["PH"]).permute(0,3,1,2) # \hat{X}_3 r
            norm2 = torch.norm(PAN - xhat_4) # ||P - \hat{X}_3 r||

            # Algorithm 1 line 4
            likelihood = norm1 + (param['eta2']/param['eta1'])*norm2
            norm_gradX = grad(outputs=likelihood, inputs=img)[0] 

            # Algorithm 1 line 5
            out["sample"] = out["sample"] - param['eta1']*norm_gradX # 
            
            del norm_gradX, baseA
            
            yield out, E, add_res
            img = out["sample"]
            # Clears out small amount of gpu memory. If not used, memory usage will accumulate and OOM will occur.
            img.detach_()

    def ddpm_sample(
        self,
        model,
        x,
        t,
        clip_denoised=True,
        denoised_fn=None,
    ):
        out = self.p_mean_variance(
            model,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
        )
        noise = torch.randn_like(x)
        nonzero_param = (
            (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        )  # no noise when t == 0

        sample = out["mean"] + nonzero_param * torch.exp(0.5 * out["log_variance"]) * noise 
        return {"sample": sample, "pred_xstart": out["pred_xstart"]}
            

def _extract_into_tensor(arr, timesteps, broadcast_shape):
    """
    Extract values from a 1-D numpy array for a batch of indices.

    :param arr: the 1-D numpy array.
    :param timesteps: a tensor of indices into the array to extract.
    :param broadcast_shape: a larger shape of K dimensions with the batch
                            dimension equal to the length of timesteps.
    :return: a tensor of shape [batch_size, 1, ...] where the shape has K dims.
    """
    res = torch.from_numpy(arr).to(device=timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)

# Generator
def define_G(model_opt):
    if ('norm_groups' not in model_opt) or model_opt['norm_groups'] is None:
        model_opt['norm_groups']=32
    model = UNet(
        in_channel=model_opt['in_channel'],
        out_channel=model_opt['out_channel'],
        norm_groups=model_opt['norm_groups'],
        inner_channel=model_opt['inner_channel'],
        channel_mults=model_opt['channel_multiplier'],
        attn_res=model_opt['attn_res'],
        res_blocks=model_opt['res_blocks'],
        dropout=model_opt['dropout'],
        image_size=model_opt["image_size"]
    )
    return model


def create_gaussian_diffusion(
    *,
    beta_schedule="linear",
    beta_linear_start=1e-6,
    beta_linear_end = 1e-2,
    steps=1000,
    accsteps=1000,
):
    betas = make_beta_schedule(
            schedule=beta_schedule,
            n_timestep=steps,
            linear_start=beta_linear_start,
            linear_end=beta_linear_end
            )

    return GaussianDiffusion(
        betas=betas,
        accsteps=accsteps
    )


def create_model_and_diffusion_RS(opt):
    model = define_G(opt['model'])
    opt2 = opt['diffusion']
    diffusion = create_gaussian_diffusion(
        beta_schedule= opt2['beta_schedule'],
        beta_linear_start= opt2['beta_linear_start'],
        beta_linear_end = opt2['beta_linear_end'],
        steps=opt2['diffusion_steps'],
        accsteps=opt2['acc_steps']
    )
    return model, diffusion


class PLRDiff(SuperResolutionModel):

    def __init__(
        self,
        hsi_bands: int,
        hsi_height: int,
        hsi_width: int,
        msi_bands: int,
        diffusion_model_path: Path,
        rank: int = 3,
        diffusion_steps: int = 2000,
        acc_steps: int = 400,
        dropout: float = 0.2,
        seed: int = 0,
        scale: int = 2,
        psf_kernel_size: int = 11,
    ):
        super(PLRDiff, self).__init__()

        self.hsi_bands = hsi_bands
        self.hsi_height = hsi_height
        self.hsi_width = hsi_width
        self.msi_bands = msi_bands
        self.rank = rank
        self.diffusion_steps = diffusion_steps
        self.acc_steps = acc_steps
        self.dropout = dropout
        self.seed = seed
        self.scale = scale
        self.sample_method = "ddpm"
        self.save_root = None
        self._val_dataset_statistics = None
        self.k_s = psf_kernel_size
        self.diffusion_model_path = diffusion_model_path

        self.psf_kernel = None
        self.srf_kernel = None

        self.model, self.diffusion = create_model_and_diffusion_RS(
            {
                "model": {
                    "in_channel": rank,
                    "out_channel": rank,
                    "inner_channel": 128,
                    "channel_multiplier": [1, 2, 4, 8, 8],
                    "attn_res": [16],
                    "res_blocks": 2,
                    "dropout": dropout,
                    "image_size": hsi_height
                },
                "diffusion": {
                    "beta_schedule": "exp",
                    "beta_linear_start": 1e-6,
                    "beta_linear_end": 1e-2,
                    "diffusion_steps": diffusion_steps,
                    "acc_steps": acc_steps
                }
            }
        )

        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

        self._load_model(diffusion_model_path)


    def _load_model(self, model_path: Path):
        cks = torch.load(model_path)
        new_cks = OrderedDict()
        for k, v in cks.items():
            newkey = k[11:] if k.startswith('denoise_fn.') else k
            new_cks[newkey] = v
            
        self.model.load_state_dict(new_cks, strict=False)

        # Freezes the model parameters and sets it to evaluation mode 
        for param in self.model.parameters():
            param.requires_grad=False
        self.model.eval()

    def set_save_path(self, save_path: Path):
        self.save_root = save_path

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


    def forward(self, hsi: torch.Tensor, msi: torch.Tensor) -> torch.Tensor:
        if self.save_root is None:
            raise ValueError("Model path is not set. Please set the model path before calling forward.")

        # We select bands at given intervals
        intervals = int((self.hsi_bands + 1) / (self.rank + 1))
        selected_bands = [(t + 1) * intervals - 1 for t in range(self.rank)]

        # We estimate the PSF and SRF
        est_kr = estKR(hsi, msi, ks=self.k_s).to(hsi.device)
        kernel, PH = est_kr.start_est(scale_factor=1/self.scale)

        kernel = kernel.repeat(self.hsi_bands, 1, 1, 1).to(hsi.device)
        PH = PH.to(hsi.device)

        self.psf_kernel = kernel
        self.srf_kernel = PH

        param = {
            "scale": self.scale,
            "eta1": 2.0,
            "eta2": 2.0,
            "k_s": self.k_s,  # Kernel size
            "Band": torch.Tensor(selected_bands).type(torch.int).to(hsi.device),
            "kernel": kernel,
            "PH": PH
        }

        model_condition = {
            "LRHS": hsi,
            "PAN": msi
        }

        sample, E, add_res = self.diffusion.sample_loop(
            self.model,
            (1, self.hsi_bands, self.hsi_height * self.scale, self.hsi_width * self.scale),
            Rr=self.rank,
            noise=None,
            model_condition=model_condition,
            param=param,
            save_root=self.save_root,
            sample_method=self.sample_method,
            res="itp",
        )

        # From [-1, 1] to [0, 1]
        sample = (sample + 1) / 2

        hr_hsi = torch.matmul(E, sample.reshape(1, self.rank, -1)).reshape(1, self.hsi_bands, self.hsi_height * self.scale, self.hsi_width * self.scale) + add_res

        return hr_hsi


    def train_epoch(self, optimizer: torch.optim.Optimizer, dataloader: torch.utils.data.DataLoader, epoch: int = 0) -> dict[str, float]:
        return {"Loss": 0.0}
    
    def loss(self, lr_hsi: torch.Tensor, hr_msi: torch.Tensor, hr_hsi: torch.Tensor) -> dict[str, torch.Tensor]:
        loss_dict = {}

        if not self.training:
            if self._val_dataset_statistics is None:
                raise ValueError("Validation dataset statistics have not been computed. Please compute the statistics before calling loss in evaluation mode.")
            
            obtained_pan = torch.matmul((hr_hsi).permute(0,2,3,1), self.srf_kernel).permute(0,3,1,2)

            blur = partial(F.conv2d, weight=self.psf_kernel, padding=int((self.k_s - 1)/2), groups=self.hsi_bands) 
            down = lambda x : x[:,:,::self.scale,::self.scale]

            obtained_hsi = down(blur(hr_hsi))

            metrics = {
                "PSNR(PAN)": compute_psnr_torch(obtained_pan, hr_msi, max_value=self._val_dataset_statistics["max"], min_value=self._val_dataset_statistics["min"]),
                "PSNR(HSI)": compute_psnr_torch(obtained_hsi, lr_hsi, max_value=self._val_dataset_statistics["max"], min_value=self._val_dataset_statistics["min"]),
                "SSIM": compute_ssim_torch(obtained_pan, hr_msi, max_value=self._val_dataset_statistics["max"], min_value=self._val_dataset_statistics["min"]),
                "SAM": compute_sam_torch(obtained_hsi, lr_hsi)
            }
            loss_dict.update(metrics)
        
        return 0.0, loss_dict
    
    
    def validate(self, dataloader: torch.utils.data.DataLoader, epoch: int = 0) -> dict[str, float]:
        self.eval()

        self._compute_val_statistics(dataloader)

        epoch_stats = defaultdict(float)

        with torch.no_grad():
            for batch in tqdm(dataloader, total=len(dataloader), desc=f"Validating on epoch {epoch + 1}"):
                lr_hsi = batch['lr_hsi'].to(self._device)
                hr_msi = batch['hr_msi'].to(self._device)

                hr_hsi = self(lr_hsi, hr_msi)

                _, loss_dict = self.loss(lr_hsi, hr_msi, hr_hsi)

                for key, val in loss_dict.items():
                    epoch_stats[f"Val/{key}"] += val.item()

        for key, val in epoch_stats.items():
            epoch_stats[key] = val / len(dataloader)

        return epoch_stats["Val/Loss"], epoch_stats


    @override
    def inference(self, hsi: torch.Tensor, msi: torch.Tensor) -> torch.Tensor:
        self.eval()

        hsi = hsi.to(self._device)
        msi = msi.to(self._device)

        hr_hsi = self.forward(hsi, msi)

        return hr_hsi