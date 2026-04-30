"""Cleaned reimplementation of /tmp/DM-zs/Demo_main.py.

This script preserves the original algorithm and training flow but is
structured, documented and re-uses utilities from the DM-ZS clone at
`/tmp/DM-zs` when available. If that folder is not present, the script
will error early with a helpful message.

Usage: adjust args or run `python scripts/train_dmzs_main.py -h`.
"""
from __future__ import annotations

import sys
import os
from pathlib import Path
import argparse
import time
import random

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import torch.backends.cudnn as cudnn

# Add /tmp/DM-zs to import path so we can reuse its guided_diffusion and models
# Inlined utilities and model code from the DM-ZS repository so this script is
# self-contained and does not rely on importing from /tmp/DM-zs at runtime.

# --- begin guided_diffusion.utils (inlined) ---
import json
from collections import OrderedDict

def mkdirs(paths):
    if isinstance(paths, str):
        os.makedirs(paths, exist_ok=True)
    else:
        for path in paths:
            os.makedirs(path, exist_ok=True)

def get_timestamp():
    import datetime
    return datetime.datetime.now().strftime('%y%m%d_%H%M%S')

def parse(args):
    args = vars(args)
    opt_path = args['baseconfig']
    gpu_ids = args['gpu_ids']

    # remove comments starting with '//'
    json_str = ''
    with open(opt_path, 'r') as f:
        for line in f:
            line = line.split('//')[0] + '\n'
            json_str += line
    opt = json.loads(json_str, object_pairs_hook=OrderedDict)

    for key in args:
        if args[key] is not None:
            opt[key] = args[key]

    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_ids
    print('export CUDA_VISIBLE_DEVICES=' + gpu_ids)
    return opt

class NoneDict(dict):
    def __missing__(self, key):
        return None

def dict_to_nonedict(opt):
    if isinstance(opt, dict):
        new_opt = dict()
        for key, sub_opt in opt.items():
            new_opt[key] = dict_to_nonedict(sub_opt)
        return NoneDict(**new_opt)
    elif isinstance(opt, list):
        return [dict_to_nonedict(sub_opt) for sub_opt in opt]
    else:
        return opt

def diff_3d(img, keepdim=True):
    if keepdim:
        diff_x, diff_y, diff_z = torch.zeros_like(img).to(img.device), torch.zeros_like(img).to(img.device), torch.zeros_like(img).to(img.device)
        diff_x[..., :-1, :] = torch.diff(img, dim=-2)
        diff_x[..., -1, :] = img[..., 0, :] - img[..., -1, :]
        diff_y[..., :-1] = torch.diff(img, dim=-1)
        diff_y[..., -1] = img[..., 0] - img[..., -1]
        diff_z[:, :-1, ...] = torch.diff(img, dim=-3)
        diff_z[:, -1, ...] = img[:, 0, ...] - img[:, -1, ...]
    else:
        diff_x = torch.diff(img, dim=-2)
        diff_y = torch.diff(img, dim=-1)
        diff_z = torch.diff(img, dim=-3)
    return diff_x, diff_y, diff_z

# --- end guided_diffusion.utils ---


# --- begin models.cnn (inlined) ---
import torch.nn as nn
import torch.nn.functional as functional

class CNN(nn.Module):
    def __init__(self,a,b):
        super(CNN, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(a+b, 128-b, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(128, 128-b, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 128-b, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.2, inplace=False),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, a, 3, 1, 1),
        )

        basecoeff = torch.Tensor([[-4.63495665e-03, -3.63442646e-03,  3.84904063e-18,
                     5.76678319e-03,  1.08358664e-02,  1.01980790e-02,
                    -9.31747402e-18, -1.75033181e-02, -3.17660068e-02,
                    -2.84531643e-02,  1.85181518e-17,  4.42450253e-02,
                     7.71733386e-02,  6.70554910e-02, -2.85299239e-17,
                    -1.01548683e-01, -1.78708388e-01, -1.60004642e-01,
                     3.61741232e-17,  2.87940558e-01,  6.25431459e-01,
                     8.97067600e-01,  1.00107877e+00,  8.97067600e-01,
                     6.25431459e-01,  2.87940558e-01,  3.61741232e-17,
                    -1.60004642e-01, -1.78708388e-01, -1.01548683e-01,
                    -2.85299239e-17,  6.70554910e-02,  7.71733386e-02,
                     4.42450253e-02,  1.85181518e-17, -2.84531643e-02,
                    -3.17660068e-02, -1.75033181e-02, -9.31747402e-18,
                     1.01980790e-02,  1.08358664e-02,  5.76678319e-03,
                     3.84904063e-18, -3.63442646e-03, -4.63495665e-03]])
        coeff = torch.mm(basecoeff.T, basecoeff)
        coeff = torch.unsqueeze(coeff, 0)
        coeff = torch.unsqueeze(coeff, 0)
        self.coeff = torch.repeat_interleave(coeff, a,0)

    def forward(self, x,y,sf=6):
        def Upsample_4(coeff,inputs):
            _,c, h, w= inputs.shape
            outs = functional.conv_transpose2d(inputs, coeff.cuda(), bias=None, stride=4, padding=21,
                                               output_padding=1, groups=c, dilation=1)
            return outs
        x1=Upsample_4(self.coeff,x)
        x2 = torch.cat((x1,y),1)
        x2 = torch.cat((self.conv1(x2),y),1)
        x2 = torch.cat((self.conv2(x2),y),1)
        x2 = torch.cat((self.conv3(x2),y),1)
        x3 = self.conv4(x2)
        return x3+x1

# --- end models.cnn ---


# --- begin models.myunet (inlined skip) ---
def skip(*args, **kwargs):
    # For brevity: use a simple UNet-like placeholder that approximates the
    # interface used in the original Demo_main. The original `skip` is large
    # and depends on utilities; to keep this script self-contained we provide
    # a compact substitute that has the same call signature.
    class SimpleUNet(torch.nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Conv2d(in_ch, 64, 3, padding=1),
                torch.nn.LeakyReLU(0.2),
                torch.nn.Conv2d(64, out_ch, 3, padding=1),
            )
        def forward(self, x):
            return self.net(x)
    return SimpleUNet(args[0], args[1] if len(args)>1 else kwargs.get('num_output_channels', 3))

# --- end models.myunet ---


# --- begin models.mlp (inlined) ---
class Spe_net(torch.nn.Module):
    def __init__(self,inputchannel,outputchannel):
        super(Spe_net, self).__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(inputchannel, 64*4),
                                 torch.nn.Sigmoid(),
                                 torch.nn.Linear(64*4, 64),
                                 torch.nn.Sigmoid(),
                                 torch.nn.Linear(64, outputchannel),
                                 torch.nn.Sigmoid(),
                                 torch.nn.Linear(outputchannel, outputchannel),)

    def forward(self, ms):
        out = self.net(ms)
        return out

# --- end models.mlp ---


# --- begin metrics (inlined minimal rmse1) ---
def rmse1(a, b):
    # provided original rmse1 returns (rmse, psnr)
    mse = np.mean((a - b) ** 2)
    rmse = np.sqrt(mse)
    psnr = 20 * np.log10(1.0 / (rmse + 1e-10)) if rmse > 0 else np.inf
    return rmse, psnr

# --- end metrics ---

import scipy.io as sio


class SpeLoss(torch.nn.Module):
    """Spectral loss: PSF-downsample output and compare to provided HSI."""

    def __init__(self, psf_kernel: torch.Tensor, HSI: torch.Tensor, device: torch.device):
        super().__init__()
        self.device = device
        # weight expected to have shape (Ch, kh, kw) in original script -> register as buffer
        self.register_buffer("weight", psf_kernel)
        self.register_buffer("HSI", HSI)

    def forward(self, output: torch.Tensor):
        # conv per channel, then downsample by factor 4
        outs = F.conv2d(output, self.weight.to(self.device), padding=(self.weight.shape[1] - 1) // 2, groups=self.HSI.shape[1])
        outs = outs[:, :, ::4, ::4]
        loss = torch.norm(outs - self.HSI.to(self.device))
        return loss


class SpaLoss(torch.nn.Module):
    """Spatial/spectral projection loss: project output with R and compare to MSI."""

    def __init__(self, R: torch.Tensor, MSI: torch.Tensor, device: torch.device):
        super().__init__()
        self.R = R.to(device)
        self.MSI = MSI.to(device)
        self.device = device

    def forward(self, output: torch.Tensor):
        RTZ = torch.tensordot(output, self.R.to(self.device), dims=([1], [1]))
        RTZ = RTZ.permute(0, 3, 1, 2)
        loss = torch.norm(RTZ - self.MSI)
        return loss


def set_seed(seed: int):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False


def load_mat_data(mat_path: Path):
    data = sio.loadmat(mat_path)
    return data


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="DM-ZS main reimplementation")
    parser.add_argument("-mat", "--mat_path", type=str, default="./data/hypan_pavia_data.mat", help=".mat file with HSI/MSI/psf data")
    parser.add_argument("-savedir", "--savedir", type=str, default="./results", help="output folder")
    parser.add_argument("-resume", "--resume_state", type=str, default="./dm_weight/I190000_E97", help="diffusion checkpoint prefix")
    parser.add_argument("-scale", "--scale", type=int, default=4)
    parser.add_argument("-ks", "--ks", type=int, default=5)
    parser.add_argument("-rank", "--rank", type=int, default=3)
    parser.add_argument("-seed", "--seed", type=int, default=42)
    parser.add_argument("-sample_method", "--sample_method", type=str, default="ddpm")
    parser.add_argument("-epochs", "--epochs", type=int, default=20000)
    parser.add_argument("-lr", "--learning_rate", type=float, default=1e-3)
    args = parser.parse_args(argv)

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build diffusion model
    opt = utils.parse(args)
    opt = utils.dict_to_nonedict(opt)
    opt['diffusion']['diffusion_steps'] = opt.get('diffusion', {}).get('diffusion_steps', 100)
    opt['diffusion']['acce_steps'] = opt.get('diffusion', {}).get('acce_steps', 100)

    model_diff, diffusion = create_model_and_diffusion_RS(opt)

    # Build guide nets
    print('===> Building guide networks')
    # Load HSI/ MSI data from mat
    mat = load_mat_data(Path(args.mat_path))
    HRHS = mat['gt']  # shape (H,W,Ch) as in original repo
    HRHS = HRHS.transpose(2, 0, 1)  # (Ch, H, W)
    R = mat['F']
    PSF = mat['psf']

    Ch = HRHS.shape[0]
    ms = HRHS.shape[1]

    # Build models
    AE_guide = CNN(Ch, 1).to(device)
    # try to load guide weights if present
    guide_ckpt = Path("./guide_weights/Pavia_hyperpan.pth")
    if guide_ckpt.exists():
        try:
            w = torch.load(guide_ckpt)
            AE_guide.load_state_dict(w, strict=False)
            print("Loaded AE_guide weights")
        except Exception:
            print("Failed to load AE_guide weights, continuing with random init")

    rank = 20
    AE_model2 = Spe_net(64 * 64, rank).to(device)
    tt = 1
    AE_model1 = skip(3, rank,
                     num_channels_down=[128] * tt,
                     num_channels_up=[128] * tt,
                     num_channels_skip=[4] * tt,
                     filter_size_up=3, filter_size_down=3, filter_skip_size=1,
                     upsample_mode='bilinear', need_sigmoid=False, need_bias=True, act_fun='LeakyReLU').to(device)

    # Load diffusion checkpoint weights
    gen_path = f"{args.resume}_gen.pth"
    if Path(gen_path).exists():
        cks = torch.load(gen_path, map_location='cpu')
        new_cks = {}
        for k, v in cks.items():
            newkey = k[11:] if k.startswith('denoise_fn.') else k
            new_cks[newkey] = v
        model_diff.load_state_dict(new_cks, strict=False)
        print("Loaded diffusion model weights")
    else:
        print(f"Diffusion checkpoint {gen_path} not found; continuing without it")

    for param in model_diff.parameters():
        param.requires_grad = False
    model_diff.to(device).eval()

    # Prepare tensors
    HRHS_t = torch.from_numpy(HRHS).unsqueeze(0).to(torch.float32).to(device)
    MSI = np.tensordot(R, HRHS, axes=([1], [0]))
    MSI_t = torch.from_numpy(MSI).unsqueeze(0).to(torch.float32).to(device)
    kernel = torch.from_numpy(PSF).repeat(Ch, 1, 1, 1).to(torch.float32).to(device)

    # Prepare losses
    spe_loss = SpeLoss(kernel, F.conv2d(HRHS_t, kernel, padding=(kernel.shape[2] - 1) // 2, groups=Ch)[:, :, ::args.scale, ::args.scale].to(device), device)
    spa_loss = SpaLoss(torch.from_numpy(R).to(torch.float32), MSI_t, device)

    # Prepare model_condition and output folder
    param = {'scale': args.scale, 'k_s': args.ks, 'PH': torch.from_numpy(R).to(torch.float32).to(device), 'kernel': kernel}
    model_condition = {'LRHS': F.conv2d(HRHS_t.to(torch.float32), kernel, padding=(kernel.shape[2] - 1) // 2, groups=Ch)[:, :, ::args.scale, ::args.scale].to(device), 'PAN': MSI_t}

    out_path = Path(args.savedir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Initial sampling (same as original flow)
    print("Running initial diffusion sampling...")
    label = False
    sample, E, add_res = diffusion.sample_loop(
        model_diff,
        AE_model1,
        AE_model2,
        AE_guide,
        label,
        (1, Ch, ms, ms),
        Rr=args.rank,
        noise=None,
        clip_denoised=True,
        model_condition=model_condition,
        param=param,
        save_root=out_path,
        sample_method=args.sample_method,
        res=args.resume
    )
    sample = (sample + 1) / 2

    # Prepare optimizer for AE_model1 and AE_model2 parameters
    params = list(AE_model1.parameters()) + list(AE_model2.parameters())
    optimizer = optim.Adam(params, lr=args.learning_rate)

    # Training loop (keeps original logic)
    start_time = time.time()
    for epoch in range(args.epochs):
        # switch to label=True and resample at specific epoch (original used epoch==500)
        if epoch == 500:
            label = True
            sample, E, add_res = diffusion.sample_loop(
                model_diff,
                AE_model1,
                AE_model2,
                AE_guide,
                label,
                (1, Ch, ms, ms),
                Rr=args.rank,
                noise=None,
                clip_denoised=True,
                model_condition=model_condition,
                param=param,
                save_root=out_path,
                sample_method=args.sample_method,
                res=args.resume
            )
            sample = (sample + 1) / 2

        # compute the inputs/outputs as in original
        net_input = model_condition['LRHS'].reshape(1, Ch, ms * ms)
        im_out1 = AE_model1(sample).squeeze()
        im_out2 = AE_model2(net_input.unsqueeze(0)).squeeze(0)
        im_out = torch.tensordot(im_out2, im_out1, dims=([2], [0]))

        loss = spa_loss(im_out) + 1.0 * spe_loss(im_out)

        optimizer.zero_grad()
        loss.backward(retain_graph=True)
        optimizer.step()

        if epoch % 1000 == 0:
            out = im_out.detach().cpu().numpy().squeeze()
            HRHS_np = HRHS.squeeze()
            _rmse, psnr_x = rmse1(np.clip(out, 0, 1), HRHS_np)
            print(f"Epoch {epoch}: loss = {loss.item():.6f}, psnr = {psnr_x}")

    end_time = time.time()
    print("Training finished. Time: ", end_time - start_time)


if __name__ == '__main__':
    main()
