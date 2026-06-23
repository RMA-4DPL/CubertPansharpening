"""Code from the publication: Toward Stable, Interpretable, and Lightweight Hyperspectral Super-resolution"""
from collections import defaultdict
from typing import Any, List, Tuple, override
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from cubert_pansharp.models import SuperResolutionModel
from cubert_pansharp.models.degradation import GaussianSRFModel, AnisotropicPSFKernel, SRFModel
from cubert_pansharp.models.metrics import compute_psnr_torch, compute_ssim_torch, compute_sam_torch, compute_metrics_torch

def sequential(*args: Any):
    if len(args) == 1:
        # no sequential is needed
        return args[0]

    modules = []
    for module in args:
        if isinstance(module, nn.Sequential):
            for submodule in module.children():
                modules.append(submodule)
        elif isinstance(module, nn.Module):
            modules.append(module)

    return nn.Sequential(*modules)

def cal_padding(length_in, length_out, kernel_size, stride, dilation, is_transpose=False, is_change=True):
    if not is_transpose:
        length_padded = (length_out - 1) * stride + dilation * (kernel_size - 1) + 1
        padding = length_padded - length_in

        padding_1 = padding // 2
        padding_2 = padding - padding_1
    else:
        if 0 != ((length_out - 1 - dilation * (kernel_size - 1)) % stride):
            if is_change:
                # print("WARNING! (length_out-kernel_size) should divide stride exactly.")
                temp = round((length_out - 1 - dilation * (kernel_size - 1)) / stride)
                temp = temp * stride
                kernel_size = length_out - temp
                if kernel_size <= 0:
                    temp = (length_out - 1 - dilation * (kernel_size - 1)) // stride
                    temp = temp * stride
                    kernel_size = length_out - temp
                # print("kernel_size is changed to " + str(kernel_size))
            else:
                raise Exception("Invalid value!")

        length_padded = (length_out - 1 - dilation * (kernel_size - 1)) // stride + 1
        padding = length_padded - length_in
        padding_1 = padding // 2
        padding_2 = padding - padding_1

    return padding_1, padding_2


class Conv2dSamePadding(nn.Module):
    def __init__(self,
                 in_channels=64,
                 out_channels=64,
                 kernel_size=(3, 3),
                 stride=1,
                 dilation=1,
                 bias=True,
                 groups=1,
                 padding_mode='zeros'):
        super(Conv2dSamePadding, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.bias = bias
        self.padding_mode = padding_mode

        self.conv2d = nn.Conv2d(in_channels=self.in_channels,
                                out_channels=self.out_channels,
                                kernel_size=self.kernel_size,
                                stride=self.stride,
                                groups=groups,
                                dilation=self.dilation,
                                bias=self.bias)

    def forward(self, data_in: torch.Tensor):
        height = data_in.size()[2]
        width = data_in.size()[3]
        padding_x_1, padding_x_2 = cal_padding(width, width, self.kernel_size[1], self.stride, self.dilation)
        padding_y_1, padding_y_2 = cal_padding(height, height, self.kernel_size[0], self.stride, self.dilation)
        data_padded = F.pad(data_in, [padding_x_1, padding_x_2, padding_y_1, padding_y_2])

        data_out = self.conv2d(data_padded)

        return data_out
    
class Conv2dDownSample(nn.Module):
    def __init__(self,
                 in_channels=64,
                 out_channels=64,
                 kernel_size=(3, 3),
                 scale=(1, 2),
                 output_length=(0, 0),
                 groups=1,
                 dilation=1,
                 bias=True,
                 padding_mode='reflect',
                 ):
        super(Conv2dDownSample, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.scale = scale
        self.output_length = output_length
        self.dilation = dilation
        self.bias = bias
        self.padding_mode = padding_mode

        self.conv2d = nn.Conv2d(in_channels=self.in_channels,
                                out_channels=self.out_channels,
                                kernel_size=self.kernel_size,
                                dilation=dilation,
                                groups=groups,
                                stride=self.scale,
                                bias=self.bias)

    def forward(self, data_in: torch.Tensor):
        height = data_in.size()[2]
        width = data_in.size()[3]
        # height_out = height // self.scale
        # width_out = width // self.scale
        if self.output_length[0] == 0:
            height_out = height // self.scale[0]
        else:
            height_out = self.output_length[0]
        if self.output_length[1] == 0:
            width_out = width // self.scale[1]
        else:
            width_out = self.output_length[1]
        padding_x_1, padding_x_2 = cal_padding(width, width_out, self.kernel_size[1], self.scale[1], self.dilation)
        padding_y_1, padding_y_2 = cal_padding(height, height_out, self.kernel_size[0], self.scale[0], self.dilation)
        data_padded = F.pad(data_in, [padding_x_1, padding_x_2, padding_y_1, padding_y_2], mode=self.padding_mode)

        data_out = self.conv2d(data_padded)

        return data_out


class Conv2dUpSample(nn.Module):
    def __init__(self,
                 in_channels=64,
                 out_channels=64,
                 kernel_size=(3, 3),
                 scale=(1, 2),
                 output_length=(0, 0),
                 dilation=1,
                 groups=1,
                 bias=True,
                 padding_mode='reflect',
                 is_change=False,
                 ):
        super(Conv2dUpSample, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.output_length = output_length

        if type(scale) == int:
            self.scale = (scale, scale)
        else:
            self.scale = scale

        self.dilation = dilation
        self.bias = bias
        self.padding_mode = padding_mode
        self.is_change = is_change

        self.conv2d = nn.ConvTranspose2d(in_channels=self.in_channels,
                                         out_channels=self.out_channels,
                                         kernel_size=self.kernel_size,
                                         stride=self.scale,
                                         groups=groups,
                                         dilation=self.dilation,
                                         bias=self.bias)


class Conv1dDownSample(nn.Module):
    def __init__(self,
                 in_channels=64,
                 out_channels=64,
                 kernel_size=8,
                 output_length=0,
                 scale=1,
                 dilation=1,
                 bias=True,
                 padding_mode='zeros',
                 ):
        super(Conv1dDownSample, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.output_length = output_length
        self.scale = scale
        self.dilation = dilation
        self.bias = bias
        self.padding_mode = padding_mode

        self.conv1d = nn.Conv1d(in_channels=self.in_channels,
                                out_channels=self.out_channels,
                                kernel_size=self.kernel_size,
                                stride=self.scale,
                                bias=self.bias)

    def forward(self, data_in: torch.Tensor):
        length = data_in.size()[2]
        length_out = self.output_length
        padding_1, padding_2 = cal_padding(length, length_out, self.kernel_size, self.scale, self.dilation)
        data_padded = F.pad(data_in, [padding_1, padding_2])

        data_out = self.conv1d(data_padded)

        return data_out


class Conv1dUpSample(nn.Module):
    def __init__(self,
                 in_channels=64,
                 out_channels=64,
                 kernel_size=8,
                 output_length=0,
                 scale=1,
                 dilation=1,
                 bias=True,
                 padding_mode='zeros',
                 is_change=True
                 ):
        super(Conv1dUpSample, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.output_length = output_length
        self.scale = scale
        self.dilation = dilation
        self.bias = bias
        self.padding_mode = padding_mode
        self.is_change = is_change

        self.conv1d = nn.ConvTranspose1d(in_channels=self.in_channels,
                                         out_channels=self.out_channels,
                                         kernel_size=self.kernel_size,
                                         stride=self.scale,
                                         bias=self.bias)

    def forward(self, data_in: torch.Tensor):
        length = data_in.size()[2]
        length_out = self.output_length
        padding_1, padding_2 = cal_padding(length, length_out, self.kernel_size, self.scale, self.dilation,
                                           is_transpose=True)
        data_padded = F.pad(data_in, [padding_1, padding_2])

        data_out = self.conv1d(data_padded)

        return data_out


class Conv1dSamePadding(nn.Module):
    def __init__(self,
                 in_channels=64,
                 out_channels=64,
                 kernel_size=3,
                 stride=1,
                 dilation=1,
                 bias=True,
                 padding_mode='zeros',
                 ):
        super(Conv1dSamePadding, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.bias = bias
        self.padding_mode = padding_mode

        self.conv1d = nn.Conv1d(in_channels=self.in_channels,
                                out_channels=self.out_channels,
                                kernel_size=self.kernel_size,
                                stride=self.stride,
                                dilation=self.dilation,
                                bias=self.bias)

    def forward(self, data_in: torch.Tensor):
        length = data_in.size()[2]
        length_out = length
        padding_1, padding_2 = cal_padding(length, length_out, self.kernel_size, self.stride, self.dilation)
        data_padded = F.pad(data_in, [padding_1, padding_2])

        data_out = self.conv1d(data_padded)

        return data_out



def dense_block(in_features=64,
                out_features=64,
                n_channels=4096,
                bias=True,
                mode='Dr',
                negative_slope=0.2):
    """
    input feature: Tensor(torch.float32) shape: [batchsize, num_features]
    """
    L= []
    for i, t in enumerate(mode):
        if t == 'D':
            L.append(
                nn.Linear(in_features=in_features,
                          out_features=out_features,
                          bias=bias))
        elif t == 'B':
            L.append(
                nn.BatchNorm1d(
                    num_features=n_channels
                ))
        elif t == 'R':
            L.append(nn.ReLU(inplace=True))
        elif t == 'r':
            L.append(nn.ReLU(inplace=False))
        elif t == 'L':
            L.append(nn.LeakyReLU(negative_slope=negative_slope, inplace=True))
        elif t == 'l':
            L.append(nn.LeakyReLU(negative_slope=negative_slope,
                                  inplace=False))
        elif t == 's':
            L.append(nn.Sigmoid())
        elif t == 'S':
            L.append(nn.Softmax(dim=-1))
        elif t == "d":
            L.append(nn.Dropout(p=0.5))
        elif t == 't':
            L.append(nn.Tanh())

    return sequential(*L)


def conv_block(in_channels=64,
               out_channels=64,
               kernel_size=3,
               stride=1,
               dilation=1,
               padding=0,
               output_length=(0, 0),
               groups=1,
               bias=True,
               mode='CBR',
               negative_slope=0.2):
    L = []
    for t in mode:
        if t == 'C':
            L.append(
                nn.Conv2d(in_channels=in_channels,
                          out_channels=out_channels,
                          kernel_size=kernel_size,
                          stride=stride,
                          dilation=dilation,
                          groups=groups,
                          padding=padding,
                          bias=bias))
        elif t == 'T':
            L.append(
                nn.ConvTranspose2d(in_channels=in_channels,
                                   out_channels=out_channels,
                                   kernel_size=kernel_size,
                                   stride=stride,
                                   dilation=dilation,
                                   groups=groups,
                                   padding=padding,
                                   bias=bias))
        elif t == 'S':
            L.append(
                Conv2dSamePadding(in_channels=in_channels,
                                  out_channels=out_channels,
                                  kernel_size=kernel_size,
                                  stride=stride,
                                  dilation=dilation,
                                  groups=groups,
                                  bias=bias,
                                  )
            )
        elif t == 'B':
            L.append(
                nn.BatchNorm2d(out_channels,
                               momentum=0.9,
                               eps=1e-04,
                               affine=True))
        elif t == 'I':
            L.append(nn.InstanceNorm2d(out_channels, affine=True))
        elif t == 'R':
            L.append(nn.ReLU(inplace=True))
        elif t == 'r':
            L.append(nn.ReLU(inplace=False))
        elif t == 'L':
            L.append(nn.LeakyReLU(negative_slope=negative_slope, inplace=True))
        elif t == 'l':
            L.append(nn.LeakyReLU(negative_slope=negative_slope,
                                  inplace=False))
        elif t == "s":
            L.append(nn.Sigmoid())
        elif t == 'D':
            L.append(Conv2dDownSample(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
                                      scale=stride, output_length=output_length, groups=groups))
        elif t == 'U':
            L.append(Conv2dUpSample(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
                                    scale=stride, output_length=output_length, groups=groups))
        elif t == 'M':
            L.append(
                nn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=0))
        elif t == 'A':
            L.append(
                nn.AvgPool2d(kernel_size=kernel_size, stride=stride, padding=0))
        elif t == 'F':
            L.append(nn.Softmax(dim=-1))
        else:
            raise NotImplementedError('Undefined type: '.format(t))
    return sequential(*L)


def conv1d_block(in_channels=64,
                 out_channels=64,
                 kernel_size=3,
                 output_length=0,
                 stride=1,
                 padding=0,
                 bias=True,
                 mode='CBR',
                 negative_slope=0.2):
    L = []
    for t in mode:
        if t == 'C':
            L.append(
                nn.Conv1d(in_channels=in_channels,
                          out_channels=out_channels,
                          kernel_size=kernel_size,
                          stride=stride,
                          padding=padding,
                          bias=bias))
        elif t == 'T':
            L.append(
                nn.ConvTranspose1d(in_channels=in_channels,
                                   out_channels=out_channels,
                                   kernel_size=kernel_size,
                                   stride=stride,
                                   padding=padding,
                                   bias=bias))
        elif t == 'B':
            L.append(
                nn.BatchNorm1d(out_channels,
                               momentum=0.9,
                               eps=1e-04,
                               affine=True))
        elif t == 'I':
            L.append(nn.InstanceNorm1d(out_channels, affine=True))
        elif t == 'R':
            L.append(nn.ReLU(inplace=True))
        elif t == 'r':
            L.append(nn.ReLU(inplace=False))
        elif t == 'L':
            L.append(nn.LeakyReLU(negative_slope=negative_slope, inplace=True))
        elif t == 'l':
            L.append(nn.LeakyReLU(negative_slope=negative_slope,
                                  inplace=False))
        elif t == 's':
            L.append(nn.Sigmoid())
        elif t == 'D':
            L.append(Conv1dDownSample(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
                                      scale=stride, output_length=output_length))
        elif t == 'U':
            L.append(Conv1dUpSample(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
                                    scale=stride, output_length=output_length))
        elif t == "S":
            L.append(Conv1dSamePadding(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
                                       ))
        elif t == 'M':
            L.append(
                nn.MaxPool1d(kernel_size=kernel_size, stride=stride, padding=0))
        elif t == 'A':
            L.append(
                nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0))
        else:
            raise NotImplementedError('Undefined type: '.format(t))
    return sequential(*L)

class NetBlock(nn.Module):
    def __init__(self,
                 mode: str,
                 depth: int,
                 n_channels: int,
                 type_layers: List[str],
                 param_layers: List[Tuple[int, int]]):
        """
        :param mode: cnn or dnn
        :param depth: number of layers
        :param type_layers: type of each layer
        :param param_layers: parameters of each layer
        """

        super(NetBlock, self).__init__()

        assert depth == len(type_layers) and depth == len(param_layers), 'param in Net not match'

        if mode == 'dnn':
            self.layers = nn.ModuleList([
                dense_block(
                    in_features=param_layers[_][0],
                    out_features=param_layers[_][1],
                    n_channels=n_channels,
                    mode=type_layers[_]
                )
                for _ in range(depth)
            ])
        elif mode == 'conv2d':
            self.layers = nn.ModuleList([
                conv_block(
                    stride=param_layers[_][0],
                    in_channels=param_layers[_][1],
                    out_channels=param_layers[_][2],
                    kernel_size=[param_layers[_][3], param_layers[_][4]],
                    output_length=[param_layers[_][5], param_layers[_][6]],
                    groups=param_layers[_][7],
                    mode=type_layers[_]
                )
                for _ in range(depth)
            ])
        elif mode == 'conv1d':
            self.layers = nn.ModuleList([
                conv1d_block(
                    stride=param_layers[_][0],
                    in_channels=param_layers[_][1],
                    out_channels=param_layers[_][2],
                    kernel_size=param_layers[_][3],
                    output_length=param_layers[_][4],
                    mode=type_layers[_]
                )
                for _ in range(depth)
            ])
        else:
            NotImplementedError('Undefined type of layer: '.format(mode))

    def forward(self, x: torch.Tensor):
        out = x
        for layer in self.layers:
            out = layer(out)

        return out


def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = 0.05 * torch.randn_like(std)
    z1 = eps * std + mu

    return z1

class ConvLayerAbundance(nn.Module):
    def __init__(self,
                 ConvLayerAbundanceParam: dict,
                 bands: int,
                 scale_factor: int):
        super(ConvLayerAbundance, self).__init__()
        self.bands = bands
        self.scale_factor = scale_factor

        self.Encoder_0 = NetBlock(
            mode=ConvLayerAbundanceParam["Encoder_0"]["mode"],
            depth=ConvLayerAbundanceParam["Encoder_0"]["depth"],
            n_channels=ConvLayerAbundanceParam["Encoder_0"]["bands"],
            type_layers=ConvLayerAbundanceParam["Encoder_0"]["layers"],
            param_layers=ConvLayerAbundanceParam["Encoder_0"]["layers_param"]
        )
        self.Encoder_1 = NetBlock(
            mode=ConvLayerAbundanceParam["Encoder_1"]["mode"],
            depth=ConvLayerAbundanceParam["Encoder_1"]["depth"],
            n_channels=ConvLayerAbundanceParam["Encoder_1"]["bands"],
            type_layers=ConvLayerAbundanceParam["Encoder_1"]["layers"],
            param_layers=ConvLayerAbundanceParam["Encoder_1"]["layers_param"]
        )
        self.Encoder_2 = NetBlock(
            mode=ConvLayerAbundanceParam["Encoder_2"]["mode"],
            depth=ConvLayerAbundanceParam["Encoder_2"]["depth"],
            n_channels=ConvLayerAbundanceParam["Encoder_2"]["bands"],
            type_layers=ConvLayerAbundanceParam["Encoder_2"]["layers"],
            param_layers=ConvLayerAbundanceParam["Encoder_2"]["layers_param"]
        )
        self.Encoder_3 = NetBlock(
            mode=ConvLayerAbundanceParam["Encoder_3"]["mode"],
            depth=ConvLayerAbundanceParam["Encoder_3"]["depth"],
            n_channels=ConvLayerAbundanceParam["Encoder_3"]["bands"],
            type_layers=ConvLayerAbundanceParam["Encoder_3"]["layers"],
            param_layers=ConvLayerAbundanceParam["Encoder_3"]["layers_param"]
        )
        self.Encoder_4 = NetBlock(
            mode=ConvLayerAbundanceParam["Encoder_4"]["mode"],
            depth=ConvLayerAbundanceParam["Encoder_4"]["depth"],
            n_channels=ConvLayerAbundanceParam["Encoder_4"]["bands"],
            type_layers=ConvLayerAbundanceParam["Encoder_4"]["layers"],
            param_layers=ConvLayerAbundanceParam["Encoder_4"]["layers_param"]
        )

    def forward(self, X: torch.Tensor, Y: torch.Tensor, scale_factor: int):
        A_0 = self.Encoder_0(Y)
        A_1 = self.Encoder_1(torch.cat([A_0, Y], dim=1))
        A_2 = self.Encoder_2(torch.cat([A_1, Y], dim=1))
        A_3 = self.Encoder_3(torch.cat([A_2, Y], dim=1))
        A = self.Encoder_4(torch.cat([A_3, Y], dim=1))

        return A


class ConvLayerSpectralMean(nn.Module):
    def __init__(self,
                 ConvLayerSpectralParamMean: dict,
                 bands: int,
                 scale_factor: int,
                 num_endmember: int):
        super(ConvLayerSpectralMean, self).__init__()
        self.bands = bands
        self.scale_factor = scale_factor
        self.num_endmember = num_endmember

        self.SpectralGenMean = NetBlock(
            mode=ConvLayerSpectralParamMean["mode"],
            depth=ConvLayerSpectralParamMean["depth"],
            n_channels=ConvLayerSpectralParamMean["bands"],
            type_layers=ConvLayerSpectralParamMean["layers"],
            param_layers=ConvLayerSpectralParamMean["layers_param"]
        )

    def forward(self, A: torch.Tensor):
        Z_mean = self.SpectralGenMean(A)

        return Z_mean


class ConvLayerSpectralVar(nn.Module):
    def __init__(self,
                 ConvLayerSpectralParamVar: dict,
                 bands: int,
                 scale_factor: int,
                 num_endmember: int):
        super(ConvLayerSpectralVar, self).__init__()
        self.bands = bands
        self.scale_factor = scale_factor
        self.num_endmember = num_endmember

        self.SpectralGenVar = NetBlock(
            mode=ConvLayerSpectralParamVar["mode"],
            depth=ConvLayerSpectralParamVar["depth"],
            n_channels=ConvLayerSpectralParamVar["bands"],
            type_layers=ConvLayerSpectralParamVar["layers"],
            param_layers=ConvLayerSpectralParamVar["layers_param"]
        )

    def forward(self, A: torch.Tensor):
        Z_var = self.SpectralGenVar(A)

        return Z_var


class DAEM(SuperResolutionModel):
    def __init__(
        self,
        hsi_bands: int,
        msi_bands: int,
        scale_factor: int,
        num_endmembers: int,
        factors: int,
        srf_model_path: Path | None = None,
        psf_model_path: Path | None = None,
        psf_kernel_size: int = 7,
        freeze_srf: bool = False,
        freeze_psf: bool = False,
        srf_model_type: str = "gaussian",
    ):
        super(DAEM, self).__init__()
        self.hsi_bands = hsi_bands
        self.msi_bands = msi_bands
        self.scale_factor = scale_factor
        self.num_endmembers = num_endmembers
        self.factors = factors
        self.psf_kernel_size = psf_kernel_size
        
        self.abundance_net = ConvLayerAbundance(
            ConvLayerAbundanceParam={
                "Encoder_0": {
                    "mode": "conv2d",
                    "depth": 1,
                    "bands": 64,
                    "layers": ["Sl"],
                    "layers_param": [[1, self.msi_bands, 4, 1, 1, 0, 0, 1]]
                },
                "Encoder_1": {
                    "mode": "conv2d",
                    "depth": 1,
                    "bands": 64,
                    "layers": ["Sl"],
                    "layers_param": [[1, 5, 8, 1, 1, 0, 0, 1]]
                },
                "Encoder_2": {
                    "mode": "conv2d",
                    "depth": 1,
                    "bands": 64,
                    "layers": ["Sl"],
                    "layers_param": [[1, 9, 16, 1, 1, 0, 0, 1]]
                },
                "Encoder_3": {
                    "mode": "conv2d",
                    "depth": 1,
                    "bands": 64,
                    "layers": ["Sl"],
                    "layers_param": [[1, 17, 24, 1, 1, 0, 0, 1]]
                },
                "Encoder_4": {
                    "mode": "conv2d",
                    "depth": 1,
                    "bands": 64,
                    "layers": ["Sr"],
                    "layers_param": [[1, 25, self.num_endmembers, 1, 1, 0, 0, 1]]
                }
            },
            bands=hsi_bands,
            scale_factor=scale_factor,
        )

        self.spectral_mean_net = ConvLayerSpectralMean(
            ConvLayerSpectralParamMean={
                "mode": "dnn",
                "depth": 6,
                "bands": 64,
                "layers": ["DL", "DL", "DL", "DL", "DL", "DL"],
                "layers_param": [[ self.num_endmembers, 18], [18, 22], [22, 26], [26, 30], [30, 32], [32, self.hsi_bands]]
            },
            bands=hsi_bands,
            scale_factor=scale_factor,
            num_endmember=num_endmembers
        )
        self.spectral_var_net = ConvLayerSpectralVar(
            ConvLayerSpectralParamVar={
                "mode": "dnn",
                "depth": 2,
                "bands": 64,
                "layers": ["DL", "DL"],
                "layers_param": [[self.num_endmembers, 24], [24, self.hsi_bands]]
            },
            bands=hsi_bands,
            scale_factor=scale_factor,
            num_endmember=num_endmembers
        )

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

    def forward(self, X: torch.Tensor, Y: torch.Tensor, A_ds=None, stage='train'):
        """
        :param stage: string
        :param A_ds: [batchsize, block_height, block_width, self.num_endmember]
        :param X: [batchsize, block_height, block_width, bands]
        :param Y: [batchsize, block_height_msi, block_width_msi, bands_msi]
        :param phase:
        :return:
        """
        
        block_height_msi, block_width_msi = Y.shape[2], Y.shape[3]
        batchsize, bands, block_height, block_width = X.shape

        if (stage == "train") or (stage == "test"):
            # E-step
            A = self.abundance_net(None, Y, scale_factor=self.scale_factor)
            A = A.reshape(batchsize, self.num_endmembers, block_height_msi * block_width_msi).permute(0, 2, 1)

            Z_mean = self.spectral_mean_net(A)
            Z_var = self.spectral_var_net(A)

            Z_r = reparameterize(Z_mean, Z_var)
            Z_r = Z_r.reshape(batchsize, block_height_msi, block_width_msi, bands).permute(0, 3, 1, 2)
            # Z_r.requires_grad = False

            # calculate variables for M-step
            X_r = self.psf_model(Z_r, target_size=(block_height, block_width))
            Y_r = self.srf_model(Z_r)

            Y_ds = self.psf_model(Y, target_size=(block_height, block_width))
            A_ds = self.abundance_net(None, Y_ds, scale_factor=self.scale_factor) \
                .reshape(batchsize, self.num_endmembers,
                         block_height_msi // self.scale_factor * block_width_msi // self.scale_factor).permute(0, 2, 1)
            Z_mean_ds = self.spectral_mean_net(A_ds)
            Z_var_ds = self.spectral_var_net(A_ds)
            X_ds_r = reparameterize(Z_mean_ds, Z_var_ds)
            X_ds_r = X_ds_r.reshape(batchsize, block_height, block_width, bands).permute(0, 3, 1, 2)

            X_srf = self.srf_model(X_r)
            Y_psf = self.psf_model(Y_r, (block_height, block_width))

            # adjust each variable to 4-dim tensor
            A = A.reshape(batchsize, block_height_msi, block_width_msi, self.num_endmembers).permute(0, 3, 1, 2)
            A_ds = A_ds.reshape(batchsize, block_height, block_width, self.num_endmembers).permute(0, 3, 1, 2)

        elif stage == "fine-tune":
            # # only calculate spectral networks
            A_ds = A_ds.reshape(batchsize, self.num_endmembers, block_height * block_width).permute(0, 2, 1)
            Z_mean_ds = self.spectral_mean_net(A_ds)
            Z_var_ds = self.spectral_var_net(A_ds)

            X_ds_r = reparameterize(Z_mean_ds, Z_var_ds)
            X_ds_r = X_ds_r.reshape(batchsize, block_height, block_width, bands).permute(0, 3, 1, 2)

            A, Z_r, X_r, Y_r, X_srf, Y_psf = None, None, None, None, None, None
        else:
            raise Exception('Wrong mode, please check in')

        return A_ds, A, Z_r, X_r, Y_r, X_ds_r, X_srf, Y_psf

    def forward_opt_phi(self, X: torch.Tensor, Y: torch.Tensor):  
        block_height_msi, block_width_msi = Y.shape[2], Y.shape[3]
        batchsize, bands, block_height, block_width = X.shape

        Y_ds = self.psf_model(Y, target_size=(block_height, block_width))
        A_ds = self.abundance_net(None, Y_ds, scale_factor=self.scale_factor) \
            .reshape(batchsize, self.num_endmembers,
                     block_height_msi // self.scale_factor * block_width_msi // self.scale_factor).permute(0, 2, 1)

        Z_mean_ds = self.spectral_mean_net(A_ds)
        Z_var_ds = self.spectral_var_net(A_ds)
        X_ds_r = reparameterize(Z_mean_ds, Z_var_ds)
        X_ds_r = X_ds_r.reshape(batchsize, block_height, block_width, bands).permute(0, 3, 1, 2)

        return X_ds_r
    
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
        lr_hsi: torch.Tensor,
        hr_msi: torch.Tensor,
        X_r: torch.Tensor,
        Y_r: torch.Tensor,
        X_ds_r: torch.Tensor,
        X_srf: torch.Tensor,
        Y_psf: torch.Tensor,
        Z_r: torch.Tensor | None = None,
        target: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        loss_hsi = F.l1_loss(lr_hsi, X_r)
        loss_msi = F.l1_loss(hr_msi, Y_r)
        loss_degradation = F.l1_loss(X_srf, Y_psf)

        loss = (0.5 * loss_hsi) + (0.2 * loss_msi) + (0.2 * loss_degradation)

        loss_dict = {
            "Loss": loss.item(),
            "HSI Loss": loss_hsi.item(),
            "MSI Loss": loss_msi.item(),
            "Degradation Loss": loss_degradation.item()
        }

        if not self.training:
            if self._val_dataset_statistics is None:
                raise RuntimeError("Validation dataset statistics weren't computed.")
            if target is not None:
                metrics = compute_metrics_torch(
                    Z_r, target, upsampling_ratio=self.scale_factor, max_value=self._val_dataset_statistics["max"], min_value=self._val_dataset_statistics["min"]
                )
            else:
                metrics = {
                    "PSNR(PAN)": compute_psnr_torch(Y_r, hr_msi, max_value=self._val_dataset_statistics["max"], min_value=self._val_dataset_statistics["min"]).item(),
                    "PSNR(HSI)": compute_psnr_torch(X_r, lr_hsi, max_value=self._val_dataset_statistics["max"], min_value=self._val_dataset_statistics["min"]).item(),
                    "SSIM": compute_ssim_torch(Y_r, hr_msi, max_value=self._val_dataset_statistics["max"], min_value=self._val_dataset_statistics["min"]).item(),
                    "SAM": compute_sam_torch(X_r, lr_hsi).item()
                }
            loss_dict.update(metrics)

        return loss, loss_dict

    def train_epoch(self, optimizer: torch.optim.Optimizer, dataloader: torch.utils.data.DataLoader, epoch: int = 0) -> dict[str, float]:
        self.train()

        self.phase = "train"

        epoch_stats = defaultdict(float)

        for batch in tqdm(dataloader, total=len(dataloader), desc=f"Training on epoch {epoch + 1}"):
            lr_hsi = batch['lr_hsi'].to(self._device)
            hr_msi = batch['hr_msi'].to(self._device)
            
            target = None
            if "hr_hsi" in batch:
                target = batch['hr_hsi'].to(self._device)

            A_ds, A, Z_r, X_r, Y_r, X_ds_r, X_srf, Y_psf = self(lr_hsi, hr_msi, stage="train")
            
            optimizer.zero_grad()

            # optimize phi - abundance and fusion
            X_ds_r = self.forward_opt_phi(lr_hsi, hr_msi)
            loss_phi = F.l1_loss(lr_hsi, X_ds_r)
            epoch_stats["Loss Phi"] += loss_phi.item()

            for name, param in self.named_parameters():
                if ("srf" in name.lower()) or ("psf" in name.lower()):
                    param.requires_grad = False
                else:
                    param.requires_grad = True

            loss_phi.backward(retain_graph=True)

            # optimize theta - degradation
            for name, param in self.named_parameters():
                if ("encoder" in name.lower()) or ("spectral" in name.lower()):
                    param.requires_grad = False
                else:
                    param.requires_grad = True

            loss_theta, loss_dict = self.loss(lr_hsi, hr_msi, X_r, Y_r, X_ds_r, X_srf, Y_psf, Z_r, target)
            loss_theta.backward(retain_graph=True)

            for key, val in loss_dict.items():
                epoch_stats[key] += val

            optimizer.step()

            for name, param in self.named_parameters():
                param.requires_grad = True

        for key, val in epoch_stats.items():
            epoch_stats[key] = val / len(dataloader)

        return epoch_stats

    def validate(self, dataloader: torch.utils.data.DataLoader, epoch: int = 0) -> dict[str, float]:
        self.eval()

        self._compute_val_statistics(dataloader)

        epoch_stats = defaultdict(float)

        with torch.no_grad():
            for batch in tqdm(dataloader, total=len(dataloader), desc=f"Validating on epoch {epoch + 1}"):
                lr_hsi = batch['lr_hsi'].to(self._device)
                hr_msi = batch['hr_msi'].to(self._device)

                target = None
                if "hr_hsi" in batch:
                    target = batch['hr_hsi'].to(self._device)

                # Never using the ground truth with this method
                # if "hr_hsi" in batch:
                #     gt_hsi = batch['hr_hsi'].to(self._device)
                # else:
                #     gt_hsi = None

                _, _, Z_r, X_r, Y_r, X_ds_r, X_psf, Y_srf = self(lr_hsi, hr_msi, stage="test")

                _, loss_dict = self.loss(lr_hsi, hr_msi, X_r, Y_r, X_ds_r, X_psf, Y_srf, Z_r, target)

                for key, val in loss_dict.items():
                    epoch_stats[key] += val

        for key, val in epoch_stats.items():
            epoch_stats[key] = val / len(dataloader)

        return epoch_stats["Loss"], epoch_stats

    @override
    def inference(self, hsi: torch.Tensor, msi: torch.Tensor) -> torch.Tensor:
        self.eval()

        hsi = hsi.to(self._device)
        msi = msi.to(self._device)

        with torch.no_grad():
            _, _, Z_r, _, _, _, _, _ = self.forward(hsi, msi, stage='test')

        return Z_r