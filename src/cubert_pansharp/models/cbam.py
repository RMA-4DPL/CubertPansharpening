import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttentionCBAM(nn.Module):
    """CBAM Channel Attention Module focusing on 'what' is important."""
    def __init__(self, in_planes, ratio=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
           
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return x * self.sigmoid(out)


class SpatialAttentionCBAM(nn.Module):
    """CBAM Spatial Attention Module focusing on 'where' is important."""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        # Concatenate along channel axis to create a 2-channel spatial map
        spatial_map = torch.cat([avg_out, max_out], dim=1)
        out = self.conv1(spatial_map)
        return x * self.sigmoid(out)


class CBAMBlock(nn.Module):
    """Combines Channel and Spatial CBAM attention sequentially."""
    def __init__(self, channels, ratio=8):
        super().__init__()
        self.ca = ChannelAttentionCBAM(channels, ratio)
        self.sa = SpatialAttentionCBAM()

    def forward(self, x):
        return self.sa(self.ca(x))

