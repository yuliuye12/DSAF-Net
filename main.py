import math
from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import drop_path, SqueezeExcite
from timm.models.layers import CondConv2d, hard_sigmoid, DropPath
from ultralytics.nn.extra_modules.attention import DeformConv
from ultralytics.nn.extra_modules.block import SpatialAttention
from einops import rearrange
from timm.layers import trunc_normal_
from ultralytics.nn.extra_modules import WTConv2d
from ultralytics.nn.extra_modules.block import DCNv2




class MSDFE(nn.Module):
    def __init__(self, c, DW_Expand=2, dilations=[1], extra_depth_wise=False):
        super().__init__()
        self.spatial_branch = EBlock(c, DW_Expand=DW_Expand,
                                     dilations=dilations,
                                     extra_depth_wise=extra_depth_wise)

        # self.spatial_branch = EBlock66(c, DW_Expand=DW_Expand,
        #                              dilations=dilations,
        #                              extra_depth_wise=extra_depth_wise)
        self.freq_branch = Freq(c)

    def forward(self, x):
        # 先空间增强
        spatial_feat = self.spatial_branch(x)
        # 再频域增强（以空间增强结果为输入）
        out = self.freq_branch(spatial_feat)
        return out


class EBlock(nn.Module):

    def __init__(self, c, DW_Expand=2, dilations=[1], extra_depth_wise=False,patch_size=8):
        super().__init__()
        # we define the 2 branches
        self.dw_channel = DW_Expand * c
        self.extra_conv = nn.Conv2d(c, c, kernel_size=3, padding=1, stride=1, groups=c, bias=True,
                                    dilation=1) if extra_depth_wise else nn.Identity()  # optional extra dw
        self.conv1 = nn.Conv2d(in_channels=c, out_channels=self.dw_channel, kernel_size=1, padding=0, stride=1,
                               groups=1, bias=True, dilation=1)

        self.branches = nn.ModuleList()
        for dilation in dilations:
            self.branches.append(Branch(c, DW_Expand, dilation=dilation))

        assert len(dilations) == len(self.branches)
        self.dw_channel = DW_Expand * c
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels=self.dw_channel // 2, out_channels=self.dw_channel // 2, kernel_size=1, padding=0,
                      stride=1,
                      groups=1, bias=True, dilation=1),
        )
        self.sg1 = SimpleGate()
        self.conv3 = nn.Conv2d(in_channels=self.dw_channel // 2, out_channels=c, kernel_size=1, padding=0, stride=1,
                               groups=1, bias=True, dilation=1)

        self.norm1 = LayerNorm2d(c)
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

        # 2. 三个 DW k=3 dilation=1,4,9  → 升维后执行，groups=dw_channel
        self.dw_d1 = nn.Conv2d(self.dw_channel, self.dw_channel , kernel_size=3, padding=1, groups=self.dw_channel,
                               bias=True,
                               dilation=1)
        self.dw_d4 = nn.Conv2d(self.dw_channel, self.dw_channel, kernel_size=3, padding=4, groups=self.dw_channel ,
                               bias=True,
                               dilation=4)
        self.dw_d9 = nn.Conv2d(self.dw_channel, self.dw_channel , kernel_size=3, padding=9, groups=self.dw_channel,
                               bias=True,
                               dilation=9)


    def forward(self, inp):
        # ---------- 第一段：多分支可变形 + 门控 + SCA ----------
        y = inp
        x = self.norm1(inp)
        x = self.conv1(self.extra_conv(x))
        z = 0
        for branch in self.branches:
            z += branch(x)

        fusion = self.dw_d1(x) + self.dw_d4(x) + self.dw_d9(x)

        z = self.sg1(fusion)
        x = self.sca(z) * z
        x = self.conv3(x)
        y = inp + self.beta * x

        return y



class Freq(nn.Module):
    def __init__(self, in_channels):
        super(Freq, self).__init__()
        self.fft_conv = Conv(in_channels * 2, in_channels * 2, 3)  # 频域实虚部拼接后的卷积
        self.fft_conv2 = Conv(in_channels, in_channels, 3)  # 逆变换回空域后的特征卷积


    def forward(self, x):
        batch, c, h, w = x.size()
        fft_feat = torch.fft.rfft2(x, norm='ortho')
        x_fft_real = torch.unsqueeze(torch.real(fft_feat), dim=-1)
        x_fft_imag = torch.unsqueeze(torch.imag(fft_feat), dim=-1)
        fft_feat = torch.cat((x_fft_real, x_fft_imag), dim=-1)
        fft_feat = rearrange(fft_feat, 'b c h w d -> b (c d) h w').contiguous()
        fft_feat = self.fft_conv(fft_feat)
        fft_feat = rearrange(fft_feat, 'b (c d) h w -> b c h w d', d=2).contiguous()
        fft_feat = torch.view_as_complex(fft_feat)
        fft_feat = torch.fft.irfft2(fft_feat, s=(h, w), norm='ortho')
        fft_feat = self.fft_conv2(fft_feat)

        return fft_feat



class ASEM(C2f):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(Star_Block_CAA1(self.c) for _ in range(n))



class Star_Block_CAA1(Star_Block1):
    def __init__(self, dim, mlp_ratio=3, drop_path=0):
        super().__init__(dim, mlp_ratio, drop_path)

        self.attention = CAA(mlp_ratio * dim)

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x1, x2 = self.f1(x), self.f2(x)
        x = self.act(x1) * x2
        x = self.dwconv2(self.g(self.attention(x)))
        x = input + self.drop_path(x)
        return x


class Star_Block1(nn.Module):
    def __init__(self, dim, mlp_ratio=3, drop_path=0.):
        super().__init__()
        self.dwconv = Conv(dim, dim, 7, g=dim, act=False)
        self.f1 = DCNv2_Dynamic1(dim, mlp_ratio * dim, kernel_size=1, act=False)
        self.f2 = DCNv2_Dynamic1(dim, mlp_ratio * dim, kernel_size=1, act=False)
        self.g = Conv(mlp_ratio * dim, dim, 1, act=False)
        self.dwconv2 = nn.Conv2d(dim, dim, 7, 1, (7 - 1) // 2, groups=dim)
        self.act = nn.ReLU6()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x1, x2 = self.f1(x), self.f2(x)
        x = self.act(x1) * x2
        x = self.dwconv2(self.g(x))
        x = input + self.drop_path(x)
        return x


class DCNv2_Dynamic1(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=None, groups=1, dilation=1, act=True, deformable_groups=1):
        super(DCNv2_Dynamic1, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size, kernel_size)
        self.stride = (stride, stride)
        padding = autopad(kernel_size, padding, dilation)
        self.padding = (padding, padding)
        self.dilation = (dilation, dilation)
        self.groups = groups
        self.deformable_groups = deformable_groups

        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, *self.kernel_size)
        )
        self.bias = nn.Parameter(torch.empty(out_channels))

        self.conv_offset_mask = DCNv2_Offset_Attention1(in_channels, kernel_size, stride, deformable_groups)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = Conv.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()
        self.reset_parameters()

    def forward(self, x):
        offset_mask = self.conv_offset_mask(x)
        o1, o2, mask = torch.chunk(offset_mask, 3, dim=1)
        offset = torch.cat((o1, o2), dim=1)
        mask = torch.sigmoid(mask)
        x = torch.ops.torchvision.deform_conv2d(
            x,
            self.weight,
            offset,
            mask,
            self.bias,
            self.stride[0], self.stride[1],
            self.padding[0], self.padding[1],
            self.dilation[0], self.dilation[1],
            self.groups,
            self.deformable_groups,
            True
        )
        x = self.bn(x)
        x = self.act(x)
        return x

    def reset_parameters(self):
        n = self.in_channels
        for k in self.kernel_size:
            n *= k
        std = 1. / math.sqrt(n)
        self.weight.data.uniform_(-std, std)
        self.bias.data.zero_()
        self.conv_offset_mask.conv_offset_mask.weight.data.zero_()
        self.conv_offset_mask.conv_offset_mask.bias.data.zero_()

class DCNv2_Offset_Attention1(nn.Module):
    def __init__(self, in_channels, kernel_size, stride, deformable_groups=1) -> None:
        super().__init__()

        padding = autopad(kernel_size, None, 1)
        self.out_channel = (deformable_groups * 3 * kernel_size * kernel_size)
        self.conv_offset_mask = nn.Conv2d(in_channels, self.out_channel, kernel_size, stride, padding, bias=True)
        self.attention = CoordAtt(self.out_channel)

    def forward(self, x):
        conv_offset_mask = self.conv_offset_mask(x)
        conv_offset_mask = self.attention(conv_offset_mask)
        return conv_offset_mask


class CoordAtt(nn.Module):
    def __init__(self, inp, reduction=32):
        super(CoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x

        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        out = identity * a_w * a_h

        return out



class CAA(nn.Module):
    def __init__(self, ch, h_kernel_size=11, v_kernel_size=11) -> None:
        super().__init__()

        self.avg_pool = nn.AvgPool2d(7, 1, 3)
        self.conv1 = Conv(ch, ch)
        self.h_conv = nn.Conv2d(ch, ch, (1, h_kernel_size), 1, (0, h_kernel_size // 2), 1, ch)
        self.v_conv = nn.Conv2d(ch, ch, (v_kernel_size, 1), 1, (v_kernel_size // 2, 0), 1, ch)
        self.conv2 = Conv(ch, ch)
        self.act = nn.Sigmoid()

    def forward(self, x):
        attn_factor = self.act(self.conv2(self.v_conv(self.h_conv(self.conv1(self.avg_pool(x))))))
        return attn_factor * x





class DirectionalSpatialAttention(nn.Module):
    def __init__(self, k_size=7):
        super().__init__()
        self.conv_h = nn.Conv2d(2, 1, kernel_size=(1, k_size), padding=(0, k_size // 2), bias=False)
        self.conv_v = nn.Conv2d(2, 1, kernel_size=(k_size, 1), padding=(k_size // 2, 0), bias=False)
        self.conv_std = nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False)
        self.fuse = nn.Conv2d(3, 1, kernel_size=1, bias=True)

    def forward(self, x):
        x_avg = torch.mean(x, dim=1, keepdim=True)
        x_max, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([x_avg, x_max], dim=1)  # [B, 2, H, W]

        feat_h = self.conv_h(x_cat)
        feat_v = self.conv_v(x_cat)
        feat_std = self.conv_std(x_cat)

        sattn = self.fuse(torch.cat([feat_h, feat_v, feat_std], dim=1))
        return sattn  # [B, 1, H, W]


class SalientChannelAttention(nn.Module):
    def __init__(self, dim, reduction=8):
        super().__init__()
        mid_dim = max(16, dim // reduction)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gmp = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, mid_dim, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_dim, dim, 1, bias=False)
        )

    def forward(self, x):
        avg_out = self.mlp(self.gap(x))
        max_out = self.mlp(self.gmp(x))
        return avg_out + max_out  # [B, C, 1, 1]


class DecoupledPixelAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate_conv = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim * 2, kernel_size=1, bias=True)  # 一次性输出针对 x 和 y 的门控 logits
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x_init, pattn1):
        # x_init: [B, C, H, W], pattn1: [B, C, H, W]
        feat = torch.cat([x_init, pattn1], dim=1)  # [B, 2C, H, W]
        gates = self.gate_conv(feat)  # [B, 2C, H, W]
        gate_x, gate_y = torch.chunk(gates, 2, dim=1)

        return self.sigmoid(gate_x), self.sigmoid(gate_y)


class DSCFusion(nn.Module):

    def __init__(self, dim, reduction=8):
        super().__init__()
        self.sa = DirectionalSpatialAttention(k_size=7)
        self.ca = SalientChannelAttention(dim, reduction)
        self.pa = DecoupledPixelAttention(dim)

        self.out_conv = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True)
        )

        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, data):
        x, y = data  # x: Head 特征 (16/19/22), y: Backbone 侧边连接特征 (5/7/10)

        initial = x + y

        cattn = self.ca(initial)      # [B, C, 1, 1]
        sattn = self.sa(initial)      # [B, 1, H, W]
        pattn1 = cattn + sattn        # 广播相加得到初步联合图 [B, C, H, W]


        gate_x, gate_y = self.pa(initial, pattn1)

        fused = gate_x * x + gate_y * y
        fused = self.out_conv(fused)

        result = x + self.alpha * fused
        return result






