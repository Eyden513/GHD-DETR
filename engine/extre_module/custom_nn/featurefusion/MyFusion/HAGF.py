import os, sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../../../..')

import warnings

warnings.filterwarnings('ignore')
from calflops import calculate_flops

import itertools
import math
from einops.layers.torch import Rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from einops import rearrange, reduce

from engine.extre_module.ultralytics_nn.conv import Conv

from engine.extre_module.custom_nn.transformer.CTA import Channel_Transposed_Attention

class RepConv(nn.Module):
    """
    RepConv is a basic rep-style block, including training and deploy status.

    This module is used in RT-DETR.
    Based on https://github.com/DingXiaoH/RepVGG/blob/main/repvgg.py
    """
    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=3, s=1, p=1, g=1, d=1, act=True, bn=False, deploy=False):
        """Initializes Light Convolution layer with inputs, outputs & optional activation function."""
        super().__init__()
        assert k == 3 and p == 1
        self.g = g
        self.c1 = c1
        self.c2 = c2
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

        self.bn = nn.BatchNorm2d(num_features=c1) if bn and c2 == c1 and s == 1 else None
        self.conv1 = Conv(c1, c2, k, s, p=p, g=g, act=False)
        self.conv2 = Conv(c1, c2, 1, s, p=(p - k // 2), g=g, act=False)

    def forward_fuse(self, x):
        """Forward process."""
        return self.act(self.conv(x))

    def forward(self, x):
        """Forward process."""
        id_out = 0 if self.bn is None else self.bn(x)
        return self.act(self.conv1(x) + self.conv2(x) + id_out)

    def get_equivalent_kernel_bias(self):
        """Returns equivalent kernel and bias by adding 3x3 kernel, 1x1 kernel and identity kernel with their biases."""
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        kernelid, biasid = self._fuse_bn_tensor(self.bn)
        return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1) + kernelid, bias3x3 + bias1x1 + biasid

    def _pad_1x1_to_3x3_tensor(self, kernel1x1):
        """Pads a 1x1 tensor to a 3x3 tensor."""
        if kernel1x1 is None:
            return 0
        else:
            return torch.nn.functional.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, branch):
        """Generates appropriate kernels and biases for convolution by fusing branches of the neural network."""
        if branch is None:
            return 0, 0
        if isinstance(branch, Conv):
            kernel = branch.conv.weight
            running_mean = branch.bn.running_mean
            running_var = branch.bn.running_var
            gamma = branch.bn.weight
            beta = branch.bn.bias
            eps = branch.bn.eps
        elif isinstance(branch, nn.BatchNorm2d):
            if not hasattr(self, 'id_tensor'):
                input_dim = self.c1 // self.g
                kernel_value =  np.zeros((self.c1, input_dim, 3, 3), dtype=np.float32)
                for i in range(self.c1):
                    kernel_value[i, i % input_dim, 1, 1] = 1
                self.id_tensor = torch.from_numpy(kernel_value).to(branch.weight.device)
            kernel = self.id_tensor
            running_mean = branch.running_mean
            running_var = branch.running_var
            gamma = branch.weight
            beta = branch.bias
            eps = branch.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    def fuse_convs(self):
        """Combines two convolution layers into a single layer and removes unused attributes from the class."""
        if hasattr(self, 'conv'):
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv = nn.Conv2d(in_channels=self.conv1.conv.in_channels,
                              out_channels=self.conv1.conv.out_channels,
                              kernel_size=self.conv1.conv.kernel_size,
                              stride=self.conv1.conv.stride,
                              padding=self.conv1.conv.padding,
                              dilation=self.conv1.conv.dilation,
                              groups=self.conv1.conv.groups,
                              bias=True).requires_grad_(False)
        self.conv.weight.data = kernel
        self.conv.bias.data = bias
        for para in self.parameters():
            para.detach_()
        self.__delattr__('conv1')
        self.__delattr__('conv2')
        if hasattr(self, 'nm'):
            self.__delattr__('nm')
        if hasattr(self, 'bn'):
            self.__delattr__('bn')
        if hasattr(self, 'id_tensor'):
            self.__delattr__('id_tensor')


class SPDConv(nn.Module):
    # Changing the dimension of the Tensor
    def __init__(self, inc, ouc, dimension=1):
        super().__init__()
        self.d = dimension
        self.conv = Conv(inc * 4, ouc, k=3)

    def forward(self, x):
        x = torch.cat([x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]], 1)
        x = self.conv(x)
        return x

class LocalGlobalAttention(nn.Module):
    def __init__(self, output_dim, patch_size):
        super().__init__()
        self.output_dim = output_dim
        self.patch_size = patch_size
        self.mlp1 = nn.Linear(patch_size*patch_size, output_dim // 2)
        self.norm = nn.LayerNorm(output_dim // 2)
        self.mlp2 = nn.Linear(output_dim // 2, output_dim)
        self.conv = nn.Conv2d(output_dim, output_dim, kernel_size=1)
        self.prompt = torch.nn.parameter.Parameter(torch.randn(output_dim, requires_grad=True))
        self.top_down_transform = torch.nn.parameter.Parameter(torch.eye(output_dim), requires_grad=True)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        B, H, W, C = x.shape
        P = self.patch_size

        # Local branch
        local_patches = x.unfold(1, P, P).unfold(2, P, P)  # (B, H/P, W/P, P, P, C)
        local_patches = local_patches.reshape(B, -1, P*P, C)  # (B, H/P*W/P, P*P, C)
        local_patches = local_patches.mean(dim=-1)  # (B, H/P*W/P, P*P)

        local_patches = self.mlp1(local_patches)  # (B, H/P*W/P, input_dim // 2)
        local_patches = self.norm(local_patches)  # (B, H/P*W/P, input_dim // 2)
        local_patches = self.mlp2(local_patches)  # (B, H/P*W/P, output_dim)

        local_attention = F.softmax(local_patches, dim=-1)  # (B, H/P*W/P, output_dim)
        local_out = local_patches * local_attention # (B, H/P*W/P, output_dim)

        cos_sim = F.normalize(local_out, dim=-1) @ F.normalize(self.prompt[None, ..., None], dim=1)  # B, N, 1
        mask = cos_sim.clamp(0, 1)
        local_out = local_out * mask
        local_out = local_out @ self.top_down_transform

        # Restore shapes
        local_out = local_out.reshape(B, H // P, W // P, self.output_dim)  # (B, H/P, W/P, output_dim)
        local_out = local_out.permute(0, 3, 1, 2)
        local_out = F.interpolate(local_out, size=(H, W), mode='bilinear', align_corners=False)
        output = self.conv(local_out)

        return output

class Conv2d_BN(torch.nn.Sequential):
    def __init__(self, a, b, ks=1, stride=1, pad=0, dilation=1,
                 groups=1, bn_weight_init=1, resolution=-10000):
        super().__init__()
        self.add_module('c', torch.nn.Conv2d(
            a, b, ks, stride, pad, dilation, groups, bias=False))
        self.add_module('bn', torch.nn.BatchNorm2d(b))
        torch.nn.init.constant_(self.bn.weight, bn_weight_init)
        torch.nn.init.constant_(self.bn.bias, 0)

    @torch.no_grad()
    def switch_to_deploy(self):
        c, bn = self._modules.values()
        w = bn.weight / (bn.running_var + bn.eps)**0.5
        w = c.weight * w[:, None, None, None]
        b = bn.bias - bn.running_mean * bn.weight / \
            (bn.running_var + bn.eps)**0.5
        m = torch.nn.Conv2d(w.size(1) * self.c.groups, w.size(
            0), w.shape[2:], stride=self.c.stride, padding=self.c.padding, dilation=self.c.dilation, groups=self.c.groups)
        m.weight.data.copy_(w)
        m.bias.data.copy_(b)
        return m

class MLCA(nn.Module):
    def __init__(self, in_size, local_size=5, gamma = 2, b = 1,local_weight=0.5):
        super(MLCA, self).__init__()

        # ECA 计算方法
        self.local_size=local_size
        self.gamma = gamma
        self.b = b
        t = int(abs(math.log(in_size, 2) + self.b) / self.gamma)   # eca  gamma=2
        k = t if t % 2 else t + 1

        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)
        self.conv_local = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)

        self.local_weight=local_weight

        self.local_arv_pool = nn.AdaptiveAvgPool2d(local_size)
        self.global_arv_pool=nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        local_arv=self.local_arv_pool(x)
        global_arv=self.global_arv_pool(local_arv)

        b,c,m,n = x.shape
        b_local, c_local, m_local, n_local = local_arv.shape

        # (b,c,local_size,local_size) -> (b,c,local_size*local_size)-> (b,local_size*local_size,c)-> (b,1,local_size*local_size*c)
        temp_local= local_arv.view(b, c_local, -1).transpose(-1, -2).reshape(b, 1, -1)
        temp_global = global_arv.view(b, c, -1).transpose(-1, -2)

        y_local = self.conv_local(temp_local)
        y_global = self.conv(temp_global)


        # (b,c,local_size,local_size) <- (b,c,local_size*local_size)<-(b,local_size*local_size,c) <- (b,1,local_size*local_size*c)
        y_local_transpose=y_local.reshape(b, self.local_size * self.local_size,c).transpose(-1,-2).view(b,c, self.local_size , self.local_size)
        y_global_transpose = y_global.view(b, -1).transpose(-1, -2).unsqueeze(-1)

        # 反池化
        att_local = y_local_transpose.sigmoid()
        att_global = F.adaptive_avg_pool2d(y_global_transpose.sigmoid(),[self.local_size, self.local_size])
        att_all = F.adaptive_avg_pool2d(att_global*(1-self.local_weight)+(att_local*self.local_weight), [m, n])

        x=x * att_all
        return x


class RFAConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride=1):
        super().__init__()
        self.kernel_size = kernel_size

        self.get_weight = nn.Sequential(nn.AvgPool2d(kernel_size=kernel_size, padding=kernel_size // 2, stride=stride),
                                        nn.Conv2d(in_channel, in_channel * (kernel_size ** 2), kernel_size=1,
                                                  groups=in_channel, bias=False))
        self.generate_feature = nn.Sequential(
            nn.Conv2d(in_channel, in_channel * (kernel_size ** 2), kernel_size=kernel_size, padding=kernel_size // 2,
                      stride=stride, groups=in_channel, bias=False),
            nn.BatchNorm2d(in_channel * (kernel_size ** 2)),
            nn.ReLU())

        # self.conv = nn.Sequential(nn.Conv2d(in_channel, out_channel, kernel_size=kernel_size, stride=kernel_size),
        #                           nn.BatchNorm2d(out_channel),
        #                           nn.ReLU())
        self.conv = Conv(in_channel, out_channel, k=kernel_size, s=kernel_size, p=0)

    def forward(self, x):
        b, c = x.shape[0:2]
        weight = self.get_weight(x)
        h, w = weight.shape[2:]
        weighted = weight.view(b, c, self.kernel_size ** 2, h, w).softmax(2)  # b c*kernel**2,h,w ->  b c k**2 h w
        feature = self.generate_feature(x).view(b, c, self.kernel_size ** 2, h,
                                                w)  # b c*kernel**2,h,w ->  b c k**2 h w
        weighted_data = feature * weighted
        conv_data = rearrange(weighted_data, 'b c (n1 n2) h w -> b c (h n1) (w n2)', n1=self.kernel_size,
                              # b c k**2 h w ->  b c h*k w*k
                              n2=self.kernel_size)
        return self.conv(conv_data)


#
class IDCA(nn.Module):
    """
    IDCA (Inter-Dimensional Channel Attention)
    跨维度通道注意力：通过Transpose操作在B×C×HW和B×HW×C之间转换，实现空间与通道的交互
    """

    def __init__(self, ch, h_kernel_size=11, v_kernel_size=11) -> None:
        super().__init__()

        self.ch = ch

        # 空间聚合：使用AvgPool压缩空间维度
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # 全局平均池化，输出1x1

        # 降维卷积
        self.conv_reduce = nn.Conv2d(ch, ch, kernel_size=1)

        # 跨维度卷积：模拟Transpose后的空间关系
        # 水平方向卷积（对应B×C×HW中的HW维度）
        self.h_conv = nn.Conv1d(ch, ch, kernel_size=h_kernel_size,
                                padding=h_kernel_size // 2, groups=ch)

        # 垂直方向卷积（对应B×HW×C中的C维度）
        self.v_conv = nn.Conv1d(ch, ch, kernel_size=v_kernel_size,
                                padding=v_kernel_size // 2, groups=ch)

        # 升维卷积
        self.conv_expand = nn.Conv2d(ch, ch, kernel_size=1)

        # 激活函数
        self.act = nn.Sigmoid()

        # 可选：LayerNorm增强稳定性
        self.norm = nn.LayerNorm([ch, 1, 1])

    def forward(self, x):
        B, C, H, W = x.shape

        # 步骤1: 空间聚合 B×C×H×W -> B×C×1×1
        y = self.avg_pool(x)  # B×C×1×1

        # 步骤2: 降维
        y = self.conv_reduce(y)  # B×C×1×1

        # 步骤3: 模拟Transpose B×C×1×1 -> B×C×1 -> 视为B×C×HW (HW=1)
        # 实际使用1D卷积模拟跨维度交互
        y = y.view(B, C, 1)  # B×C×1

        # 步骤4: 水平卷积（在C维度上进行，模拟空间交互）
        y = y.transpose(1, 2)  # B×1×C
        y = self.h_conv(y)  # B×1×C (groups=C，每个通道独立)
        y = y.transpose(1, 2)  # B×C×1

        # 步骤5: 垂直卷积（在HW维度上进行，模拟通道交互）
        y = self.v_conv(y)  # B×C×1

        # 步骤6: 恢复形状 B×C×1 -> B×C×1×1
        y = y.view(B, C, 1, 1)

        # 步骤7: 升维
        y = self.conv_expand(y)  # B×C×1×1

        # 步骤8: 归一化与激活
        y = self.norm(y)
        attn = self.act(y)  # B×C×1×1

        # 跨维度注意力调制
        return attn * x


class Conv2d_cd(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, dilation=1, groups=1, bias=False, theta=1.0):

        super(Conv2d_cd, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                              dilation=dilation, groups=groups, bias=bias)
        self.theta = theta

    def get_weight(self):
        conv_weight = self.conv.weight
        conv_shape = conv_weight.shape
        conv_weight = Rearrange('c_in c_out k1 k2 -> c_in c_out (k1 k2)')(conv_weight)
        if conv_weight.is_cuda:
            conv_weight_cd = torch.cuda.FloatTensor(conv_shape[0], conv_shape[1], 3 * 3).fill_(0)
        else:
            conv_weight_cd = torch.FloatTensor(conv_shape[0], conv_shape[1], 3 * 3).fill_(0)
        conv_weight_cd = conv_weight_cd.to(conv_weight.dtype)
        conv_weight_cd[:, :, :] = conv_weight[:, :, :]
        conv_weight_cd[:, :, 4] = conv_weight[:, :, 4] - conv_weight[:, :, :].sum(2)
        conv_weight_cd = Rearrange('c_in c_out (k1 k2) -> c_in c_out k1 k2', k1=conv_shape[2], k2=conv_shape[3])(
            conv_weight_cd)
        return conv_weight_cd, self.conv.bias


class Conv2d_ad(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, dilation=1, groups=1, bias=False, theta=1.0):
        super(Conv2d_ad, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                              dilation=dilation, groups=groups, bias=bias)
        self.theta = theta

    def get_weight(self):
        conv_weight = self.conv.weight
        conv_shape = conv_weight.shape
        conv_weight = Rearrange('c_in c_out k1 k2 -> c_in c_out (k1 k2)')(conv_weight)
        conv_weight_ad = conv_weight - self.theta * conv_weight[:, :, [3, 0, 1, 6, 4, 2, 7, 8, 5]]
        conv_weight_ad = Rearrange('c_in c_out (k1 k2) -> c_in c_out k1 k2', k1=conv_shape[2], k2=conv_shape[3])(
            conv_weight_ad)
        return conv_weight_ad, self.conv.bias


class Conv2d_rd(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=2, dilation=1, groups=1, bias=False, theta=1.0):

        super(Conv2d_rd, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                              dilation=dilation, groups=groups, bias=bias)
        self.theta = theta

    def forward(self, x):

        if math.fabs(self.theta - 0.0) < 1e-8:
            out_normal = self.conv(x)
            return out_normal
        else:
            conv_weight = self.conv.weight
            conv_shape = conv_weight.shape
            if conv_weight.is_cuda:
                conv_weight_rd = torch.cuda.FloatTensor(conv_shape[0], conv_shape[1], 5 * 5).fill_(0)
            else:
                conv_weight_rd = torch.FloatTensor(conv_shape[0], conv_shape[1], 5 * 5).fill_(0)
            conv_weight_rd = conv_weight_rd.to(conv_weight.dtype)
            conv_weight = Rearrange('c_in c_out k1 k2 -> c_in c_out (k1 k2)')(conv_weight)
            conv_weight_rd[:, :, [0, 2, 4, 10, 14, 20, 22, 24]] = conv_weight[:, :, 1:]
            conv_weight_rd[:, :, [6, 7, 8, 11, 13, 16, 17, 18]] = -conv_weight[:, :, 1:] * self.theta
            conv_weight_rd[:, :, 12] = conv_weight[:, :, 0] * (1 - self.theta)
            conv_weight_rd = conv_weight_rd.view(conv_shape[0], conv_shape[1], 5, 5)
            out_diff = nn.functional.conv2d(input=x, weight=conv_weight_rd, bias=self.conv.bias,
                                            stride=self.conv.stride, padding=self.conv.padding, groups=self.conv.groups)

            return out_diff


class Conv2d_hd(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, dilation=1, groups=1, bias=False, theta=1.0):

        super(Conv2d_hd, self).__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                              dilation=dilation, groups=groups, bias=bias)

    def get_weight(self):
        conv_weight = self.conv.weight
        conv_shape = conv_weight.shape
        if conv_weight.is_cuda:
            conv_weight_hd = torch.cuda.FloatTensor(conv_shape[0], conv_shape[1], 3 * 3).fill_(0)
        else:
            conv_weight_hd = torch.FloatTensor(conv_shape[0], conv_shape[1], 3 * 3).fill_(0)
        conv_weight_hd = conv_weight_hd.to(conv_weight.dtype)
        conv_weight_hd[:, :, [0, 3, 6]] = conv_weight[:, :, :]
        conv_weight_hd[:, :, [2, 5, 8]] = -conv_weight[:, :, :]
        conv_weight_hd = Rearrange('c_in c_out (k1 k2) -> c_in c_out k1 k2', k1=conv_shape[2], k2=conv_shape[2])(
            conv_weight_hd)
        return conv_weight_hd, self.conv.bias


class Conv2d_vd(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, dilation=1, groups=1, bias=False):

        super(Conv2d_vd, self).__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                              dilation=dilation, groups=groups, bias=bias)

    def get_weight(self):
        conv_weight = self.conv.weight
        conv_shape = conv_weight.shape
        if conv_weight.is_cuda:
            conv_weight_vd = torch.cuda.FloatTensor(conv_shape[0], conv_shape[1], 3 * 3).fill_(0)
        else:
            conv_weight_vd = torch.FloatTensor(conv_shape[0], conv_shape[1], 3 * 3).fill_(0)
        conv_weight_vd = conv_weight_vd.to(conv_weight.dtype)
        conv_weight_vd[:, :, [0, 1, 2]] = conv_weight[:, :, :]
        conv_weight_vd[:, :, [6, 7, 8]] = -conv_weight[:, :, :]
        conv_weight_vd = Rearrange('c_in c_out (k1 k2) -> c_in c_out k1 k2', k1=conv_shape[2], k2=conv_shape[2])(
            conv_weight_vd)
        return conv_weight_vd, self.conv.bias


class DEConv(nn.Module):
    def __init__(self, dim):
        super(DEConv, self).__init__()
        self.conv1_1 = Conv2d_cd(dim, dim, 3, bias=True)
        self.conv1_2 = Conv2d_hd(dim, dim, 3, bias=True)
        self.conv1_3 = Conv2d_vd(dim, dim, 3, bias=True)
        self.conv1_4 = Conv2d_ad(dim, dim, 3, bias=True)
        self.conv1_5 = nn.Conv2d(dim, dim, 3, padding=1, bias=True)

        self.bn = nn.BatchNorm2d(dim)
        self.act = Conv.default_act

    def forward(self, x):
        if hasattr(self, 'conv1_1'):
            w1, b1 = self.conv1_1.get_weight()
            w2, b2 = self.conv1_2.get_weight()
            w3, b3 = self.conv1_3.get_weight()
            w4, b4 = self.conv1_4.get_weight()
            w5, b5 = self.conv1_5.weight, self.conv1_5.bias

            w = w1 + w2 + w3 + w4 + w5
            b = b1 + b2 + b3 + b4 + b5
            res = nn.functional.conv2d(input=x, weight=w, bias=b, stride=1, padding=1, groups=1)
        else:
            res = self.conv1_5(x)

        if hasattr(self, 'bn'):
            res = self.bn(res)

        return self.act(res)

    def switch_to_deploy(self):
        w1, b1 = self.conv1_1.get_weight()
        w2, b2 = self.conv1_2.get_weight()
        w3, b3 = self.conv1_3.get_weight()
        w4, b4 = self.conv1_4.get_weight()
        w5, b5 = self.conv1_5.weight, self.conv1_5.bias

        self.conv1_5.weight = torch.nn.Parameter(w1 + w2 + w3 + w4 + w5)
        self.conv1_5.bias = torch.nn.Parameter(b1 + b2 + b3 + b4 + b5)

        del self.conv1_1
        del self.conv1_2
        del self.conv1_3
        del self.conv1_4

        # self.conv1_5 = fuse_conv_and_bn(self.conv1_5, self.bn)
        # del self.bn


class WCSA(nn.Module):
    """
    Window Convolutional Spatial Attention (WCSA)
    用于HAGF的Local和Gocal分支，实现分层窗口空间注意力
    """

    def __init__(self, dim, k_size=7):
        super().__init__()

        self.k_size = k_size
        self.dim = dim

        # 分层分解的大核卷积：先小核再扩张，模拟窗口注意力
        if k_size == 7:
            # 第一层：3x3 局部窗口
            self.conv_local_h = nn.Conv2d(dim, dim, kernel_size=(1, 3), stride=1, padding=(0, 1), groups=dim)
            self.conv_local_v = nn.Conv2d(dim, dim, kernel_size=(3, 1), stride=1, padding=(1, 0), groups=dim)
            # 第二层：扩张卷积扩大感受野
            self.conv_spatial_h = nn.Conv2d(dim, dim, kernel_size=(1, 3), stride=1, padding=(0, 2), groups=dim,
                                            dilation=2)
            self.conv_spatial_v = nn.Conv2d(dim, dim, kernel_size=(3, 1), stride=1, padding=(2, 0), groups=dim,
                                            dilation=2)

        elif k_size == 11:
            self.conv_local_h = nn.Conv2d(dim, dim, kernel_size=(1, 3), stride=1, padding=(0, 1), groups=dim)
            self.conv_local_v = nn.Conv2d(dim, dim, kernel_size=(3, 1), stride=1, padding=(1, 0), groups=dim)
            self.conv_spatial_h = nn.Conv2d(dim, dim, kernel_size=(1, 5), stride=1, padding=(0, 4), groups=dim,
                                            dilation=2)
            self.conv_spatial_v = nn.Conv2d(dim, dim, kernel_size=(5, 1), stride=1, padding=(4, 0), groups=dim,
                                            dilation=2)

        elif k_size == 23:
            self.conv_local_h = nn.Conv2d(dim, dim, kernel_size=(1, 5), stride=1, padding=(0, 2), groups=dim)
            self.conv_local_v = nn.Conv2d(dim, dim, kernel_size=(5, 1), stride=1, padding=(2, 0), groups=dim)
            self.conv_spatial_h = nn.Conv2d(dim, dim, kernel_size=(1, 7), stride=1, padding=(0, 9), groups=dim,
                                            dilation=3)
            self.conv_spatial_v = nn.Conv2d(dim, dim, kernel_size=(7, 1), stride=1, padding=(9, 0), groups=dim,
                                            dilation=3)

        elif k_size == 35:
            self.conv_local_h = nn.Conv2d(dim, dim, kernel_size=(1, 5), stride=1, padding=(0, 2), groups=dim)
            self.conv_local_v = nn.Conv2d(dim, dim, kernel_size=(5, 1), stride=1, padding=(2, 0), groups=dim)
            self.conv_spatial_h = nn.Conv2d(dim, dim, kernel_size=(1, 11), stride=1, padding=(0, 15), groups=dim,
                                            dilation=3)
            self.conv_spatial_v = nn.Conv2d(dim, dim, kernel_size=(11, 1), stride=1, padding=(15, 0), groups=dim,
                                            dilation=3)

        elif k_size == 41:
            self.conv_local_h = nn.Conv2d(dim, dim, kernel_size=(1, 5), stride=1, padding=(0, 2), groups=dim)
            self.conv_local_v = nn.Conv2d(dim, dim, kernel_size=(5, 1), stride=1, padding=(2, 0), groups=dim)
            self.conv_spatial_h = nn.Conv2d(dim, dim, kernel_size=(1, 13), stride=1, padding=(0, 18), groups=dim,
                                            dilation=3)
            self.conv_spatial_v = nn.Conv2d(dim, dim, kernel_size=(13, 1), stride=1, padding=(18, 0), groups=dim,
                                            dilation=3)

        elif k_size == 53:
            self.conv_local_h = nn.Conv2d(dim, dim, kernel_size=(1, 5), stride=1, padding=(0, 2), groups=dim)
            self.conv_local_v = nn.Conv2d(dim, dim, kernel_size=(5, 1), stride=1, padding=(2, 0), groups=dim)
            self.conv_spatial_h = nn.Conv2d(dim, dim, kernel_size=(1, 17), stride=1, padding=(0, 24), groups=dim,
                                            dilation=3)
            self.conv_spatial_v = nn.Conv2d(dim, dim, kernel_size=(17, 1), stride=1, padding=(24, 0), groups=dim,
                                            dilation=3)

        # 通道压缩，生成空间注意力图
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)

        # 可选：添加LayerNorm增强稳定性
        self.norm = nn.BatchNorm2d(dim)

    def forward(self, x):
        identity = x

        # 分层窗口卷积：局部窗口 -> 扩张空间
        attn = self.conv_local_h(x)
        attn = self.conv_local_v(attn)
        attn = self.conv_spatial_h(attn)
        attn = self.conv_spatial_v(attn)

        # 投影生成注意力权重
        attn = self.proj(attn)
        attn = self.norm(attn)

        # 残差连接 + 空间注意力调制
        return identity * attn


class HAGF(nn.Module):
    # 改进的层级注意力融合块
    def __init__(self, inc, ouc, group=False):
        super(HAGF, self).__init__()
        ch_1, ch_2 = inc
        hidc = ouc // 2

        # 局部和全局注意力模块
        self.lgb1_local = LSKA(hidc)
        self.lgb1_global = LSKA(hidc)
        self.lgb2_local = LSKA(hidc)
        self.lgb2_global = LSKA(hidc)

        # 特征映射
        self.W_x1 = Conv(ch_1, hidc, 1, act=False)
        self.W_x2 = Conv(ch_2, hidc, 1, act=False)

        # 改进的特征融合模块
        self.fusion_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidc * 2, hidc * 2, 1),
            nn.Sigmoid()
        )
        self.fusion_conv = Conv(hidc * 2, hidc, 3, act=False)

        # 注意力增强模块
        self.channel_attention = Channel_Transposed_Attention(hidc * 2)

        # 特征压缩和增强
        self.conv_squeeze = Conv(ouc, ouc, 1)

        # DE卷积保持空间细节
        self.rep_conv = DEConv(ouc)
        self.conv_final = Conv(ouc, ouc, 1)

        # 残差连接权重
        self.residual_weight = nn.Parameter(torch.ones(1))

    def forward(self, inputs):
        x1, x2 = inputs

        # 调整x1和x2到相同的空间尺寸
        if x1.shape[2:] != x2.shape[2:]:
            # 将x1下采样到x2的尺寸
            x1_resized = F.interpolate(x1, size=x2.shape[2:], mode='bilinear', align_corners=False)
            W_x1 = self.W_x1(x1_resized)
            W_x2 = self.W_x2(x2)
        else:
            W_x1 = self.W_x1(x1)
            W_x2 = self.W_x2(x2)

        # 层级注意力特征提取
        lgb11 = self.lgb1_local(W_x1)
        lgb12 = self.lgb1_global(W_x1)
        lgb21 = self.lgb2_local(W_x2)
        lgb22 = self.lgb2_global(W_x2)

        # 特征融合
        if lgb11.shape[2:] != lgb21.shape[2:]:
            lgb11 = F.interpolate(lgb11, size=lgb21.shape[2:], mode='bilinear', align_corners=False)
            lgb12 = F.interpolate(lgb12, size=lgb22.shape[2:], mode='bilinear', align_corners=False)

        x1_feat = torch.cat([lgb11, lgb12], dim=1)
        x2_feat = torch.cat([lgb21, lgb22], dim=1)

        # 如果x1_feat和x2_feat尺寸不同，需要调整到相同尺寸
        if x1_feat.shape[2:] != x2_feat.shape[2:]:
            x1_feat = F.interpolate(x1_feat, size=x2_feat.shape[2:], mode='bilinear', align_corners=False)

        # 应用通道注意力
        fused_feat = x1_feat + x2_feat
        fused_feat = self.channel_attention(fused_feat)

        # 门控融合
        gate = self.fusion_gate(fused_feat)
        fused_feat = fused_feat * gate
        fused_feat = self.fusion_conv(fused_feat)

        # 与基础融合特征结合
        bp = W_x1 + W_x2 if W_x1.shape[2:] == W_x2.shape[2:] else \
            F.interpolate(W_x1, size=W_x2.shape[2:], mode='bilinear', align_corners=False) + W_x2

        # 组合所有特征
        final_feat = torch.cat([fused_feat, bp], dim=1)
        squeezed_feat = self.conv_squeeze(final_feat)

        # 上采样到x1的尺寸
        if squeezed_feat.shape[2:] != x1.shape[2:]:
            squeezed_feat = F.interpolate(squeezed_feat, size=x1.shape[2:], mode='bilinear', align_corners=False)

        # DE卷积处理
        rep_feat = self.rep_conv(squeezed_feat)

        # 残差连接
        output = self.conv_final(rep_feat) + squeezed_feat * self.residual_weight

        return output

if __name__ == '__main__':
    RED, GREEN, BLUE, YELLOW, ORANGE, RESET = "\033[91m", "\033[92m", "\033[94m", "\033[93m", "\033[38;5;208m", "\033[0m"
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    batch_size, channel_1, channel_2, height, width = 1, 32, 16, 32, 32
    ouc_channel = 64
    inputs_1 = torch.randn((batch_size, channel_1, height * 2, width * 2)).to(device)
    inputs_2 = torch.randn((batch_size, channel_2, height, width)).to(device)

    module = HAGF([channel_1, channel_2], ouc_channel).to(device)

    outputs = module([inputs_1, inputs_2])
    print(GREEN + f'inputs1.size:{inputs_1.size()} inputs2.size:{inputs_2.size()} outputs.size:{outputs.size()}' + RESET)

    print(ORANGE)
    flops, macs, _ = calculate_flops(model=module,
                                     args=[[inputs_1, inputs_2]],
                                     output_as_string=True,
                                     output_precision=4,
                                     print_detailed=True)
    print(RESET)