import os, sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../../../..')

import warnings

warnings.filterwarnings('ignore')
from calflops import calculate_flops

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce


class RCA(nn.Module):
    def __init__(self, inp, kernel_size=1, ratio=2, band_kernel_size=11, dw_size=(1, 1), padding=(0, 0), stride=1,
                 square_kernel_size=3, relu=True):
        super(RCA, self).__init__()
        self.dwconv_hw = nn.Conv2d(inp, inp, square_kernel_size, padding=square_kernel_size // 2, groups=inp)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        gc = inp // ratio
        self.excite = nn.Sequential(
            nn.Conv2d(inp, gc, kernel_size=(1, band_kernel_size), padding=(0, band_kernel_size // 2), groups=gc),
            nn.BatchNorm2d(gc),
            nn.ReLU(inplace=True),
            nn.Conv2d(gc, inp, kernel_size=(band_kernel_size, 1), padding=(band_kernel_size // 2, 0), groups=gc),
            nn.Sigmoid()
        )

    def sge(self, x):
        # [N, D, C, 1]
        x_h = self.pool_h(x)
        x_w = self.pool_w(x)
        x_gather = x_h + x_w  # .repeat(1,1,1,x_w.shape[-1])
        ge = self.excite(x_gather)  # [N, 1, C, 1]

        return ge

    def forward(self, x):
        loc = self.dwconv_hw(x)
        att = self.sge(x)
        out = att * loc

        return out


if __name__ == '__main__':
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 创建测试张量
    # 假设输入特征图形状为 (batch_size, channels, height, width)
    test_tensor = torch.randn(2, 64, 32, 32)  # 示例：2个样本，64个通道，32x32大小
    print("输入张量形状:", test_tensor.shape)

    # 创建 RCA 实例
    rca_module = RCA(inp=64, square_kernel_size=3, band_kernel_size=11, ratio=2)

    # 测试前向传播
    with torch.no_grad():
        output = rca_module(test_tensor)

    print("输出张量形状:", output.shape)

    # 验证功能
    print("\n功能验证:")
    print("- 输入张量范围: [{:.3f}, {:.3f}]".format(test_tensor.min().item(), test_tensor.max().item()))
    print("- 输出张量范围: [{:.3f}, {:.3f}]".format(output.min().item(), output.max().item()))
    print("- 输入输出形状是否相同:", "是" if test_tensor.shape == output.shape else "否")

    # 检查梯度流
    print("\n梯度检查:")
    test_tensor.requires_grad_(True)
    output = rca_module(test_tensor)
    loss = output.sum()
    loss.backward()
    print("- 输入张量是否需要梯度:", test_tensor.requires_grad)
    print("- 输入张量梯度是否为空:", "否" if test_tensor.grad is not None else "是")
