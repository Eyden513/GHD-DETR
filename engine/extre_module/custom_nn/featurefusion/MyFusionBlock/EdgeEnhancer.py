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

from engine.extre_module.ultralytics_nn.conv import Conv

class EdgeEnhancer(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.out_conv = Conv(in_dim, in_dim, act=nn.Sigmoid())
        self.pool = nn.AvgPool2d(3, stride=1, padding=1)

    def forward(self, x):
        edge = self.pool(x)
        edge = x - edge
        edge = self.out_conv(edge)
        return x + edge

if __name__ == '__main__':
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 创建测试张量
    # 假设输入特征图形状为 (batch_size, channels, height, width)
    test_tensor = torch.randn(2, 64, 32, 32)  # 示例：2个样本，64个通道，32x32大小
    print("输入张量形状:", test_tensor.shape)

    # 创建 EdgeEnhancer 实例
    enhancer = EdgeEnhancer(in_dim=64)

    # 测试前向传播
    with torch.no_grad():
        output = enhancer(test_tensor)

    print("输出张量形状:", output.shape)

    # 验证功能
    print("\n功能验证:")
    print("- 输入张量范围: [{:.3f}, {:.3f}]".format(test_tensor.min().item(), test_tensor.max().item()))
    print("- 输出张量范围: [{:.3f}, {:.3f}]".format(output.min().item(), output.max().item()))
    print("- 模块是否增加了边缘信息:", "是" if not torch.equal(output, test_tensor) else "否")

    # 检查梯度流
    print("\n梯度检查:")
    test_tensor.requires_grad_(True)
    output = enhancer(test_tensor)
    loss = output.sum()
    loss.backward()
    print("- 输入张量是否需要梯度:", test_tensor.requires_grad)
    print("- 输入张量梯度是否为空:", "否" if test_tensor.grad is not None else "是")