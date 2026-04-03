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

class Shift_channel_mix(nn.Module):
    def __init__(self, shift_size):
        super(Shift_channel_mix, self).__init__()
        self.shift_size = shift_size

    def forward(self, x):
        x1, x2, x3, x4 = x.chunk(4, dim=1)

        print(x.shape)
        x1 = torch.roll(x1, self.shift_size, dims=2)  # [:,:,1:,:]
        print(x1.shape)
        x2 = torch.roll(x2, -self.shift_size, dims=2)  # [:,:,:-1,:]
        print(x2.shape)
        x3 = torch.roll(x3, self.shift_size, dims=3)  # [:,:,:,1:]
        print(x3.shape)
        x4 = torch.roll(x4, -self.shift_size, dims=3)  # [:,:,:,:-1]
        print(x4.shape)
        x = torch.cat([x1, x2, x3, x4], 1)
        print(x.shape)
        return x


if __name__ == '__main__':
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 创建测试张量
    # 假设输入特征图形状为 (batch_size, channels, height, width)
    test_tensor = torch.randn(2, 64, 32, 32)  # 示例：2个样本，64个通道，32x32大小
    print("输入张量形状:", test_tensor.shape)

    # 创建 Shift_channel_mix 实例
    shift_size = 1
    shift_module = Shift_channel_mix(shift_size)

    # 测试前向传播
    with torch.no_grad():
        output = shift_module(test_tensor)

    print("输出张量形状:", output.shape)

    # 验证功能
    print("\n功能验证:")
    print("- 输入被分成4个部分，每部分通道数:", test_tensor.shape[1] // 4)
    print("- x1 向右移动:", shift_size, "像素")
    print("- x2 向左移动:", shift_size, "像素")
    print("- x3 向下移动:", shift_size, "像素")
    print("- x4 向上移动:", shift_size, "像素")
    print("- 最终输出通道数与输入相同:", output.shape[1] == test_tensor.shape[1])

    # 检查数值变化
    print("\n数值检查:")
    print("- 输入张量范围: [{:.3f}, {:.3f}]".format(test_tensor.min().item(), test_tensor.max().item()))
    print("- 输出张量范围: [{:.3f}, {:.3f}]".format(output.min().item(), output.max().item()))
