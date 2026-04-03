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

class Conv_Extra(nn.Module):
    def __init__(self, channel):
        super(Conv_Extra, self).__init__()
        self.block = nn.Sequential(Conv(channel, 64, 1),
                                   Conv(64, 64, 3),
                                   Conv(64, channel, 1, act=False))
    def forward(self, x):
        out = self.block(x)
        return out

class Scharr(nn.Module):
    def __init__(self, channel):
        super(Scharr, self).__init__()
        self.act = nn.ReLU()
        # 定义Scharr滤波器
        scharr_x = torch.tensor([[-3., 0., 3.], [-10., 0., 10.], [-3., 0., 3.]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        scharr_y = torch.tensor([[-3., -10., -3.], [0., 0., 0.], [3., 10., 3.]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        self.conv_x = nn.Conv2d(channel, channel, kernel_size=3, padding=1, groups=channel, bias=False)
        self.conv_y = nn.Conv2d(channel, channel, kernel_size=3, padding=1, groups=channel, bias=False)
        # 将Sobel滤波器分配给卷积层
        self.conv_x.weight.data = scharr_x.repeat(channel, 1, 1, 1)
        self.conv_y.weight.data = scharr_y.repeat(channel, 1, 1, 1)
        self.norm = nn.BatchNorm2d(channel)
        self.conv_extra = Conv_Extra(channel)

    def forward(self, x):
        # show_feature(x)
        # 应用卷积操作
        edges_x = self.conv_x(x)
        edges_y = self.conv_y(x)
        # 计算边缘和高斯分布强度（可以选择不同的方式进行融合，这里使用平方和开根号）
        scharr_edge = torch.sqrt(edges_x ** 2 + edges_y ** 2)
        scharr_edge = self.act(self.norm(scharr_edge))
        out = self.conv_extra(x + scharr_edge)
        # show_feature(out)

        return out

if __name__ == '__main__':
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 创建测试张量
    # 假设输入特征图形状为 (batch_size, channels, height, width)
    test_tensor = torch.randn(2, 64, 32, 32)  # 示例：2个样本，64个通道，32x32大小
    print("输入张量形状:", test_tensor.shape)

    # 创建 Scharr 实例
    # 注意：Scharr 类的构造函数参数是 'channel' 而不是 'in_dim'
    enhancer = Scharr(channel=64)

    # 测试前向传播
    with torch.no_grad():
        output = enhancer(test_tensor)

    print("输出张量形状:", output.shape)

    # 验证功能
    print("\n功能验证:")
    print("- 输入张量范围: [{:.3f}, {:.3f}]".format(test_tensor.min().item(), test_tensor.max().item()))
    print("- 输出张量范围: [{:.3f}, {:.3f}]".format(output.min().item(), output.max().item()))
    print("- 模块是否处理了输入特征:", "是" if not torch.equal(output, test_tensor) else "否")


