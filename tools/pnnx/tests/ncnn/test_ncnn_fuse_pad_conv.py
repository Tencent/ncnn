# Copyright 2025 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.conv_0 = nn.Conv2d(in_channels=3, out_channels=12, kernel_size=2, padding=1)
        self.conv_1 = nn.Conv2d(in_channels=12, out_channels=12, kernel_size=5, groups=12)
        self.conv_2 = nn.Conv2d(in_channels=12, out_channels=4, kernel_size=3, padding=2, groups=2)

    def forward(self, x, y):
        x = F.pad(x, (2,0), mode='constant', value=0)
        x = self.conv_0(x)
        x = F.pad(x, (3,4), mode='constant', value=2.3)
        x = self.conv_1(x)
        x = F.pad(x, (0,1), mode='constant', value=1)
        x = self.conv_2(x)
        y = F.pad(y, (2,0), mode='constant', value=0)
        y = self.conv_0(y)
        y = F.pad(y, (3,4), mode='constant', value=2.3)
        y = self.conv_1(y)
        y = F.pad(y, (0,1), mode='constant', value=1)
        y = self.conv_2(y)
        return x, y

def test():
    net = Model().half().float()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 3, 30, 30)
    y = torch.rand(2, 3, 30, 30)

    a = net(x, y)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y))
        mod.save("test_ncnn_fuse_pad_conv.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_ncnn_fuse_pad_conv.pt inputshape=[1,3,30,30],[2,3,30,30]") != 0:
            return False

        # ncnn inference
        import test_ncnn_fuse_pad_conv_ncnn
        b = test_ncnn_fuse_pad_conv_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-3, 1e-3):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y))
        torch.export.save(ep, "test_ncnn_fuse_pad_conv_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_ncnn_fuse_pad_conv_export.pt2 inputshape=[1,3,30,30],[2,3,30,30]") != 0:
            return False

        # ncnn inference
        import test_ncnn_fuse_pad_conv_export_ncnn
        b = test_ncnn_fuse_pad_conv_export_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-3, 1e-3):
                return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
