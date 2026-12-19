# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
from packaging import version
import torch.nn as nn
import torch.nn.functional as F
import torchvision

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.conv_0 = nn.Conv2d(in_channels=12, out_channels=2*3*3, kernel_size=3)
        self.conv_1 = torchvision.ops.DeformConv2d(in_channels=12, out_channels=16, kernel_size=3)

        self.conv_2 = nn.Conv2d(in_channels=12, out_channels=3*3, kernel_size=3)
        self.conv_3 = torchvision.ops.DeformConv2d(in_channels=12, out_channels=16, kernel_size=3)

    def forward(self, x):
        offset = self.conv_0(x)
        x1 = self.conv_1(x, offset)

        mask = F.sigmoid(self.conv_2(x))
        x2 = self.conv_3(x, offset, mask)
        return x1, x2

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 12, 64, 64)

    a0, a1 = net(x)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, x)
        mod.save("test_torchvision_DeformConv2d.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_torchvision_DeformConv2d.pt inputshape=[1,12,64,64]") != 0:
            return False

        # pnnx inference
        import test_torchvision_DeformConv2d_pnnx
        b0, b1 = test_torchvision_DeformConv2d_pnnx.test_inference()

        if not (torch.equal(a0, b0) and torch.equal(a1, b1)):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x,))
        torch.export.save(ep, "test_torchvision_DeformConv2d_export.pt2")

        # exported program to pnnx
        if os.system("../src/pnnx test_torchvision_DeformConv2d_export.pt2 inputshape=[1,12,64,64]") != 0:
            return False

        # pnnx inference
        import test_torchvision_DeformConv2d_export_pnnx
        b0, b1 = test_torchvision_DeformConv2d_export_pnnx.test_inference()

        if not (torch.equal(a0, b0) and torch.equal(a1, b1)):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
