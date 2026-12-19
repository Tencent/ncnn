# Copyright 2022 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from packaging import version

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

class Functional(nn.Module):
    def forward(self, x, offset, weight, bias, mask):
        a = torchvision.ops.deform_conv2d(x, offset, weight, bias)
        b = torchvision.ops.deform_conv2d(x, offset, weight, bias, mask=mask)
        return a, b

class OffsetGroups(nn.Module):
    def __init__(self):
        super(OffsetGroups, self).__init__()
        self.conv0 = torchvision.ops.DeformConv2d(4, 5, 3, bias=False)
        self.conv1 = torchvision.ops.DeformConv2d(4, 5, 3)

    def forward(self, x, offset, mask):
        return self.conv0(x, offset), self.conv1(x, offset, mask)

def test_functional():
    import os

    net = Functional().eval()
    inputs = (torch.rand(1, 4, 8, 8), torch.rand(1, 18, 6, 6), torch.rand(4, 2, 3, 3), torch.rand(4), torch.rand(1, 9, 6, 6))
    ep = torch.export.export(net, inputs)
    torch.export.save(ep, "test_torchvision_deform_conv2d.pt2")
    if os.system("../../src/pnnx test_torchvision_deform_conv2d.pt2 optlevel=0") != 0:
        return False

    import test_torchvision_deform_conv2d_pnnx
    a = net(*inputs)
    b = test_torchvision_deform_conv2d_pnnx.Model().eval()(*inputs)
    if len(a) != len(b):
        return False
    for ref, out in zip(a, b):
        if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
            return False

    # weight groups and offset groups are independent
    net = OffsetGroups().eval()
    inputs = (torch.rand(1, 4, 8, 8), torch.rand(1, 36, 6, 6), torch.rand(1, 18, 6, 6))
    ep = torch.export.export(net, inputs)
    torch.export.save(ep, "test_deformconv2d_offset_groups.pt2")
    if os.system("../../src/pnnx test_deformconv2d_offset_groups.pt2 fp16=0") != 0:
        return False

    import test_deformconv2d_offset_groups_pnnx
    a = net(*inputs)
    b = test_deformconv2d_offset_groups_pnnx.Model().eval()(*inputs)
    if len(a) != len(b):
        return False
    for ref, out in zip(a, b):
        if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
            return False
    with open("test_deformconv2d_offset_groups.ncnn.param") as f:
        if any(line.startswith("DeformableConv2D ") for line in f):
            return False

    net = torchvision.ops.DeformConv2d(4, 4, 3, bias=False).eval()
    torch.manual_seed(0)
    inputs = (torch.rand(1, 4, 8, 8), torch.rand(1, 18, 6, 6))
    ep = torch.export.export(net, inputs)
    torch.export.save(ep, "test_torchvision_DeformConv2d_nobias.pt2")
    if os.system("../../src/pnnx test_torchvision_DeformConv2d_nobias.pt2 fp16=0") != 0:
        return False

    import test_torchvision_DeformConv2d_nobias_ncnn
    with open("test_torchvision_DeformConv2d_nobias.ncnn.param") as f:
        if not any(line.startswith("DeformableConv2D ") and "5=0" in line.split() for line in f):
            return False
    a = net(*inputs)
    b = test_torchvision_DeformConv2d_nobias_ncnn.test_inference()
    return a.shape == b.shape and torch.allclose(a, b, 1e-4, 1e-4)

def test():
    net = Model().half().float()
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
        if os.system("../../src/pnnx test_torchvision_DeformConv2d.pt inputshape=[1,12,64,64]") != 0:
            return False

        # ncnn inference
        import test_torchvision_DeformConv2d_ncnn
        b0, b1 = test_torchvision_DeformConv2d_ncnn.test_inference()

        if a0.shape != b0.shape or a1.shape != b1.shape:
            return False
        if not (torch.allclose(a0, b0, 1e-4, 1e-4) and torch.allclose(a1, b1, 1e-4, 1e-4)):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        if not test_functional():
            return False

        # export exported program
        ep = torch.export.export(net, (x,))
        torch.export.save(ep, "test_torchvision_DeformConv2d_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_torchvision_DeformConv2d_export.pt2 inputshape=[1,12,64,64]") != 0:
            return False

        # ncnn inference
        import test_torchvision_DeformConv2d_export_ncnn
        b0, b1 = test_torchvision_DeformConv2d_export_ncnn.test_inference()

        if a0.shape != b0.shape or a1.shape != b1.shape:
            return False
        if not (torch.allclose(a0, b0, 1e-4, 1e-4) and torch.allclose(a1, b1, 1e-4, 1e-4)):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
