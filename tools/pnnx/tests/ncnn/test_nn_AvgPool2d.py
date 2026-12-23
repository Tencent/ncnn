# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.pool_0 = nn.AvgPool2d(kernel_size=3)
        self.pool_1 = nn.AvgPool2d(kernel_size=4, stride=2, padding=2)
        self.pool_2 = nn.AvgPool2d(kernel_size=(1,3), stride=1, padding=(0,1), ceil_mode=False, count_include_pad=True)
        self.pool_3 = nn.AvgPool2d(kernel_size=(4,5), stride=(1,2), padding=(1,2), ceil_mode=True, count_include_pad=False)
        self.pool_4 = nn.AvgPool2d(kernel_size=(5,3), stride=(2,1), padding=1, ceil_mode=False, count_include_pad=True)
        self.pool_5 = nn.AvgPool2d(kernel_size=2, stride=1, padding=0, ceil_mode=True, count_include_pad=True)
        # ceil_mode drops the last window on one axis only, a single pooling
        # layer cannot express that so the converter emits pooling and crop
        self.pool_6 = nn.AvgPool2d(kernel_size=2, stride=3, padding=0, ceil_mode=True, count_include_pad=False)

    def forward(self, x, q):
        x0 = x
        y = x.reshape(12, 128, 128)

        x = self.pool_0(x)
        x = self.pool_1(x)
        x = self.pool_2(x)
        x = self.pool_3(x)
        x = self.pool_4(x)
        x = self.pool_5(x)

        y = self.pool_0(y)
        y = self.pool_1(y)
        y = self.pool_2(y)
        y = self.pool_3(y)
        y = self.pool_4(y)
        y = self.pool_5(y)

        q = self.pool_0(q)
        q = self.pool_4(q)

        # the height window is out of range but the width window still overlaps
        m = self.pool_6(x0[:, :, :3, :4])
        # the width window is out of range but the height window still overlaps
        n = self.pool_6(x0[:, :, :4, :3])
        return x, y, q, m, n

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 12, 128, 128)
    q = torch.rand(2, 3, 16, 18)

    a = net(x, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, q))
        mod.save("test_nn_AvgPool2d.pt")

        # torchscript to pnnx
        os.system("../../src/pnnx test_nn_AvgPool2d.pt inputshape=[1,12,128,128],[2,3,16,18]")

        # ncnn inference
        import test_nn_AvgPool2d_ncnn
        b = test_nn_AvgPool2d_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export pt2
        ep = torch.export.export(net, (x, q))
        torch.export.save(ep, "test_nn_AvgPool2d_export.pt2")

        # pt2 to pnnx
        os.system("../../src/pnnx test_nn_AvgPool2d_export.pt2 inputshape=[1,12,128,128],[2,3,16,18]")

        # ncnn inference
        import test_nn_AvgPool2d_export_ncnn
        b = test_nn_AvgPool2d_export_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
                return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
