# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.pool_0 = nn.MaxPool2d(kernel_size=3)
        self.pool_1 = nn.MaxPool2d(kernel_size=4, stride=2, padding=2, dilation=1)
        self.pool_2 = nn.MaxPool2d(kernel_size=(1,3), stride=1, padding=(0,1), dilation=1, ceil_mode=False)
        self.pool_3 = nn.MaxPool2d(kernel_size=(4,5), stride=(1,2), padding=(1,2), dilation=1, ceil_mode=True)
        self.pool_4 = nn.MaxPool2d(kernel_size=(2,3), stride=1, padding=1, dilation=1, ceil_mode=False)
        self.pool_5 = nn.MaxPool2d(kernel_size=2, stride=1, padding=0, dilation=1, return_indices=True, ceil_mode=True)
        self.pool_6 = nn.MaxPool2d(kernel_size=(5,4), stride=1, padding=2, dilation=1, ceil_mode=False)
        self.pool_7 = nn.MaxPool2d(kernel_size=2, padding=1, ceil_mode=True)
        self.pool_8 = nn.MaxPool2d(kernel_size=2, ceil_mode=True)

    def forward(self, x, q):
        y = x.reshape(-1, 64, 64)

        x = self.pool_0(x)
        x = self.pool_1(x)
        x = self.pool_2(x)
        x = self.pool_3(x)
        x = self.pool_4(x)
        x, tx = self.pool_5(x)
        x = self.pool_6(x)

        y = self.pool_0(y)
        y = self.pool_1(y)
        y = self.pool_2(y)
        y = self.pool_3(y)
        y = self.pool_4(y)
        y, ty = self.pool_5(y)
        y = self.pool_6(y)

        a = self.pool_7(q[:, :, :3, :3])
        b = self.pool_8(q[:, :, :1, :1])
        c = self.pool_8(q)
        q = self.pool_0(q)
        d = self.pool_8(q)
        q = self.pool_4(q)
        return x, y, q, a, b, c, d

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 12, 64, 64)
    q = torch.rand(2, 3, 16, 18)

    a = net(x, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, q))
        mod.save("test_nn_MaxPool2d.pt")

        # torchscript to pnnx
        os.system("../../src/pnnx test_nn_MaxPool2d.pt inputshape=[1,12,64,64],[2,3,16,18] inputshape2=[2,12,64,64],[2,3,17,19]")

        # ncnn inference
        import test_nn_MaxPool2d_ncnn
        b = test_nn_MaxPool2d_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export pt2
        ep = torch.export.export(net, (x, q))
        torch.export.save(ep, "test_nn_MaxPool2d_export.pt2")

        # pt2 to pnnx
        os.system("../../src/pnnx test_nn_MaxPool2d_export.pt2 inputshape=[1,12,64,64],[2,3,16,18]")

        # ncnn inference
        import test_nn_MaxPool2d_export_ncnn
        b = test_nn_MaxPool2d_export_ncnn.test_inference()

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
