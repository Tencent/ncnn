# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.act_0 = nn.LogSoftmax(dim=0)
        self.act_1 = nn.LogSoftmax(dim=1)
        self.act_2 = nn.LogSoftmax(dim=2)
        self.act_3 = nn.LogSoftmax(dim=-1)

    def forward(self, x, y, z, w, q):
        x = x * 2 - 1
        y = y * 2 - 1
        z = z * 2 - 1
        w = w * 2 - 1
        q = q * 2 - 1
        q = F.max_pool2d(q, 1)
        x = self.act_0(x)
        y = self.act_1(y)
        z = self.act_2(z)
        # w = self.act_3(w) TODO
        q = self.act_1(q)
        return x, y, z, w, q

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(12)
    y = torch.rand(12, 64)
    z = torch.rand(12, 24, 64)
    w = torch.rand(12, 24, 32, 64)
    q = torch.rand(2, 3, 5, 7)

    a = net(x, y, z, w, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, w, q))
        mod.save("test_nn_LogSoftmax.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_nn_LogSoftmax.pt inputshape=[12],[12,64],[12,24,64],[12,24,32,64],[2,3,5,7]") != 0:
            return False

        # ncnn inference
        import test_nn_LogSoftmax_ncnn
        b = test_nn_LogSoftmax_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z, w, q))
        torch.export.save(ep, "test_nn_LogSoftmax_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_nn_LogSoftmax_export.pt2 inputshape=[12],[12,64],[12,24,64],[12,24,32,64],[2,3,5,7]") != 0:
            return False

        # ncnn inference
        import test_nn_LogSoftmax_export_ncnn
        b = test_nn_LogSoftmax_export_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
