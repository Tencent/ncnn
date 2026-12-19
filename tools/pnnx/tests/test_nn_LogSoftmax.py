# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.act_0 = nn.LogSoftmax(dim=1)
        self.act_1 = nn.LogSoftmax(dim=1)
        self.act_2 = nn.LogSoftmax(dim=0)
        self.act_3 = nn.LogSoftmax(dim=2)

    def forward(self, x, y, z, w):
        x = x * 2 - 1
        y = y * 2 - 1
        z = z * 2 - 1
        w = w * 2 - 1
        x = self.act_0(x)
        y = self.act_1(y)
        z = self.act_2(z)
        w = self.act_3(w)
        return x, y, z, w

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 12)
    y = torch.rand(1, 12, 64)
    z = torch.rand(1, 12, 24, 64)
    w = torch.rand(1, 12, 24, 32, 64)

    a0, a1, a2, a3 = net(x, y, z, w)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, w))
        mod.save("test_nn_LogSoftmax.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_nn_LogSoftmax.pt inputshape=[1,12],[1,12,64],[1,12,24,64],[1,12,24,32,64]") != 0:
            return False

        # pnnx inference
        import test_nn_LogSoftmax_pnnx
        b0, b1, b2, b3 = test_nn_LogSoftmax_pnnx.test_inference()

        if not (torch.equal(a0, b0) and torch.equal(a1, b1) and torch.equal(a2, b2) and torch.equal(a3, b3)):
            return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x, y, z, w))
    torch.export.save(ep, "test_nn_LogSoftmax_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_nn_LogSoftmax_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_nn_LogSoftmax_export_pnnx
    c0, c1, c2, c3 = test_nn_LogSoftmax_export_pnnx.test_inference()

    return torch.equal(a0, c0) and torch.equal(a1, c1) and torch.equal(a2, c2) and torch.equal(a3, c3)

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
