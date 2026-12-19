# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

def hardswish_forward_0(x):
    return x * F.hardsigmoid(x)

def hardswish_forward_1(x):
    return x * F.hardtanh(x + 3, 0., 6.) / 6.

def hardswish_forward_2(x):
    out = F.relu6(x + 3., True) / 6.
    return out * x

def hardswish_forward_3(x):
    return x * F.relu6(x + 3, inplace=True) / 6

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, z, w):
        x = x * 2 - 1
        y = y * 2 - 1
        z = z * 2 - 1
        w = w * 2 - 1
        x = F.hardswish(x)
        y = hardswish_forward_0(y)
        z = hardswish_forward_1(z)
        w = hardswish_forward_2(w)
        w = hardswish_forward_3(w)
        return x, y, z, w

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 16)
    y = torch.rand(12, 2, 16)
    z = torch.rand(1, 3, 12, 16)
    w = torch.rand(1, 5, 7, 9, 11)

    a = net(x, y, z, w)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, w))
        mod.save("test_F_hardswish.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_F_hardswish.pt inputshape=[1,16],[12,2,16],[1,3,12,16],[1,5,7,9,11]") != 0:
            return False

        # pnnx inference
        import test_F_hardswish_pnnx
        b = test_F_hardswish_pnnx.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x, y, z, w))
    torch.export.save(ep, "test_F_hardswish_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_F_hardswish_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_F_hardswish_export_pnnx
    c = test_F_hardswish_export_pnnx.test_inference()

    if len(a) != len(c):
        return False
    for a0, c0 in zip(a, c):
        if a0.shape != c0.shape or not torch.allclose(a0, c0, 1e-4, 1e-4):
            return False
    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
