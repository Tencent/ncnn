# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

def mish_forward_0(x):
    return x * F.softplus(x).tanh()

def mish_forward_1(x):
    return x.mul(torch.tanh(F.softplus(x)))

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, z, w, q):
        x = x * 2 - 1
        y = y * 2 - 1
        z = z * 2 - 1
        w = w * 2 - 1
        q = q * 2 - 1
        q = F.max_pool2d(q, 1)
        x = F.mish(x)
        y = mish_forward_0(y)
        z = mish_forward_1(z)
        w = mish_forward_1(w)
        q = F.mish(q)
        return x, y, z, w, q

def test():
    if version.parse(torch.__version__) < version.parse('1.9'):
        return True

    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(16)
    y = torch.rand(2, 16)
    z = torch.rand(3, 12, 16)
    w = torch.rand(5, 7, 9, 11)
    q = torch.rand(2, 7, 9, 11)

    a = net(x, y, z, w, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, w, q))
        mod.save("test_F_mish.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_F_mish.pt inputshape=[16],[2,16],[3,12,16],[5,7,9,11],[2,7,9,11]") != 0:
            return False

        # ncnn inference
        import test_F_mish_ncnn
        b = test_F_mish_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z, w, q))
        torch.export.save(ep, "test_F_mish_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_F_mish_export.pt2 inputshape=[16],[2,16],[3,12,16],[5,7,9,11],[2,7,9,11]") != 0:
            return False

        # ncnn inference
        import test_F_mish_export_ncnn
        b = test_F_mish_export_ncnn.test_inference()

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
