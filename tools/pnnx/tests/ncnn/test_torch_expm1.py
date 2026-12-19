# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, z, w):
        x = torch.expm1(x - 0.5)
        y = torch.expm1(y - 0.5)
        z = torch.expm1(z - 0.5)
        w = F.max_pool2d(w, 1)
        w = torch.expm1(w - 0.5)
        return x, y, z, w


def test():
    if version.parse(torch.__version__) < version.parse('1.8'):
        return True

    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(3, 16)
    y = torch.rand(5, 9, 11)
    z = torch.rand(8, 5, 9, 10)
    w = torch.rand(2, 3, 5, 7)

    a = net(x, y, z, w)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, w))
        mod.save("test_torch_expm1.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_torch_expm1.pt inputshape=[3,16],[5,9,11],[8,5,9,10],[2,3,5,7]") != 0:
            return False

        # ncnn inference
        import test_torch_expm1_ncnn
        b = test_torch_expm1_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z, w))
        torch.export.save(ep, "test_torch_expm1_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_torch_expm1_export.pt2 inputshape=[3,16],[5,9,11],[8,5,9,10],[2,3,5,7]") != 0:
            return False

        # ncnn inference
        import test_torch_expm1_export_ncnn
        b = test_torch_expm1_export_ncnn.test_inference()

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
