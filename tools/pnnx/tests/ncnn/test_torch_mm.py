# Copyright 2023 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, a0, a1):
        a = torch.mm(a0, a1)
        return a

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    a0 = torch.rand(23, 14)
    a1 = torch.rand(14, 35)

    a = net(a0, a1)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (a0, a1))
        mod.save("test_torch_mm.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_torch_mm.pt inputshape=[23,14],[14,35]") != 0:
            return False

        # ncnn inference
        import test_torch_mm_ncnn
        b = test_torch_mm_ncnn.test_inference()

        if a.shape != b.shape or not torch.allclose(a, b, 1e-4, 1e-4):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (a0, a1))
        torch.export.save(ep, "test_torch_mm_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_torch_mm_export.pt2 inputshape=[23,14],[14,35]") != 0:
            return False

        # ncnn inference
        import test_torch_mm_export_ncnn
        b = test_torch_mm_export_ncnn.test_inference()

        if a.shape != b.shape or not torch.allclose(a, b, 1e-4, 1e-4):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
