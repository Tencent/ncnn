# Copyright 2023 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, z):
        x = torch.diag(x, -1)
        y = torch.diag(y, 0)
        z = torch.diag(z, 3)
        return x, y, z

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(7)
    y = torch.rand(5, 5)
    z = torch.rand(4, 8)

    a = net(x, y, z)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z))
        mod.save("test_torch_diag.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_torch_diag.pt inputshape=[7],[5,5],[4,8]") != 0:
            return False

        # ncnn inference
        import test_torch_diag_ncnn
        b = test_torch_diag_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if not torch.equal(ref, out):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z))
        torch.export.save(ep, "test_torch_diag_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_torch_diag_export.pt2 inputshape=[7],[5,5],[4,8]") != 0:
            return False

        # ncnn inference
        import test_torch_diag_export_ncnn
        b = test_torch_diag_export_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if not torch.equal(ref, out):
                return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
