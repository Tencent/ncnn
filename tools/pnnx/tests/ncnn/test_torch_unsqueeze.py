# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.conv = nn.Conv2d(3, 4, 1)

    def forward(self, x, y, z, w):
        x0 = torch.unsqueeze(x, 0)
        x1 = torch.unsqueeze(x, 1)
        y0 = torch.unsqueeze(y, 1)
        y1 = torch.unsqueeze(y, -1)
        z0 = torch.unsqueeze(z, 0)
        z1 = torch.unsqueeze(z, -2)
        w = self.conv(w)
        w0 = torch.unsqueeze(w, 0)
        w1 = torch.unsqueeze(w, 1)
        w2 = torch.unsqueeze(w, -1)
        return x0, x1, y0, y1, z0, z1, w0, w1, w2

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(16)
    y = torch.rand(9, 11)
    z = torch.rand(4, 6, 7)
    w = torch.rand(2, 3, 5, 7)

    a = net(x, y, z, w)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, w))
        mod.save("test_torch_unsqueeze.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_torch_unsqueeze.pt inputshape=[16],[9,11],[4,6,7],[2,3,5,7]") != 0:
            return False

        # ncnn inference
        import test_torch_unsqueeze_ncnn
        b = test_torch_unsqueeze_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-3, 1e-3):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z, w))
        torch.export.save(ep, "test_torch_unsqueeze_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_torch_unsqueeze_export.pt2 inputshape=[16],[9,11],[4,6,7],[2,3,5,7]") != 0:
            return False

        # ncnn inference
        import test_torch_unsqueeze_export_ncnn
        b = test_torch_unsqueeze_export_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-3, 1e-3):
                return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
