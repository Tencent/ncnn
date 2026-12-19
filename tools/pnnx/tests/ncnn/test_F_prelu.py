# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.w4 = nn.Parameter(torch.rand(16))
        self.w5 = nn.Parameter(torch.rand(2))
        self.w6 = nn.Parameter(torch.rand(3))
        self.w7 = nn.Parameter(torch.rand(5))

    def forward(self, x, y, z, w, q):
        x = x * 2 - 1
        y = y * 2 - 1
        z = z * 2 - 1
        w = w * 2 - 1
        q = q * 2 - 1
        x = F.prelu(x, self.w4)
        y = F.prelu(y, self.w5)
        z = F.prelu(z, self.w6)
        w = F.prelu(w, self.w7)
        q = F.prelu(q, self.w7)
        return x, y, z, w, q

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 16)
    y = torch.rand(1, 2, 16)
    z = torch.rand(1, 3, 12, 16)
    w = torch.rand(1, 5, 7, 9, 11)
    q = torch.rand(2, 5, 7, 9)

    a = net(x, y, z, w, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, w, q))
        mod.save("test_F_prelu.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_F_prelu.pt inputshape=[1,16],[1,2,16],[1,3,12,16],[1,5,7,9,11],[2,5,7,9]") != 0:
            return False

        # ncnn inference
        import test_F_prelu_ncnn
        b = test_F_prelu_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z, w, q))
        torch.export.save(ep, "test_F_prelu_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_F_prelu_export.pt2 inputshape=[1,16],[1,2,16],[1,3,12,16],[1,5,7,9,11],[2,5,7,9]") != 0:
            return False

        # ncnn inference
        import test_F_prelu_export_ncnn
        b = test_F_prelu_export_ncnn.test_inference()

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
