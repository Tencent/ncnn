# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.w3 = nn.Parameter(torch.rand(16))
        self.b3 = nn.Parameter(torch.rand(16))
        self.w4 = nn.Parameter(torch.rand(12))
        self.b4 = nn.Parameter(torch.rand(12))
        self.w5 = nn.Parameter(torch.rand(32))
        self.b5 = nn.Parameter(torch.rand(32))

    def forward(self, x, y, z, q):
        x = F.group_norm(x, 4, self.w3, self.b3)
        y = F.group_norm(y, 6, self.w4, self.b4)
        z = F.group_norm(z, 8, self.w5, self.b5, eps=1e-2)
        q = F.group_norm(q, 8, self.w5, self.b5, eps=1e-2)
        return x, y, z, q

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 16)
    y = torch.rand(1, 12, 16)
    z = torch.rand(1, 32, 12, 16)
    q = torch.rand(2, 32, 12, 16)

    a = net(x, y, z, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, q))
        mod.save("test_F_group_norm.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_F_group_norm.pt inputshape=[1,16],[1,12,16],[1,32,12,16],[2,32,12,16]") != 0:
            return False

        # ncnn inference
        import test_F_group_norm_ncnn
        b = test_F_group_norm_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z, q))
        torch.export.save(ep, "test_F_group_norm_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_F_group_norm_export.pt2 inputshape=[1,16],[1,12,16],[1,32,12,16],[2,32,12,16]") != 0:
            return False

        # ncnn inference
        import test_F_group_norm_export_ncnn
        b = test_F_group_norm_export_ncnn.test_inference()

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
