# Copyright 2022 Xiaomi Corp.   (author: Fangjun Kuang)
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, z, w, q):
        x0 = F.glu(x, dim=0)

        y0 = F.glu(y, dim=0)
        y1 = F.glu(y, dim=1)

        z0 = F.glu(z, dim=0)
        z1 = F.glu(z, dim=1)
        z2 = F.glu(z, dim=2)
        z3 = F.glu(z, dim=-1)

        w0 = F.glu(w, dim=0)
        w1 = F.glu(w, dim=1)
        w2 = F.glu(w, dim=2)
        w3 = F.glu(w, dim=3)
        w4 = F.glu(w, dim=-1)
        q = F.max_pool2d(q, 1)
        q0 = F.glu(q, dim=1)
        q1 = F.glu(q, dim=-1)
        return x0, y0, y1, z0, z1, z2, z3, w0, w1, w2, w3, w4, q0, q1

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(18)
    y = torch.rand(12, 16)
    z = torch.rand(24, 28, 34)
    w = torch.rand(8, 10, 12, 14)
    q = torch.rand(2, 4, 6, 8)

    a = net(x, y, z, w, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, w, q))
        mod.save("test_F_glu.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_F_glu.pt inputshape=[18],[12,16],[24,28,34],[8,10,12,14],[2,4,6,8]") != 0:
            return False

        # ncnn inference
        import test_F_glu_ncnn
        b = test_F_glu_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z, w, q))
        torch.export.save(ep, "test_F_glu_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_F_glu_export.pt2 inputshape=[18],[12,16],[24,28,34],[8,10,12,14],[2,4,6,8]") != 0:
            return False

        # ncnn inference
        import test_F_glu_export_ncnn
        b = test_F_glu_export_ncnn.test_inference()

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
