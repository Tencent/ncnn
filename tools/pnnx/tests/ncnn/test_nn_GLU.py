# Copyright 2022 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.act_0 = nn.GLU(dim=0)
        self.act_1 = nn.GLU(dim=1)
        self.act_2 = nn.GLU(dim=2)
        self.act_3 = nn.GLU(dim=-1)
        self.act_4 = nn.GLU(dim=3)

    def forward(self, x, y, z, w, q):
        x = self.act_0(x)
        y = self.act_1(y)
        z = self.act_2(z)
        z2 = self.act_3(z)
        w0 = self.act_0(w)
        w1 = self.act_1(w)
        w2 = self.act_2(w)
        w3 = self.act_4(w)
        w4 = self.act_3(w)
        q = F.max_pool2d(q, 1)
        q0 = self.act_1(q)
        q1 = self.act_3(q)
        return x, y, z, z2, w0, w1, w2, w3, w4, q0, q1

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(12)
    y = torch.rand(12, 64)
    z = torch.rand(12, 24, 64)
    w = torch.rand(8, 10, 12, 14)
    q = torch.rand(2, 4, 6, 8)

    a = net(x, y, z, w, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, w, q))
        mod.save("test_nn_GLU.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_nn_GLU.pt inputshape=[12],[12,64],[12,24,64],[8,10,12,14],[2,4,6,8]") != 0:
            return False

        # ncnn inference
        import test_nn_GLU_ncnn
        b = test_nn_GLU_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z, w, q))
        torch.export.save(ep, "test_nn_GLU_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_nn_GLU_export.pt2 inputshape=[12],[12,64],[12,24,64],[8,10,12,14],[2,4,6,8]") != 0:
            return False

        # ncnn inference
        import test_nn_GLU_export_ncnn
        b = test_nn_GLU_export_ncnn.test_inference()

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
