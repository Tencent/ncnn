# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.w3 = nn.Parameter(torch.rand(24))
        self.b3 = nn.Parameter(torch.rand(24))
        self.w4 = nn.Parameter(torch.rand(12, 16))
        self.b4 = nn.Parameter(torch.rand(12, 16))
        self.w5 = nn.Parameter(torch.rand(3, 12, 16))
        self.b5 = nn.Parameter(torch.rand(3, 12, 16))

    def forward(self, x, y, w, q):
        x = F.layer_norm(x, (24,), self.w3, self.b3)

        y = F.layer_norm(y, (16,), None, None)
        z = F.layer_norm(y, (12,16), self.w4, self.b4, eps=1e-3)
        w0 = F.layer_norm(w, (16,), None, None)
        w1 = F.layer_norm(w, (12,16), self.w4, self.b4, eps=1e-3)
        w2 = F.layer_norm(w, (3,12,16), self.w5, self.b5, eps=1e-4)
        q = F.layer_norm(q, (24,), self.w3, self.b3)
        return x, y, z, w0, w1, w2, q

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 12, 24)
    y = torch.rand(1, 3, 12, 16)
    w = torch.rand(1, 2, 3, 12, 16)
    q = torch.rand(2, 12, 24)

    a = net(x, y, w, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, w, q))
        mod.save("test_F_layer_norm.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_F_layer_norm.pt inputshape=[1,12,24],[1,3,12,16],[1,2,3,12,16],[2,12,24]") != 0:
            return False

        # ncnn inference
        import test_F_layer_norm_ncnn
        b = test_F_layer_norm_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-3, 1e-3):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, w, q))
        torch.export.save(ep, "test_F_layer_norm_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_F_layer_norm_export.pt2 inputshape=[1,12,24],[1,3,12,16],[1,2,3,12,16],[2,12,24]") != 0:
            return False

        # ncnn inference
        import test_F_layer_norm_export_ncnn
        b = test_F_layer_norm_export_ncnn.test_inference()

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
