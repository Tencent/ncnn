# Copyright 2023 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, z, q, r, s):
        out0 = torch.atan2(x, y)
        out1 = torch.atan2(y, y)
        out2 = torch.atan2(z, torch.ones_like(z) + 0.5)
        q = F.max_pool2d(q, 1)
        r = F.max_pool2d(r, 1)
        out3 = torch.atan2(q, r)
        out4 = torch.atan2(q, s)
        return out0, out1, out2, out3, out4

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(3, 16)
    y = torch.rand(3, 16)
    z = torch.rand(5, 9, 3)
    q = torch.rand(2, 3, 5, 7)
    r = torch.rand(2, 3, 5, 7)
    s = torch.rand(3, 5, 7)

    a = net(x, y, z, q, r, s)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, q, r, s))
        mod.save("test_torch_atan2.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_torch_atan2.pt inputshape=[3,16],[3,16],[5,9,3],[2,3,5,7],[2,3,5,7],[3,5,7]") != 0:
            return False

        # ncnn inference
        import test_torch_atan2_ncnn
        b = test_torch_atan2_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z, q, r, s))
        torch.export.save(ep, "test_torch_atan2_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_torch_atan2_export.pt2 inputshape=[3,16],[3,16],[5,9,3],[2,3,5,7],[2,3,5,7],[3,5,7]") != 0:
            return False

        # ncnn inference
        import test_torch_atan2_export_ncnn
        b = test_torch_atan2_export_ncnn.test_inference()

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
