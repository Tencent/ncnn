# Copyright 2021 Tencent
# Copyright 2023 Xiaomi Corp.   (author: Fangjun Kuang)
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, z, w, q):
        # x - 3d
        # y - 2d
        # z - 1d
        # w - 4d
        # q - 4d batch
        x0 = torch.cumsum(x, dim=0)
        x1 = torch.cumsum(x, dim=1)
        x2 = torch.cumsum(x, dim=2)

        y0 = torch.cumsum(y, dim=0)
        y1 = torch.cumsum(y, dim=1)

        z0 = torch.cumsum(z, dim=0)

        w0 = torch.cumsum(w, dim=0)
        w1 = torch.cumsum(w, dim=1)
        w2 = torch.cumsum(w, dim=2)
        w3 = torch.cumsum(w, dim=3)
        w4 = torch.cumsum(w, dim=-1)
        q = F.max_pool2d(q, 1)
        q0 = torch.cumsum(q, dim=1)
        q1 = torch.cumsum(q, dim=2)
        q2 = torch.cumsum(q, dim=3)
        q3 = torch.cumsum(q, dim=-1)
        return x0, x1, x2, y0, y1, z0, w0, w1, w2, w3, w4, q0, q1, q2, q3

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(2, 3, 16)
    y = torch.rand(5, 9)
    z = torch.rand(3)
    w = torch.rand(2, 3, 4, 5)
    q = torch.rand(2, 3, 4, 5)

    a = net(x, y, z, w, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, w, q))
        mod.save("test_torch_cumsum.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_torch_cumsum.pt inputshape=[2,3,16],[5,9],[3],[2,3,4,5],[2,3,4,5]") != 0:
            return False

        # ncnn inference
        import test_torch_cumsum_ncnn
        b = test_torch_cumsum_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z, w, q))
        torch.export.save(ep, "test_torch_cumsum_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_torch_cumsum_export.pt2 inputshape=[2,3,16],[5,9],[3],[2,3,4,5],[2,3,4,5]") != 0:
            return False

        # ncnn inference
        import test_torch_cumsum_export_ncnn
        b = test_torch_cumsum_export_ncnn.test_inference()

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
