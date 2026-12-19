# Copyright 2022 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, z, w, q, r):
        x, x_indices = torch.min(x, dim=1, keepdim=False)
        y = torch.min(y)
        w = torch.min(z, w)
        z, z_indices = torch.min(z, dim=0, keepdim=True)
        q = F.max_pool2d(q, 1)
        q0, q_indices = torch.min(q, dim=1, keepdim=False)
        q1 = torch.min(q, r)
        return x, y, z, w, q0, q1

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(3, 16)
    y = torch.rand(5, 9, 11)
    z = torch.rand(8, 5, 9, 10)
    w = torch.rand(5, 9, 10)
    q = torch.rand(2, 3, 5, 7)
    r = torch.rand(3, 5, 7)

    a = net(x, y, z, w, q, r)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, w, q, r))
        mod.save("test_torch_min.pt")

        # torchscript to pnnx
        os.system("../../src/pnnx test_torch_min.pt inputshape=[3,16],[5,9,11],[8,5,9,10],[5,9,10],[2,3,5,7],[3,5,7]")

        # ncnn inference
        import test_torch_min_ncnn
        b = test_torch_min_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            # ncnn represents a scalar as a one-element vector
            if a0.dim() == 0:
                a0 = a0.reshape(1)
            if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export pt2
        ep = torch.export.export(net, (x, y, z, w, q, r))
        torch.export.save(ep, "test_torch_min_export.pt2")

        # pt2 to pnnx
        os.system("../../src/pnnx test_torch_min_export.pt2 inputshape=[3,16],[5,9,11],[8,5,9,10],[5,9,10],[2,3,5,7],[3,5,7]")

        # ncnn inference
        import test_torch_min_export_ncnn
        b = test_torch_min_export_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            # ncnn represents a scalar as a one-element vector
            if a0.dim() == 0:
                a0 = a0.reshape(1)
            if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
                return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
