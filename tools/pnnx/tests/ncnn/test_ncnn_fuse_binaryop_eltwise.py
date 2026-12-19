# Copyright 2022 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x0, x1, y0, y1, z0, z1, q0, q1):
        a = x0 + x1 * -1.5
        b = y0 * 0.6 + y1 * 0.4
        c = z0 * 3 + z1
        q0 = F.max_pool2d(q0, 1)
        q1 = F.max_pool2d(q1, 1)
        q = q0 * 0.6 + q1 * 0.4
        return a, b, c, q

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x0 = torch.rand(14)
    x1 = torch.rand(14)
    y0 = torch.rand(23, 14)
    y1 = torch.rand(23, 14)
    z0 = torch.rand(20, 15, 9)
    z1 = torch.rand(20, 15, 9)
    q0 = torch.rand(2, 3, 4, 5)
    q1 = torch.rand(2, 3, 4, 5)

    a = net(x0, x1, y0, y1, z0, z1, q0, q1)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x0, x1, y0, y1, z0, z1, q0, q1))
        mod.save("test_ncnn_fuse_binaryop_eltwise.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_ncnn_fuse_binaryop_eltwise.pt inputshape=[14],[14],[23,14],[23,14],[20,15,9],[20,15,9],[2,3,4,5],[2,3,4,5]") != 0:
            return False

        # ncnn inference
        import test_ncnn_fuse_binaryop_eltwise_ncnn
        b = test_ncnn_fuse_binaryop_eltwise_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x0, x1, y0, y1, z0, z1, q0, q1))
        torch.export.save(ep, "test_ncnn_fuse_binaryop_eltwise_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_ncnn_fuse_binaryop_eltwise_export.pt2 inputshape=[14],[14],[23,14],[23,14],[20,15,9],[20,15,9],[2,3,4,5],[2,3,4,5]") != 0:
            return False

        # ncnn inference
        import test_ncnn_fuse_binaryop_eltwise_export_ncnn
        b = test_ncnn_fuse_binaryop_eltwise_export_ncnn.test_inference()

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
