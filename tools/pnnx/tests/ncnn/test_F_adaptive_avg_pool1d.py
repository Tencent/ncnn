# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, q):
        x = F.adaptive_avg_pool1d(x, output_size=7)
        x = F.adaptive_avg_pool1d(x, output_size=1)
        q = F.adaptive_avg_pool1d(q, output_size=7)
        q = F.adaptive_avg_pool1d(q, output_size=1)
        return x, q

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 12, 24)
    q = torch.rand(2, 12, 24)

    a = net(x, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, q))
        mod.save("test_F_adaptive_avg_pool1d.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_F_adaptive_avg_pool1d.pt inputshape=[1,12,24],[2,12,24]") != 0:
            return False

        # ncnn inference
        import test_F_adaptive_avg_pool1d_ncnn
        b = test_F_adaptive_avg_pool1d_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            out = out.reshape_as(ref)
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, q))
        torch.export.save(ep, "test_F_adaptive_avg_pool1d_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_F_adaptive_avg_pool1d_export.pt2 inputshape=[1,12,24],[2,12,24]") != 0:
            return False

        # ncnn inference
        import test_F_adaptive_avg_pool1d_export_ncnn
        b = test_F_adaptive_avg_pool1d_export_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            out = out.reshape_as(ref)
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
