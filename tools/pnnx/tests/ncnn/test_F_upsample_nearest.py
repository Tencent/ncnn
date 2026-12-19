# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, w, q):
        x = F.upsample_nearest(x, size=(12,12))
        x = F.upsample_nearest(x, scale_factor=2)

        w = F.upsample_nearest(w, scale_factor=(2.976744,2.976744))
        q = F.upsample_nearest(q, scale_factor=2)
        return x, w, q

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 12, 24, 64)
    w = torch.rand(1, 8, 86, 86)
    q = torch.rand(2, 12, 24, 64)

    a = net(x, w, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, w, q))
        mod.save("test_F_upsample_nearest.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_F_upsample_nearest.pt inputshape=[1,12,24,64],[1,8,86,86],[2,12,24,64]") != 0:
            return False

        # ncnn inference
        import test_F_upsample_nearest_ncnn
        b = test_F_upsample_nearest_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, w, q))
        torch.export.save(ep, "test_F_upsample_nearest_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_F_upsample_nearest_export.pt2 inputshape=[1,12,24,64],[1,8,86,86],[2,12,24,64]") != 0:
            return False

        # ncnn inference
        import test_F_upsample_nearest_export_ncnn
        b = test_F_upsample_nearest_export_ncnn.test_inference()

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
