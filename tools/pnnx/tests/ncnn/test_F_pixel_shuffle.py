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
        x = F.pixel_shuffle(x, 2)
        x = F.pixel_shuffle(x, 4)
        q = F.pixel_shuffle(q, 2)
        q = F.pixel_shuffle(q, 4)
        return x, q

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 128, 6, 7)
    q = torch.rand(2, 128, 6, 7)

    a = net(x, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, q))
        mod.save("test_F_pixel_shuffle.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_F_pixel_shuffle.pt inputshape=[1,128,6,7],[2,128,6,7]") != 0:
            return False

        # ncnn inference
        import test_F_pixel_shuffle_ncnn
        b = test_F_pixel_shuffle_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, q))
        torch.export.save(ep, "test_F_pixel_shuffle_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_F_pixel_shuffle_export.pt2 inputshape=[1,128,6,7],[2,128,6,7]") != 0:
            return False

        # ncnn inference
        import test_F_pixel_shuffle_export_ncnn
        b = test_F_pixel_shuffle_export_ncnn.test_inference()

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
