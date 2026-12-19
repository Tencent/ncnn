# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.up_0 = nn.PixelShuffle(4)
        self.up_1 = nn.PixelShuffle(2)

    def forward(self, x, q):
        x = self.up_0(x)
        x = self.up_1(x)
        q = self.up_0(q)
        q = self.up_1(q)
        return x, q

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 128, 6, 8)
    q = torch.rand(2, 128, 6, 8)

    a0, a1 = net(x, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, q))
        mod.save("test_nn_PixelShuffle.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_nn_PixelShuffle.pt inputshape=[1,128,6,8],[2,128,6,8]") != 0:
            return False

        # ncnn inference
        import test_nn_PixelShuffle_ncnn
        b0, b1 = test_nn_PixelShuffle_ncnn.test_inference()

        if a0.shape != b0.shape or a1.shape != b1.shape:
            return False
        if not (torch.allclose(a0, b0, 1e-4, 1e-4) and torch.allclose(a1, b1, 1e-4, 1e-4)):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, q))
        torch.export.save(ep, "test_nn_PixelShuffle_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_nn_PixelShuffle_export.pt2 inputshape=[1,128,6,8],[2,128,6,8]") != 0:
            return False

        # ncnn inference
        import test_nn_PixelShuffle_export_ncnn
        b0, b1 = test_nn_PixelShuffle_export_ncnn.test_inference()

        if a0.shape != b0.shape or a1.shape != b1.shape:
            return False
        if not (torch.allclose(a0, b0, 1e-4, 1e-4) and torch.allclose(a1, b1, 1e-4, 1e-4)):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
