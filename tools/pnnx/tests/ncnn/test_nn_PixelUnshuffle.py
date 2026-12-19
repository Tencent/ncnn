# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.down_0 = nn.PixelUnshuffle(2)
        self.down_1 = nn.PixelUnshuffle(4)

    def forward(self, x, q):
        x = self.down_0(x)
        x = self.down_1(x)
        q = self.down_0(q)
        q = self.down_1(q)
        return x, q

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 3, 128, 128)
    q = torch.rand(2, 3, 128, 128)

    a0, a1 = net(x, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, q))
        mod.save("test_nn_PixelUnshuffle.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_nn_PixelUnshuffle.pt inputshape=[1,3,128,128],[2,3,128,128]") != 0:
            return False

        # ncnn inference
        import test_nn_PixelUnshuffle_ncnn
        b0, b1 = test_nn_PixelUnshuffle_ncnn.test_inference()

        if a0.shape != b0.shape or a1.shape != b1.shape:
            return False
        if not (torch.allclose(a0, b0, 1e-4, 1e-4) and torch.allclose(a1, b1, 1e-4, 1e-4)):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, q))
        torch.export.save(ep, "test_nn_PixelUnshuffle_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_nn_PixelUnshuffle_export.pt2 inputshape=[1,3,128,128],[2,3,128,128]") != 0:
            return False

        # ncnn inference
        import test_nn_PixelUnshuffle_export_ncnn
        b0, b1 = test_nn_PixelUnshuffle_export_ncnn.test_inference()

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
