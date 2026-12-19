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

    def forward(self, x, y):
        x = self.down_0(x)
        x = self.down_1(x)

        y = self.down_0(y)
        y = self.down_1(y)
        return x, y

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 3, 128, 128)
    y = torch.rand(1, 12, 4, 192, 192)

    a0, a1 = net(x, y)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y))
        mod.save("test_nn_PixelUnshuffle.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_nn_PixelUnshuffle.pt inputshape=[1,3,128,128],[1,12,4,192,192]") != 0:
            return False

        # pnnx inference
        import test_nn_PixelUnshuffle_pnnx
        b0, b1 = test_nn_PixelUnshuffle_pnnx.test_inference()

        if not (torch.equal(a0, b0) and torch.equal(a1, b1)):
            return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x, y))
    torch.export.save(ep, "test_nn_PixelUnshuffle_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_nn_PixelUnshuffle_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_nn_PixelUnshuffle_export_pnnx
    c0, c1 = test_nn_PixelUnshuffle_export_pnnx.test_inference()

    return torch.equal(a0, c0) and torch.equal(a1, c1)

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
