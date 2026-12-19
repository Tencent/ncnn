# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.shuffle_0 = nn.ChannelShuffle(2)
        self.shuffle_1 = nn.ChannelShuffle(16)

    def forward(self, x, y, z, q):
        x = self.shuffle_0(x)
        x = self.shuffle_1(x)

        y = self.shuffle_0(y)
        y = self.shuffle_1(y)

        z = self.shuffle_0(z)
        z = self.shuffle_1(z)
        q = self.shuffle_0(q)
        q = self.shuffle_1(q)
        return x, y, z, q

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 64, 6, 8)
    y = torch.rand(1, 96, 7, 9)
    z = torch.rand(1, 64, 3, 6, 8)
    q = torch.rand(2, 64, 6, 8)

    a0, a1, a2, a3 = net(x, y, z, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, q))
        mod.save("test_nn_ChannelShuffle.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_nn_ChannelShuffle.pt inputshape=[1,64,6,8],[1,96,7,9],[1,64,3,6,8],[2,64,6,8]") != 0:
            return False

        # ncnn inference
        import test_nn_ChannelShuffle_ncnn
        b0, b1, b2, b3 = test_nn_ChannelShuffle_ncnn.test_inference()

        if a0.shape != b0.shape or a1.shape != b1.shape or a2.shape != b2.shape or a3.shape != b3.shape:
            return False
        if not (torch.allclose(a0, b0, 1e-4, 1e-4) and torch.allclose(a1, b1, 1e-4, 1e-4) and torch.allclose(a2, b2, 1e-4, 1e-4) and torch.allclose(a3, b3, 1e-4, 1e-4)):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z, q))
        torch.export.save(ep, "test_nn_ChannelShuffle_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_nn_ChannelShuffle_export.pt2 inputshape=[1,64,6,8],[1,96,7,9],[1,64,3,6,8],[2,64,6,8]") != 0:
            return False

        # ncnn inference
        import test_nn_ChannelShuffle_export_ncnn
        b0, b1, b2, b3 = test_nn_ChannelShuffle_export_ncnn.test_inference()

        if a0.shape != b0.shape or a1.shape != b1.shape or a2.shape != b2.shape or a3.shape != b3.shape:
            return False
        if not (torch.allclose(a0, b0, 1e-4, 1e-4) and torch.allclose(a1, b1, 1e-4, 1e-4) and torch.allclose(a2, b2, 1e-4, 1e-4) and torch.allclose(a3, b3, 1e-4, 1e-4)):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
