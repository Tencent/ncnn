# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.up_0 = nn.UpsamplingNearest2d(size=16)
        self.up_1 = nn.UpsamplingNearest2d(scale_factor=2)
        self.up_2 = nn.UpsamplingNearest2d(size=(20,20))
        self.up_3 = nn.UpsamplingNearest2d(scale_factor=(4,4))
        self.up_4 = nn.UpsamplingNearest2d(size=(16,24))
        self.up_5 = nn.UpsamplingNearest2d(scale_factor=(2,3))

        self.up_w = nn.UpsamplingNearest2d(scale_factor=(1.499,1.499))

    def forward(self, x, w, q):
        x = self.up_0(x)
        x = self.up_1(x)
        x = self.up_2(x)
        x = self.up_3(x)
        x = self.up_4(x)
        x = self.up_5(x)

        w = self.up_w(w)
        q = self.up_1(q)
        return x, w, q

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 3, 32, 32)
    w = torch.rand(1, 8, 12, 12)
    q = torch.rand(2, 3, 8, 8)

    a = net(x, w, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, w, q))
        mod.save("test_nn_UpsamplingNearest2d.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_nn_UpsamplingNearest2d.pt inputshape=[1,3,32,32],[1,8,12,12],[2,3,8,8]") != 0:
            return False

        # ncnn inference
        import test_nn_UpsamplingNearest2d_ncnn
        b = test_nn_UpsamplingNearest2d_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, w, q))
        torch.export.save(ep, "test_nn_UpsamplingNearest2d_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_nn_UpsamplingNearest2d_export.pt2 inputshape=[1,3,32,32],[1,8,12,12],[2,3,8,8]") != 0:
            return False

        # ncnn inference
        import test_nn_UpsamplingNearest2d_export_ncnn
        b = test_nn_UpsamplingNearest2d_export_ncnn.test_inference()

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
