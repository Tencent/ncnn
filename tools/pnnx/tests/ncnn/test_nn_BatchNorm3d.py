# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.bn_0 = nn.BatchNorm3d(num_features=32)
        self.bn_1 = nn.BatchNorm3d(num_features=32, eps=1e-1, affine=False)
        self.bn_2 = nn.BatchNorm3d(num_features=11, affine=True)

    def forward(self, x, y, q):
        x = self.bn_0(x)
        x = self.bn_1(x)

        y = self.bn_2(y)

        q = self.bn_0(q)
        q = self.bn_1(q)

        return x, y, q

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 32, 12, 5, 64)
    y = torch.rand(1, 11, 3, 1, 1)
    q = torch.rand(2, 32, 4, 5, 6)

    a0, a1, a2 = net(x, y, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, q))
        mod.save("test_nn_BatchNorm3d.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_nn_BatchNorm3d.pt inputshape=[1,32,12,5,64],[1,11,3,1,1],[2,32,4,5,6]") != 0:
            return False

        # ncnn inference
        import test_nn_BatchNorm3d_ncnn
        b0, b1, b2 = test_nn_BatchNorm3d_ncnn.test_inference()

        if a0.shape != b0.shape or a1.shape != b1.shape or a2.shape != b2.shape:
            return False
        if not (torch.allclose(a0, b0, 1e-4, 1e-4) and torch.allclose(a1, b1, 1e-4, 1e-4) and torch.allclose(a2, b2, 1e-4, 1e-4)):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, q))
        torch.export.save(ep, "test_nn_BatchNorm3d_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_nn_BatchNorm3d_export.pt2 inputshape=[1,32,12,5,64],[1,11,3,1,1],[2,32,4,5,6]") != 0:
            return False

        # ncnn inference
        import test_nn_BatchNorm3d_export_ncnn
        b0, b1, b2 = test_nn_BatchNorm3d_export_ncnn.test_inference()

        if a0.shape != b0.shape or a1.shape != b1.shape or a2.shape != b2.shape:
            return False
        if not (torch.allclose(a0, b0, 1e-4, 1e-4) and torch.allclose(a1, b1, 1e-4, 1e-4) and torch.allclose(a2, b2, 1e-4, 1e-4)):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
