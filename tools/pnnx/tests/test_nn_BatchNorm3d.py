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

    def forward(self, x, y):
        x = self.bn_0(x)
        x = self.bn_1(x)

        y = self.bn_2(y)

        return x, y

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 32, 12, 5, 64)
    y = torch.rand(1, 11, 3, 1, 1)

    a0, a1 = net(x, y)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y))
        mod.save("test_nn_BatchNorm3d.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_nn_BatchNorm3d.pt inputshape=[1,32,12,5,64],[1,11,3,1,1]") != 0:
            return False

        # pnnx inference
        import test_nn_BatchNorm3d_pnnx
        b0, b1 = test_nn_BatchNorm3d_pnnx.test_inference()

        if not (torch.equal(a0, b0) and torch.equal(a1, b1)):
            return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x, y))
    torch.export.save(ep, "test_nn_BatchNorm3d_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_nn_BatchNorm3d_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_nn_BatchNorm3d_export_pnnx
    c0, c1 = test_nn_BatchNorm3d_export_pnnx.test_inference()

    return torch.equal(a0, c0) and torch.equal(a1, c1)

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
