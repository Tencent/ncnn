# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
from packaging import version
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.linear_0 = nn.Linear(in_features=64, out_features=16, bias=False)
        self.bn_0 = nn.BatchNorm1d(num_features=16)
        self.linear_1 = nn.Linear(in_features=16, out_features=3, bias=True)
        self.bn_1 = nn.BatchNorm1d(num_features=3)

    def forward(self, x, y):
        x = self.linear_0(x)
        x = self.bn_0(x)
        x = self.linear_1(x)
        x = self.bn_1(x)

        y = self.linear_0(y)
        y = self.bn_0(y)
        y = self.linear_1(y)
        y = self.bn_1(y)
        return x, y

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 64)
    y = torch.rand(12, 64)

    a0, a1 = net(x, y)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y))
        mod.save("test_pnnx_fuse_linear_batchnorm1d.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_pnnx_fuse_linear_batchnorm1d.pt inputshape=[1,64],[12,64]") != 0:
            return False

        # pnnx inference
        import test_pnnx_fuse_linear_batchnorm1d_pnnx
        b0, b1 = test_pnnx_fuse_linear_batchnorm1d_pnnx.test_inference()

        if a0.shape != b0.shape or a1.shape != b1.shape:
            return False
        if not (torch.allclose(a0, b0, 1e-4, 1e-4) and torch.allclose(a1, b1, 1e-4, 1e-4)):
            return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x, y))
    torch.export.save(ep, "test_pnnx_fuse_linear_batchnorm1d_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_pnnx_fuse_linear_batchnorm1d_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_pnnx_fuse_linear_batchnorm1d_export_pnnx
    b0, b1 = test_pnnx_fuse_linear_batchnorm1d_export_pnnx.test_inference()

    if a0.shape != b0.shape or a1.shape != b1.shape:
        return False
    return torch.allclose(a0, b0, 1e-4, 1e-4) and torch.allclose(a1, b1, 1e-4, 1e-4)

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
