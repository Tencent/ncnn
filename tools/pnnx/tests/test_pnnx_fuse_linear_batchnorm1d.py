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

        self.linear_2 = nn.Linear(in_features=3, out_features=2)
        self.bn_2 = nn.BatchNorm1d(num_features=2)
        with torch.no_grad():
            self.bn_2.bias[1] = 10.

    def forward(self, x, y, z):
        x = self.linear_0(x)
        x = self.bn_0(x)
        x = self.linear_1(x)
        x = self.bn_1(x)

        y = self.linear_0(y)
        y = self.bn_0(y)
        y = self.linear_1(y)
        y = self.bn_1(y)

        # The two axes have equal size but only axis 1 receives the BN bias.
        z = self.linear_2(z)
        z = self.bn_2(z)
        return x, y, z

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 64)
    y = torch.rand(12, 64)
    z = torch.rand(1, 2, 3)

    a0, a1, a2 = net(x, y, z)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z))
        mod.save("test_pnnx_fuse_linear_batchnorm1d.pt")

        # torchscript to pnnx
        os.system("../src/pnnx test_pnnx_fuse_linear_batchnorm1d.pt inputshape=[1,64],[12,64],[1,2,3]")

        # pnnx inference
        import test_pnnx_fuse_linear_batchnorm1d_pnnx
        b0, b1, b2 = test_pnnx_fuse_linear_batchnorm1d_pnnx.test_inference()

        if a0.shape != b0.shape or a1.shape != b1.shape or a2.shape != b2.shape:
            return False
        if not (torch.allclose(a0, b0, 1e-4, 1e-4) and torch.allclose(a1, b1, 1e-4, 1e-4) and torch.allclose(a2, b2, 1e-4, 1e-4)):
            return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export pt2
    ep = torch.export.export(net, (x, y, z))
    torch.export.save(ep, "test_pnnx_fuse_linear_batchnorm1d_export.pt2")

    # pt2 to pnnx
    os.system("../src/pnnx test_pnnx_fuse_linear_batchnorm1d_export.pt2 fp16=0")

    # pnnx inference
    import test_pnnx_fuse_linear_batchnorm1d_export_pnnx
    b0, b1, b2 = test_pnnx_fuse_linear_batchnorm1d_export_pnnx.test_inference()

    if a0.shape != b0.shape or a1.shape != b1.shape or a2.shape != b2.shape:
        return False
    return torch.allclose(a0, b0, 1e-4, 1e-4) and torch.allclose(a1, b1, 1e-4, 1e-4) and torch.allclose(a2, b2, 1e-4, 1e-4)

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
