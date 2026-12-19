# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.in_0 = nn.InstanceNorm3d(num_features=12, affine=True)
        self.in_0.weight = nn.Parameter(torch.rand(12))
        self.in_0.bias = nn.Parameter(torch.rand(12))
        self.in_1 = nn.InstanceNorm3d(num_features=12, eps=1e-2, affine=False)
        self.in_2 = nn.InstanceNorm3d(num_features=12, eps=1e-4, affine=True, track_running_stats=True)
        self.in_2.weight = nn.Parameter(torch.rand(12))
        self.in_2.bias = nn.Parameter(torch.rand(12))

    def forward(self, x):
        x = self.in_0(x)
        x = self.in_1(x)
        x = self.in_2(x)
        return x

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 12, 24, 32, 64)

    a = net(x)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, x)
        mod.save("test_nn_InstanceNorm3d.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_nn_InstanceNorm3d.pt inputshape=[1,12,24,32,64]") != 0:
            return False

        # pnnx inference
        import test_nn_InstanceNorm3d_pnnx
        b = test_nn_InstanceNorm3d_pnnx.test_inference()

        if not (torch.equal(a, b)):
            return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x,))
    torch.export.save(ep, "test_nn_InstanceNorm3d_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_nn_InstanceNorm3d_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_nn_InstanceNorm3d_export_pnnx
    c = test_nn_InstanceNorm3d_export_pnnx.test_inference()

    return torch.equal(a, c)

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
