# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.linear_0 = nn.Linear(in_features=64, out_features=16, bias=False)
        self.linear_1 = nn.Linear(in_features=16, out_features=13, bias=True)

        self.linear_2 = nn.Linear(in_features=13, out_features=17, bias=True)
        if version.parse(torch.__version__) < version.parse('1.9'):
            # weight_norm on torch 1.8 produces wrong output shape, skip it
            pass
        elif version.parse(torch.__version__) < version.parse('2.1'):
            self.linear_2 = torch.nn.utils.weight_norm(self.linear_2)
        else:
            self.linear_2 = torch.nn.utils.parametrizations.weight_norm(self.linear_2)

    def forward(self, x, y, z):
        x = self.linear_0(x)
        x = self.linear_1(x)
        x = self.linear_2(x)

        y = self.linear_0(y)
        y = self.linear_1(y)
        y = self.linear_2(y)

        z = self.linear_0(z)
        z = self.linear_1(z)
        z = self.linear_2(z)
        return x, y, z

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 64)
    y = torch.rand(12, 64)
    z = torch.rand(1, 3, 12, 64)

    a = net(x, y, z)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z))
        mod.save("test_nn_Linear.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_nn_Linear.pt inputshape=[1,64],[12,64],[1,3,12,64]") != 0:
            return False

        # pnnx inference
        import test_nn_Linear_pnnx
        b = test_nn_Linear_pnnx.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            b0 = b0.reshape_as(a0)
            if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-3, 1e-3):
                return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x, y, z))
    torch.export.save(ep, "test_nn_Linear_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_nn_Linear_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_nn_Linear_export_pnnx
    c = test_nn_Linear_export_pnnx.test_inference()

    if len(a) != len(c):
        return False
    for a0, c0 in zip(a, c):
        if a0.shape != c0.shape:
            return False
        if not torch.allclose(a0, c0, 1e-3, 1e-3):
            return False
    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
