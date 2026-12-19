# Copyright 2022 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, z):
        x = torch.view_as_real(x)
        y = torch.view_as_real(y)
        z = torch.view_as_real(z)
        return x, y, z

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 3, 16,dtype=torch.complex64)
    y = torch.rand(1, 5, 9, 11,dtype=torch.complex64)
    z = torch.rand(14, 8, 5, 9, 10,dtype=torch.complex64)

    a = net(x, y, z)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z))
        mod.save("test_torch_view_as_real.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_torch_view_as_real.pt inputshape=[1,3,16]c64,[1,5,9,11]c64,[14,8,5,9,10]c64") != 0:
            return False

        # pnnx inference
        import test_torch_view_as_real_pnnx
        b = test_torch_view_as_real_pnnx.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if not torch.equal(a0, b0):
                return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x, y, z))
    torch.export.save(ep, "test_torch_view_as_real_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_torch_view_as_real_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_torch_view_as_real_export_pnnx
    b = test_torch_view_as_real_export_pnnx.test_inference()

    if len(a) != len(b):
        return False
    for a0, b0 in zip(a, b):
        if a0.shape != b0.shape or a0.dtype != b0.dtype or not torch.equal(a0, b0):
            return False
    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)