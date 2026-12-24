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
        x0, x1, x2 = torch.unbind(x, dim=1)
        y0, y1, y2, y3, y4, y5, y6, y7, y8 = torch.unbind(y, dim=2)
        z0, z1, z2, z3 = torch.unbind(z, dim=0)
        # torch before 1.13 cannot trace unflatten
        if version.parse(torch.__version__) < version.parse('1.13'):
            x = x.reshape(x.size(0), x.size(1), 2, 2, 4)
        else:
            x = x.unflatten(-1, (2, 2, 4))
        a, b = x.unsqueeze(0).transpose(0, -2).squeeze(-2).unbind(0)
        return x0, x1, x2, y0, y1, y2, y3, y4, y5, y6, y7, y8, z0, z1, z2, z3, a, b

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 3, 16)
    y = torch.rand(1, 5, 9, 11)
    z = torch.rand(4, 8, 5, 9, 10)

    a = net(x, y, z)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z))
        mod.save("test_torch_unbind.pt")

        # torchscript to pnnx
        os.system("../src/pnnx test_torch_unbind.pt inputshape=[1,3,16],[1,5,9,11],[4,8,5,9,10]")

        # pnnx inference
        import test_torch_unbind_pnnx
        b = test_torch_unbind_pnnx.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if not torch.equal(a0, b0):
                return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export pt2
    ep = torch.export.export(net, (x, y, z))
    torch.export.save(ep, "test_torch_unbind_export.pt2")

    # pt2 to pnnx
    os.system("../src/pnnx test_torch_unbind_export.pt2 fp16=0")

    # pnnx inference
    import test_torch_unbind_export_pnnx
    b = test_torch_unbind_export_pnnx.test_inference()

    if len(a) != len(b):
        return False
    for a0, b0 in zip(a, b):
        if a0.dtype != b0.dtype or not torch.equal(a0, b0):
            return False
    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
