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
        x0, x1, x2 = torch.unbind(x, dim=0)
        y0, y1, y2, y3, y4, y5, y6, y7, y8 = torch.unbind(y, dim=1)
        z = F.max_pool2d(z, 1)
        z0, z1, z2 = torch.unbind(z, dim=1)

        x0 = F.relu(x0)
        x1 = F.relu(x1)
        x2 = F.relu(x2)
        y0 = F.relu(y0)
        y1 = F.relu(y1)
        y2 = F.relu(y2)
        y3 = F.relu(y3)
        y4 = F.relu(y4)
        y5 = F.relu(y5)
        y6 = F.relu(y6)
        y7 = F.relu(y7)
        y8 = F.relu(y8)
        z0 = F.relu(z0)
        z1 = F.relu(z1)
        z2 = F.relu(z2)
        return x0, x1, x2, y0, y1, y2, y3, y4, y5, y6, y7, y8, z0, z1, z2

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(3, 16)
    y = torch.rand(5, 9, 11)
    z = torch.rand(2, 3, 5, 7)

    a = net(x, y, z)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z))
        mod.save("test_torch_unbind.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_torch_unbind.pt inputshape=[3,16],[5,9,11],[2,3,5,7]") != 0:
            return False

        # ncnn inference
        import test_torch_unbind_ncnn
        b = test_torch_unbind_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if not torch.equal(ref, out):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z))
        torch.export.save(ep, "test_torch_unbind_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_torch_unbind_export.pt2 inputshape=[3,16],[5,9,11],[2,3,5,7]") != 0:
            return False

        # ncnn inference
        import test_torch_unbind_export_ncnn
        b = test_torch_unbind_export_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if not torch.equal(ref, out):
                return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
