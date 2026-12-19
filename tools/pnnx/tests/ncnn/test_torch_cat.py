# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, z, w, s, t, u, v):
        out0 = torch.cat((x, y), dim=0)
        out1 = torch.cat((z, w), dim=2)
        out2 = torch.cat((w, w), dim=1)
        out3 = torch.cat((s, t), dim=0)
        out4 = torch.cat((s, s), dim=0)
        out5 = torch.cat((t, t), dim=0)
        out6 = torch.cat((t, t), dim=-3)
        u = F.max_pool2d(u, 1)
        v = F.max_pool2d(v, 1)
        out7 = torch.cat((u, v), dim=1)
        out8 = torch.cat((u, v), dim=-1)
        return out0, out1, out2, out3, out4, out5, out6, out7, out8

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(3, 16)
    y = torch.rand(2, 16)
    z = torch.rand(5, 9, 11)
    w = torch.rand(5, 9, 3)
    s = torch.rand(12, 3, 9, 3)
    t = torch.rand(2, 3, 9, 3)
    u = torch.rand(2, 3, 5, 7)
    v = torch.rand(2, 3, 5, 7)

    a = net(x, y, z, w, s, t, u, v)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, w, s, t, u, v))
        mod.save("test_torch_cat.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_torch_cat.pt inputshape=[3,16],[2,16],[5,9,11],[5,9,3],[12,3,9,3],[2,3,9,3],[2,3,5,7],[2,3,5,7]") != 0:
            return False

        # ncnn inference
        import test_torch_cat_ncnn
        b = test_torch_cat_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if not torch.equal(ref, out):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z, w, s, t, u, v))
        torch.export.save(ep, "test_torch_cat_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_torch_cat_export.pt2 inputshape=[3,16],[2,16],[5,9,11],[5,9,3],[12,3,9,3],[2,3,9,3],[2,3,5,7],[2,3,5,7]") != 0:
            return False

        # ncnn inference
        import test_torch_cat_export_ncnn
        b = test_torch_cat_export_ncnn.test_inference()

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
