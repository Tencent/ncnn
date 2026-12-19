# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, z, w):
        x = x.repeat(2, 3)
        x = x.repeat(3, 4)
        y = y.repeat(2, 1, 4)
        y = y.repeat(4, 5, 1)
        z = z.repeat(2, 3, 1, 5)
        z = z.repeat(3, 3, 1, 1)
        w = F.max_pool2d(w, 1)
        w0 = w.repeat(1, 2, 1, 1)
        w1 = w.repeat(1, 1, 1, 4)
        return x, y, z, w0, w1

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(3, 16)
    y = torch.rand(5, 9, 11)
    z = torch.rand(8, 5, 9, 10)
    w = torch.rand(2, 3, 5, 1)

    a = net(x, y, z, w)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, w))
        mod.save("test_Tensor_repeat.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_Tensor_repeat.pt inputshape=[3,16],[5,9,11],[8,5,9,10],[2,3,5,1]") != 0:
            return False

        # ncnn inference
        import test_Tensor_repeat_ncnn
        b = test_Tensor_repeat_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if not torch.equal(ref, out):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z, w))
        torch.export.save(ep, "test_Tensor_repeat_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_Tensor_repeat_export.pt2 inputshape=[3,16],[5,9,11],[8,5,9,10],[2,3,5,1]") != 0:
            return False

        # ncnn inference
        import test_Tensor_repeat_export_ncnn
        b = test_Tensor_repeat_export_ncnn.test_inference()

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
