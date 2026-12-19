# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, z, w, q):
        x = F.pad(x, (3,4), mode='constant', value=1.3)
        x = F.pad(x, (2,2))

        y = F.pad(y, (5,6), mode='reflect')
        y = F.pad(y, (2,1), mode='replicate')
        y = F.pad(y, (3,4), mode='constant', value=1.3)
        y = F.pad(y, (1,1))

        z = F.pad(z, (3,4,3,4), mode='reflect')
        z = F.pad(z, (2,1,2,0), mode='replicate')
        z = F.pad(z, (1,0,2,0), mode='constant', value=1.3)
        z = F.pad(z, (3,3,3,3))
        q = F.max_pool2d(q, 1)
        q = F.pad(q, (1,2,2,1), mode='constant', value=1.3)

        if version.parse(torch.__version__) < version.parse('1.10'):
            w = w.relu()
            return x, y, z, w, q

        w = F.pad(w, (1,2,2,1,1,0), mode='reflect')
        w = F.pad(w, (2,1,1,0,0,1), mode='replicate')
        w = F.pad(w, (1,0,2,0,0,1), mode='constant', value=1.3)
        w = F.pad(w, (1,1,2,2,1,0))

        return x, y, z, w, q

class CircularPad(nn.Module):
    def forward(self, x):
        a = F.pad(x, (233, 3), mode='circular')
        b = F.pad(x, (233, 0), mode='circular')
        c = F.pad(x, (0, 8), mode='circular')
        d = F.pad(x, (0, 0), mode='circular')
        return a, b, c, d

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 16)
    y = torch.rand(1, 2, 16)
    z = torch.rand(1, 3, 12, 16)
    w = torch.rand(3, 4, 12, 16)
    q = torch.rand(2, 3, 5, 7)

    a = net(x, y, z, w, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, w, q))
        mod.save("test_F_pad.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_F_pad.pt inputshape=[1,16],[1,2,16],[1,3,12,16],[3,4,12,16],[2,3,5,7]") != 0:
            return False

        # ncnn inference
        import test_F_pad_ncnn
        b = test_F_pad_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z, w, q))
        torch.export.save(ep, "test_F_pad_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_F_pad_export.pt2 inputshape=[1,16],[1,2,16],[1,3,12,16],[3,4,12,16],[2,3,5,7]") != 0:
            return False

        # ncnn inference
        import test_F_pad_export_ncnn
        b = test_F_pad_export_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

        torch.manual_seed(0)
        net = CircularPad().eval()
        x = torch.rand(2, 3, 512)
        ep = torch.export.export(net, (x,))
        torch.export.save(ep, "test_F_pad_circular.pt2")
        if os.system("../../src/pnnx test_F_pad_circular.pt2") != 0:
            return False

        import test_F_pad_circular_ncnn
        a = net(x)
        b = test_F_pad_circular_ncnn.test_inference()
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
