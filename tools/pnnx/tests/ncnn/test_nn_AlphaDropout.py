# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.dropout_0 = nn.AlphaDropout()
        self.dropout_1 = nn.AlphaDropout(p=0.7)

    def forward(self, x, y, z, w, q):
        x = self.dropout_0(x)
        y = self.dropout_0(y)
        z = self.dropout_1(z)
        w = self.dropout_1(w)
        q = F.max_pool2d(q, 1)
        q = self.dropout_0(q)
        x = F.relu(x)
        y = F.relu(y)
        z = F.relu(z)
        w = F.relu(w)
        q = F.relu(q)
        return x, y, z, w, q

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(12)
    y = torch.rand(12, 64)
    z = torch.rand(12, 24, 64)
    w = torch.rand(12, 24, 32, 64)
    q = torch.rand(2, 3, 5, 7)

    a = net(x, y, z, w, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, w, q))
        mod.save("test_nn_AlphaDropout.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_nn_AlphaDropout.pt inputshape=[12],[12,64],[12,24,64],[12,24,32,64],[2,3,5,7]") != 0:
            return False

        # ncnn inference
        import test_nn_AlphaDropout_ncnn
        b = test_nn_AlphaDropout_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z, w, q))
        torch.export.save(ep, "test_nn_AlphaDropout_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_nn_AlphaDropout_export.pt2 inputshape=[12],[12,64],[12,24,64],[12,24,32,64],[2,3,5,7]") != 0:
            return False

        # ncnn inference
        import test_nn_AlphaDropout_export_ncnn
        b = test_nn_AlphaDropout_export_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
