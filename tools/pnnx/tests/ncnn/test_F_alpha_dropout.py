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
        x = F.alpha_dropout(x, training=False)
        y = F.alpha_dropout(y, training=False)
        z = F.alpha_dropout(z, p=0.6, training=False)
        w = F.alpha_dropout(w, p=0.1, training=False)
        q = F.max_pool2d(q, 1)
        q = F.alpha_dropout(q, training=False)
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
    x = torch.rand(16)
    y = torch.rand(2, 16)
    z = torch.rand(3, 12, 16)
    w = torch.rand(5, 7, 9, 11)
    q = torch.rand(2, 3, 5, 7)

    a = net(x, y, z, w, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, w, q))
        mod.save("test_F_alpha_dropout.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_F_alpha_dropout.pt inputshape=[16],[2,16],[3,12,16],[5,7,9,11],[2,3,5,7]") != 0:
            return False

        # ncnn inference
        import test_F_alpha_dropout_ncnn
        b = test_F_alpha_dropout_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z, w, q))
        torch.export.save(ep, "test_F_alpha_dropout_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_F_alpha_dropout_export.pt2 inputshape=[16],[2,16],[3,12,16],[5,7,9,11],[2,3,5,7]") != 0:
            return False

        # ncnn inference
        import test_F_alpha_dropout_export_ncnn
        b = test_F_alpha_dropout_export_ncnn.test_inference()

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
