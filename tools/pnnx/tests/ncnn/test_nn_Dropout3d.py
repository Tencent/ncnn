# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.dropout_0 = nn.Dropout3d()
        self.dropout_1 = nn.Dropout3d(p=0.7)

    def forward(self, x, y, q):
        x = self.dropout_0(x)
        y = self.dropout_1(y)
        q = F.max_pool3d(q, 1)
        q = self.dropout_0(q)
        x = F.relu(x)
        y = F.relu(y)
        q = F.relu(q)
        return x, y, q

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(12, 6, 8, 16)
    y = torch.rand(3, 4, 5, 6)
    q = torch.rand(2, 3, 4, 5, 6)

    a = net(x, y, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, q))
        mod.save("test_nn_Dropout3d.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_nn_Dropout3d.pt inputshape=[12,6,8,16],[3,4,5,6],[2,3,4,5,6]") != 0:
            return False

        # ncnn inference
        import test_nn_Dropout3d_ncnn
        b = test_nn_Dropout3d_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, q))
        torch.export.save(ep, "test_nn_Dropout3d_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_nn_Dropout3d_export.pt2 inputshape=[12,6,8,16],[3,4,5,6],[2,3,4,5,6]") != 0:
            return False

        # ncnn inference
        import test_nn_Dropout3d_export_ncnn
        b = test_nn_Dropout3d_export_ncnn.test_inference()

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
