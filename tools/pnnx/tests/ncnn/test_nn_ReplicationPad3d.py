# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.pad_0 = nn.ReplicationPad3d(2)
        self.pad_1 = nn.ReplicationPad3d(padding=(1,2,3,4,5,6))
        self.pad_2 = nn.ReplicationPad3d(padding=(1,0,2,0,0,3))

    def forward(self, x, y):
        x = self.pad_0(x)
        x = self.pad_1(x)
        x = self.pad_2(x)
        y = self.pad_0(y)
        y = self.pad_1(y)
        y = self.pad_2(y)
        return x, y

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 12, 13, 13, 13)
    y = torch.rand(2, 12, 13, 13, 13)

    a = net(x, y)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y))
        mod.save("test_nn_ReplicationPad3d.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_nn_ReplicationPad3d.pt inputshape=[1,12,13,13,13],[2,12,13,13,13]") != 0:
            return False

        # ncnn inference
        import test_nn_ReplicationPad3d_ncnn
        b = test_nn_ReplicationPad3d_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y))
        torch.export.save(ep, "test_nn_ReplicationPad3d_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_nn_ReplicationPad3d_export.pt2 inputshape=[1,12,13,13,13],[2,12,13,13,13]") != 0:
            return False

        # ncnn inference
        import test_nn_ReplicationPad3d_export_ncnn
        b = test_nn_ReplicationPad3d_export_ncnn.test_inference()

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
