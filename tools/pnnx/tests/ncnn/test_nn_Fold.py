# Copyright 2022 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.fold_0 = nn.Fold(output_size=22, kernel_size=3)
        self.fold_1 = nn.Fold(output_size=(17,18), kernel_size=(2,4), stride=(2,1), padding=2, dilation=1)
        self.fold_2 = nn.Fold(output_size=(5,11), kernel_size=(2,3), stride=1, padding=(2,4), dilation=(1,2))

    def forward(self, x, y, z, q):
        x = self.fold_0(x)
        y = self.fold_1(y)
        z = self.fold_2(z)
        q = self.fold_0(q)

        return x, y, z, q

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 108, 400)
    y = torch.rand(1, 96, 190)
    z = torch.rand(1, 36, 120)
    q = torch.rand(2, 108, 400)

    a = net(x, y, z, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, q))
        mod.save("test_nn_Fold.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_nn_Fold.pt inputshape=[1,108,400],[1,96,190],[1,36,120],[2,108,400]") != 0:
            return False

        # ncnn inference
        import test_nn_Fold_ncnn
        b = test_nn_Fold_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z, q))
        torch.export.save(ep, "test_nn_Fold_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_nn_Fold_export.pt2 inputshape=[1,108,400],[1,96,190],[1,36,120],[2,108,400]") != 0:
            return False

        # ncnn inference
        import test_nn_Fold_export_ncnn
        b = test_nn_Fold_export_ncnn.test_inference()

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
