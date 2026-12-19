# Copyright 2022 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.unfold_0 = nn.Unfold(kernel_size=3)
        self.unfold_1 = nn.Unfold(kernel_size=(2,4), stride=(2,1), padding=2, dilation=1)
        self.unfold_2 = nn.Unfold(kernel_size=(1,3), stride=1, padding=(2,4), dilation=(1,2))

    def forward(self, x):
        x0 = self.unfold_0(x)
        x1 = self.unfold_1(x)
        x2 = self.unfold_2(x)

        return x0, x1, x2

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 12, 64, 64)

    a0, a1, a2 = net(x)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, x)
        mod.save("test_nn_Unfold.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_nn_Unfold.pt inputshape=[1,12,64,64]") != 0:
            return False

        # pnnx inference
        import test_nn_Unfold_pnnx
        b0, b1, b2 = test_nn_Unfold_pnnx.test_inference()

        if not (torch.equal(a0, b0) and torch.equal(a1, b1) and torch.equal(a2, b2)):
            return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x,))
    torch.export.save(ep, "test_nn_Unfold_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_nn_Unfold_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_nn_Unfold_export_pnnx
    c0, c1, c2 = test_nn_Unfold_export_pnnx.test_inference()

    return torch.equal(a0, c0) and torch.equal(a1, c1) and torch.equal(a2, c2)

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
