# Copyright 2022 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
from packaging import version
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.w0 = nn.Parameter(torch.zeros(1, 12, 52))
        self.w1 = nn.Parameter(torch.ones(1, 12, 52))
        self.w2 = nn.Parameter(torch.ones(1, 12, 52))

    def forward(self, x):
        x = x + 0
        x = x * 1 / 1
        x = 0 + 1 * x
        x = x + self.w0 * self.w1
        x = x * self.w2
        return x

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 12, 52)

    a = net(x)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, x)
        mod.save("test_pnnx_eliminate_noop_math.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_pnnx_eliminate_noop_math.pt inputshape=[1,12,52]") != 0:
            return False

        # pnnx inference
        import test_pnnx_eliminate_noop_math_pnnx
        b = test_pnnx_eliminate_noop_math_pnnx.test_inference()

        if not (torch.equal(a, b)):
            return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x,))
    torch.export.save(ep, "test_pnnx_eliminate_noop_math_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_pnnx_eliminate_noop_math_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_pnnx_eliminate_noop_math_export_pnnx
    b = test_pnnx_eliminate_noop_math_export_pnnx.test_inference()

    return torch.equal(a, b)

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
