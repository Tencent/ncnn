# Copyright 2023 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x):
        out0 = x + 3
        out1 = x - 4j
        out2 = x * (1.2-0.9j - out0)
        return out0, out1, out2

def test():
    if version.parse(torch.__version__) < version.parse('1.9'):
        return True

    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(3, 15, dtype=torch.complex64)

    a = net(x)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x))
        mod.save("test_ir_complex.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_ir_complex.pt inputshape=[3,15]c64") != 0:
            return False

        # pnnx inference
        import test_ir_complex_pnnx
        b = test_ir_complex_pnnx.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if not torch.equal(a0, b0):
                return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x,))
    torch.export.save(ep, "test_ir_complex_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_ir_complex_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_ir_complex_export_pnnx
    b = test_ir_complex_export_pnnx.test_inference()

    if len(a) != len(b):
        return False
    for a0, b0 in zip(a, b):
        if a0.dtype != b0.dtype or a0.shape != b0.shape or not torch.equal(a0, b0):
            return False
    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
