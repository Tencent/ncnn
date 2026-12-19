# Copyright 2022 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
from packaging import version
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, a0, a1):
        a = torch.bmm(a0, a1)
        return a

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    a0 = torch.rand(10, 23, 14)
    a1 = torch.rand(10, 14, 5)

    a = net(a0, a1)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (a0, a1))
        mod.save("test_torch_bmm.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_torch_bmm.pt inputshape=[10,23,14],[10,14,5]") != 0:
            return False

        # pnnx inference
        import test_torch_bmm_pnnx
        b = test_torch_bmm_pnnx.test_inference()

        if not (torch.equal(a, b)):
            return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (a0, a1))
    torch.export.save(ep, "test_torch_bmm_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_torch_bmm_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_torch_bmm_export_pnnx
    c = test_torch_bmm_export_pnnx.test_inference()

    return torch.equal(a, c)

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
