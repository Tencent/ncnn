# Copyright 2022 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, a0, a1, q0, q1):
        a = torch.bmm(a0, a1)
        q = torch.bmm(q0, q1)
        return a, q

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    a0 = torch.rand(10, 23, 14)
    a1 = torch.rand(10, 14, 5)
    q0 = torch.rand(2, 7, 11)
    q1 = torch.rand(2, 11, 13)

    a = net(a0, a1, q0, q1)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (a0, a1, q0, q1))
        mod.save("test_torch_bmm.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_torch_bmm.pt inputshape=[10,23,14],[10,14,5],[2,7,11],[2,11,13]") != 0:
            return False

        # ncnn inference
        import test_torch_bmm_ncnn
        b = test_torch_bmm_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (a0, a1, q0, q1))
        torch.export.save(ep, "test_torch_bmm_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_torch_bmm_export.pt2 inputshape=[10,23,14],[10,14,5],[2,7,11],[2,11,13]") != 0:
            return False

        # ncnn inference
        import test_torch_bmm_export_ncnn
        b = test_torch_bmm_export_ncnn.test_inference()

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
