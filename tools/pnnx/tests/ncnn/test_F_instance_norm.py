# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, q):
        x = F.instance_norm(x, None, None, None, None, True, 0.1, 1e-5)
        y = F.instance_norm(y, None, None, None, None, True, 0.1, 1e-3)
        q = F.instance_norm(q, None, None, None, None, True, 0.1, 1e-5)
        return x, y, q

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 10, 12, 16)
    y = torch.rand(1, 10, 3, 12, 16)
    q = torch.rand(2, 10, 12, 16)

    a = net(x, y, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, q))
        mod.save("test_F_instance_norm.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_F_instance_norm.pt inputshape=[1,10,12,16],[1,10,3,12,16],[2,10,12,16]") != 0:
            return False

        # ncnn inference
        import test_F_instance_norm_ncnn
        b = test_F_instance_norm_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-3, 1e-3):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, q))
        torch.export.save(ep, "test_F_instance_norm_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_F_instance_norm_export.pt2 inputshape=[1,10,12,16],[1,10,3,12,16],[2,10,12,16]") != 0:
            return False

        # ncnn inference
        import test_F_instance_norm_export_ncnn
        b = test_F_instance_norm_export_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-3, 1e-3):
                return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
