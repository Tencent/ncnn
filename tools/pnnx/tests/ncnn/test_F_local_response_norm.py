# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y):
        x = F.local_response_norm(x, 4)
        x = F.local_response_norm(x, size=4, alpha=0.001, beta=0.2, k=1.9)
        y = F.local_response_norm(y, 4)
        y = F.local_response_norm(y, size=4, alpha=0.001, beta=0.2, k=1.9)
        return x, y

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 3, 12, 16)
    y = torch.rand(2, 3, 12, 16)

    a = net(x, y)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y))
        mod.save("test_F_local_response_norm.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_F_local_response_norm.pt inputshape=[1,3,12,16],[2,3,12,16]") != 0:
            return False

        # ncnn inference
        import test_F_local_response_norm_ncnn
        b = test_F_local_response_norm_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y))
        torch.export.save(ep, "test_F_local_response_norm_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_F_local_response_norm_export.pt2 inputshape=[1,3,12,16],[2,3,12,16]") != 0:
            return False

        # ncnn inference
        import test_F_local_response_norm_export_ncnn
        b = test_F_local_response_norm_export_ncnn.test_inference()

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
