# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.w1 = nn.Parameter(torch.rand(10, 128))

    def forward(self, y, q):
        y = F.embedding(y, self.w1)
        q = F.embedding(q, self.w1)
        return y, q

def test():
    net = Model().half().float()
    net.eval()

    torch.manual_seed(0)
    y = torch.randint(10, (1, 11), dtype=torch.int)
    q = torch.randint(10, (2, 11), dtype=torch.int)

    a = net(y, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (y, q))
        mod.save("test_F_embedding.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_F_embedding.pt inputshape=[1,11]i32,[2,11]i32") != 0:
            return False

        # ncnn inference
        import test_F_embedding_ncnn
        b = test_F_embedding_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (y, q))
        torch.export.save(ep, "test_F_embedding_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_F_embedding_export.pt2 inputshape=[1,11]i32,[2,11]i32") != 0:
            return False

        # ncnn inference
        import test_F_embedding_export_ncnn
        b = test_F_embedding_export_ncnn.test_inference()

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
