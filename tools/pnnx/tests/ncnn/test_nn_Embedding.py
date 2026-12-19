# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.embed_0 = nn.Embedding(embedding_dim=128, num_embeddings=10)

    def forward(self, x, q):
        x = self.embed_0(x)
        q = self.embed_0(q)
        return x, q

def test():
    net = Model().half().float()
    net.eval()

    torch.manual_seed(0)
    x = torch.randint(10, (13,), dtype=torch.int)
    q = torch.randint(10, (2, 13), dtype=torch.int)

    a = net(x, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, q))
        mod.save("test_nn_Embedding.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_nn_Embedding.pt inputshape=[13]i32,[2,13]i32") != 0:
            return False

        # ncnn inference
        import test_nn_Embedding_ncnn
        b = test_nn_Embedding_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, q))
        torch.export.save(ep, "test_nn_Embedding_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_nn_Embedding_export.pt2 inputshape=[13]i32,[2,13]i32") != 0:
            return False

        # ncnn inference
        import test_nn_Embedding_export_ncnn
        b = test_nn_Embedding_export_ncnn.test_inference()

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
