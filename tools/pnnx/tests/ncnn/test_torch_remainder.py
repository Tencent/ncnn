# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def forward(self, x, y, z, w, q):
        x = torch.floor(x * 16) - 8
        y = torch.floor(y * 4) - 1.5
        out0 = torch.remainder(x, y)
        out1 = x % 2.0
        out2 = x.remainder(-2.0)
        out3 = torch.remainder(5.0, y)
        out4 = torch.fmod(x + 0.25, y)
        out5 = torch.fmod(torch.full_like(y, 5.25), y)
        out6 = torch.remainder(z, w)
        out7 = F.max_pool2d(torch.remainder(z, q), 1)
        return out0, out1, out2, out3, out4, out5, out6, out7

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 29)
    y = torch.rand(1, 29)
    z = torch.rand(2, 3, 4)
    w = torch.rand(4)
    q = torch.rand(1, 2, 3, 4)

    a = net(x, y, z, w, q)

    # export torchscript
    mod = torch.jit.trace(net, (x, y, z, w, q))
    mod.save("test_torch_remainder.pt")

    # torchscript to pnnx
    import os
    if os.system("../../src/pnnx test_torch_remainder.pt inputshape=[1,29],[1,29],[2,3,4],[4],[1,2,3,4] fp16=0") != 0:
        return False

    # ncnn inference
    import test_torch_remainder_ncnn
    b = test_torch_remainder_ncnn.test_inference()

    if len(a) != len(b):
        return False
    for a0, b0 in zip(a, b):
        if not torch.allclose(a0, b0, 1e-4, 1e-4):
            return False
    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
