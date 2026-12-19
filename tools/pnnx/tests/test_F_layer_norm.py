# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.w3 = nn.Parameter(torch.rand(24))
        self.b3 = nn.Parameter(torch.rand(24))
        self.w4 = nn.Parameter(torch.rand(12, 16))
        self.b4 = nn.Parameter(torch.rand(12, 16))
        self.w5 = nn.Parameter(torch.rand(24))
        self.b5 = nn.Parameter(torch.rand(24))

    def forward(self, x, y, z, w0, b0, w1, b1, w2, b2):
        x = F.layer_norm(x, (24,), w0, b0)
        x = F.layer_norm(x, (12,24), None, None)
        x = F.layer_norm(x, (24,), self.w3, self.b3)

        y = F.layer_norm(y, (16,), None, None, eps=1e-3)
        y = F.layer_norm(y, (12,16), w1, b1)
        y = F.layer_norm(y, (12,16), self.w4, self.b4)

        z = F.layer_norm(z, (24,), w2, b2)
        z = F.layer_norm(z, (12,16,24), None, None, eps=1e-2)
        z = F.layer_norm(z, (24,), self.w5, self.b5)
        return x, y, z

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 12, 24)
    y = torch.rand(2, 3, 12, 16)
    z = torch.rand(1, 10, 12, 16, 24)
    w0 = torch.rand(24)
    b0 = torch.rand(24)
    w1 = torch.rand(12, 16)
    b1 = torch.rand(12, 16)
    w2 = torch.rand(24)
    b2 = torch.rand(24)

    a0, a1, a2 = net(x, y, z, w0, b0, w1, b1, w2, b2)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, w0, b0, w1, b1, w2, b2))
        mod.save("test_F_layer_norm.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_F_layer_norm.pt inputshape=[1,12,24],[2,3,12,16],[1,10,12,16,24],[24],[24],[12,16],[12,16],[24],[24]") != 0:
            return False

        # pnnx inference
        import test_F_layer_norm_pnnx
        ts_b0, ts_b1, ts_b2 = test_F_layer_norm_pnnx.test_inference()

        if not (torch.equal(a0, ts_b0) and torch.equal(a1, ts_b1) and torch.equal(a2, ts_b2)):
            return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x, y, z, w0, b0, w1, b1, w2, b2))
    torch.export.save(ep, "test_F_layer_norm_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_F_layer_norm_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_F_layer_norm_export_pnnx
    c0, c1, c2 = test_F_layer_norm_export_pnnx.test_inference()

    return torch.equal(a0, c0) and torch.equal(a1, c1) and torch.equal(a2, c2)

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
