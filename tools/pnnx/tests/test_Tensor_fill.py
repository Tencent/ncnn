# Copyright 2023 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, z):
        x[:2,:].fill_(z[0])
        y[:1,:].fill_(0.22)
        return x + y.fill_(7)

class ModelCopy(Model):
    def forward(self, x, y, z):
        return super().forward(x.clone(), y.clone(), z)

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(6, 16)
    y = torch.rand(6, 16)
    z = torch.rand(1)

    a = net(x, y, z)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z))
        mod.save("test_Tensor_fill.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_Tensor_fill.pt inputshape=[6,16],[6,16],[1]") != 0:
            return False

        # pnnx inference
        import test_Tensor_fill_pnnx
        b = test_Tensor_fill_pnnx.test_inference()

        if not torch.equal(a, b):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # pt2 inference graphs must not mutate external input storage
        ep = torch.export.export(ModelCopy(), (x, y, z))
        torch.export.save(ep, "test_Tensor_fill_export.pt2")

        if os.system("../src/pnnx test_Tensor_fill_export.pt2 inputshape=[6,16],[6,16],[1]") != 0:
            return False

        import test_Tensor_fill_export_pnnx
        b = test_Tensor_fill_export_pnnx.test_inference()
        if not torch.equal(a, b):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
