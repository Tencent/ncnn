# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, z):
        x = torch.mean(x, dim=0, keepdim=False)
        y = torch.mean(y, dim=(1,2), keepdim=False)
        z = torch.mean(z, dim=(0,3), keepdim=True)
        return x, y, z

class ModelBatch(nn.Module):
    def __init__(self):
        super(ModelBatch, self).__init__()

    def forward(self, x):
        x0 = torch.mean(x, dim=2, keepdim=False)
        x1 = torch.mean(x, dim=(1,3), keepdim=True)
        return x0, x1

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(3, 16)
    y = torch.rand(5, 9, 11)
    z = torch.rand(8, 5, 9, 10)

    a = net(x, y, z)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z))
        mod.save("test_torch_mean.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_torch_mean.pt inputshape=[3,16],[5,9,11],[8,5,9,10]") != 0:
            return False

        # ncnn inference
        import test_torch_mean_ncnn
        b = test_torch_mean_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z))
        torch.export.save(ep, "test_torch_mean_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_torch_mean_export.pt2 inputshape=[3,16],[5,9,11],[8,5,9,10]") != 0:
            return False

        # ncnn inference
        import test_torch_mean_export_ncnn
        b = test_torch_mean_export_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    return test_batch()

def test_batch():
    net = ModelBatch()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(2, 3, 5, 7)

    a = net(x)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, x)
        mod.save("test_torch_mean_batch.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_torch_mean_batch.pt inputshape=[2,3,5,7]") != 0:
            return False

        # ncnn inference
        import test_torch_mean_batch_ncnn
        b = test_torch_mean_batch_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x,))
        torch.export.save(ep, "test_torch_mean_batch_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_torch_mean_batch_export.pt2 inputshape=[2,3,5,7]") != 0:
            return False

        # ncnn inference
        import test_torch_mean_batch_export_ncnn
        b = test_torch_mean_batch_export_ncnn.test_inference()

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
