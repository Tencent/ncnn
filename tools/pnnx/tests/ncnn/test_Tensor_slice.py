# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, z, w):
        x = x[:12,1:14:1]
        x = x[...,1:]
        x = x[:,:x.size(1)-1]
        y = y[1:,5:,3:]
        y = y[:,1:13:1,:14]
        y = y[:y.size(1):,:,:]
        z = z[4:]
        z = z[:2,:,:,2:-2:1]
        z = z[:,:,z.size(2)-3:,:]
        w = F.max_pool2d(w, 1)
        w = w[:,1:,:,:]
        w = w[:,:,1:w.size(2)-1,2:-1]
        return x, y, z, w

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(13, 26)
    y = torch.rand(15, 19, 21)
    z = torch.rand(18, 15, 19, 20)
    w = torch.rand(2, 3, 6, 8)

    a = net(x, y, z, w)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, w))
        mod.save("test_Tensor_slice.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_Tensor_slice.pt inputshape=[13,26],[15,19,21],[18,15,19,20],[2,3,6,8]") != 0:
            return False

        # ncnn inference
        import test_Tensor_slice_ncnn
        b = test_Tensor_slice_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z, w))
        torch.export.save(ep, "test_Tensor_slice_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_Tensor_slice_export.pt2 inputshape=[13,26],[15,19,21],[18,15,19,20],[2,3,6,8]") != 0:
            return False

        # ncnn inference
        import test_Tensor_slice_export_ncnn
        b = test_Tensor_slice_export_ncnn.test_inference()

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
