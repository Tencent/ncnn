# Copyright 2023 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, z, w, q):
        x = x.clone()
        y = y.clone()
        z = z.clone()
        w = w.clone()
        q = F.max_pool2d(q, 1)
        q = q.clone()
        xx = x[1]
        x[...,1] = x[...,-1] * 3
        x[:,:,3,:2].clamp_(0, 0.5)
        x[:,:,3,:2] = x[:,:,3,:2].exp_()
        xx[2:4,...] += 1
        x[:,:,:,:] = x[:,:,:,:] / 2
        y[...,-1,-5:-1] = y[...,-4,1:5] - 11
        z[:1] = z[-1:] * z[3:4]
        w[100:] = w[4:24] + 23
        q[:,1:2,:,:] = q[:,0:1,:,:] + 1
        q[:,:,1:5,2:6] = q[:,:,1:5,7:11] * 2
        return x, y, z, w, q

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(18, 15, 19, 20)
    y = torch.rand(15, 19, 20)
    z = torch.rand(19, 20)
    w = torch.rand(120)
    q = torch.rand(2, 3, 6, 12)

    a = net(x, y, z, w, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, w, q))
        mod.save("test_Tensor_slice_copy.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_Tensor_slice_copy.pt inputshape=[18,15,19,20],[15,19,20],[19,20],[120],[2,3,6,12]") != 0:
            return False

        # ncnn inference
        import test_Tensor_slice_copy_ncnn
        b = test_Tensor_slice_copy_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, y, z, w, q))
        torch.export.save(ep, "test_Tensor_slice_copy_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_Tensor_slice_copy_export.pt2 inputshape=[18,15,19,20],[15,19,20],[19,20],[120],[2,3,6,12]") != 0:
            return False

        # ncnn inference
        import test_Tensor_slice_copy_export_ncnn
        b = test_Tensor_slice_copy_export_ncnn.test_inference()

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
