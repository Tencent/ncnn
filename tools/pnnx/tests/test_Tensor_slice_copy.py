# Copyright 2022 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, z, w):
        x = x.clone()
        y = y.clone()
        z = z.clone()
        w = w.clone()
        xx = x[8]
        x[2:10,...] += 1
        xx[...,1] = xx[...,-1] * 3
        x1 = x.clone()
        xxx = x[2:-1,11,...]
        x[:,:,3,::2].clamp_(0, 0.5)
        xx[:,3,::2] = xx[:,4,1::2].exp_()
        x[:,:,::2,:] = x1[:,:,::2,:].pow(2)
        xxx[:,:,:] /= 2
        y[...,-1,-5:-1] = y[...,-4,1:5] - 11
        z[:1] = z[-1:] * z[3:4]
        w[80::2] = w[4:84:4] + 23
        return x, y, z, w

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(18, 15, 19, 20)
    y = torch.rand(15, 19, 20)
    z = torch.rand(19, 20)
    w = torch.rand(120)

    a = net(x, y, z, w)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, w))
        mod.save("test_Tensor_slice_copy.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_Tensor_slice_copy.pt inputshape=[18,15,19,20],[15,19,20],[19,20],[120]") != 0:
            return False

        # pnnx inference
        import test_Tensor_slice_copy_pnnx
        b = test_Tensor_slice_copy_pnnx.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if not torch.equal(a0, b0):
                return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x, y, z, w))
    torch.export.save(ep, "test_Tensor_slice_copy_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_Tensor_slice_copy_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_Tensor_slice_copy_export_pnnx
    c = test_Tensor_slice_copy_export_pnnx.test_inference()

    if len(a) != len(c):
        return False
    for a0, c0 in zip(a, c):
        if not torch.equal(a0, c0):
            return False
    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
