# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, q):
        y = x.reshape(12, 128, 127)

        x = F.max_pool2d(x, kernel_size=3)
        x = F.max_pool2d(x, kernel_size=4, stride=2, padding=2, dilation=1)
        x = F.max_pool2d(x, kernel_size=(1,3), stride=1, padding=(0,1), dilation=1, return_indices=False, ceil_mode=False)
        x = F.max_pool2d(x, kernel_size=(4,5), stride=(1,2), padding=(1,2), dilation=1, return_indices=False, ceil_mode=True)
        x = F.max_pool2d(x, kernel_size=(2,3), stride=1, padding=1, dilation=(1,1), return_indices=False, ceil_mode=False)
        x = F.max_pool2d(x, kernel_size=2, stride=1, padding=0, dilation=1, return_indices=False, ceil_mode=True)

        y = F.max_pool2d(y, kernel_size=3)
        y = F.max_pool2d(y, kernel_size=4, stride=2, padding=2, dilation=1)
        y = F.max_pool2d(y, kernel_size=(1,3), stride=1, padding=(0,1), dilation=1, return_indices=False, ceil_mode=False)
        y = F.max_pool2d(y, kernel_size=(4,5), stride=(1,2), padding=(1,2), dilation=1, return_indices=False, ceil_mode=True)
        y = F.max_pool2d(y, kernel_size=(2,3), stride=1, padding=1, dilation=(1,1), return_indices=False, ceil_mode=False)
        y = F.max_pool2d(y, kernel_size=2, stride=1, padding=0, dilation=1, return_indices=False, ceil_mode=True)

        a = F.max_pool2d(q, kernel_size=2, stride=3, ceil_mode=True)
        b = F.max_pool2d(q[:, :, :4, :4], kernel_size=(5,2), stride=(2,3), ceil_mode=True)
        q = F.max_pool2d(q, kernel_size=3)
        q = F.max_pool2d(q, kernel_size=(2,3), stride=1, padding=1, dilation=(1,1), return_indices=False, ceil_mode=False)
        return x, y, q, a, b
        #x, indices1 = F.max_pool2d(x, kernel_size=2, padding=1, dilation=1, return_indices=True, ceil_mode=False)
        #x, indices2 = F.max_pool2d(x, kernel_size=(5,4), stride=1, padding=2, dilation=1, return_indices=True, ceil_mode=False)
        #return x, indices1, indices2

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 12, 128, 127)
    q = torch.rand(2, 3, 16, 18)

    a = net(x, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, q))
        mod.save("test_F_max_pool2d.pt")

        # torchscript to pnnx
        os.system("../../src/pnnx test_F_max_pool2d.pt inputshape=[1,12,128,127],[2,3,16,18] inputshape2=[1,12,128,127],[2,3,18,16]")

        # ncnn inference
        import test_F_max_pool2d_ncnn
        b = test_F_max_pool2d_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export pt2
        ep = torch.export.export(net, (x, q))
        torch.export.save(ep, "test_F_max_pool2d_export.pt2")

        # pt2 to pnnx
        os.system("../../src/pnnx test_F_max_pool2d_export.pt2 inputshape=[1,12,128,127],[2,3,16,18]")

        # ncnn inference
        import test_F_max_pool2d_export_ncnn
        b = test_F_max_pool2d_export_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
                return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
