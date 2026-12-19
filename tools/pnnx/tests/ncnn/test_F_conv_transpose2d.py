# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.w2 = nn.Parameter(torch.rand(6, 12, 4, 4))
        self.b2 = nn.Parameter(torch.rand(12))
        self.w3 = nn.Parameter(torch.rand(12, 2, 3, 3))

    def forward(self, x, w0, w1, b1, y, q):
        x = F.conv_transpose2d(x, w0, None, stride=(2,2), padding=(1,1), output_padding=(1,1))
        x = F.conv_transpose2d(x, w1, b1, stride=(1,2), padding=(2,1), dilation=(2,1), groups=2)

        y = F.conv_transpose2d(y, self.w2, self.b2, stride=(2,2), padding=(1,1), output_padding=(1,1))
        y = F.conv_transpose2d(y, self.w3, None, stride=(1,2), padding=(2,1), dilation=(2,1), groups=3)
        q = F.conv_transpose2d(q, w0, None, stride=(2,2), padding=(1,1), output_padding=(1,1))
        q = F.conv_transpose2d(q, w1, b1, stride=(1,2), padding=(2,1), dilation=(2,1), groups=2)
        return x, y, q

def test():
    net = Model().half().float()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 12, 22, 32)
    w0 = torch.rand(12, 16, 3, 3)
    w1 = torch.rand(16, 8, 5, 5)
    b1 = torch.rand(16)
    y = torch.rand(1, 6, 5, 6)
    q = torch.rand(2, 12, 22, 32)

    inputs = (x, w0, w1, b1, y, q)
    a0, a1, a2 = net(*inputs)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, inputs)
        mod.save("test_F_conv_transpose2d.pt")

        # torchscript to pnnx
        os.system("../../src/pnnx test_F_conv_transpose2d.pt inputshape=[1,12,22,32],[12,16,3,3],[16,8,5,5],[16],[1,6,5,6],[2,12,22,32]")

        # ncnn inference
        import test_F_conv_transpose2d_ncnn
        b0, b1, b2 = test_F_conv_transpose2d_ncnn.test_inference()

        if a0.shape != b0.shape or a1.shape != b1.shape or a2.shape != b2.shape:
            return False
        if not (torch.allclose(a0, b0, 1e-4, 1e-4) and torch.allclose(a1, b1, 1e-4, 1e-4) and torch.allclose(a2, b2, 1e-4, 1e-4)):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export pt2
        ep = torch.export.export(net, inputs)
        torch.export.save(ep, "test_F_conv_transpose2d_export.pt2")

        # pt2 to pnnx
        os.system("../../src/pnnx test_F_conv_transpose2d_export.pt2 inputshape=[1,12,22,32],[12,16,3,3],[16,8,5,5],[16],[1,6,5,6],[2,12,22,32]")

        # ncnn inference
        import test_F_conv_transpose2d_export_ncnn
        b0, b1, b2 = test_F_conv_transpose2d_export_ncnn.test_inference()

        if a0.shape != b0.shape or a1.shape != b1.shape or a2.shape != b2.shape:
            return False
        if not (torch.allclose(a0, b0, 1e-4, 1e-4) and torch.allclose(a1, b1, 1e-4, 1e-4) and torch.allclose(a2, b2, 1e-4, 1e-4)):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
