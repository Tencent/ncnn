# Copyright 2022 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.w2 = nn.Parameter(torch.rand(6, 12, 4, 4, 4))
        self.b2 = nn.Parameter(torch.rand(12))
        self.w3 = nn.Parameter(torch.rand(12, 2, 3, 3, 3))

    def forward(self, y, q):
        y = F.conv_transpose3d(y, self.w2, self.b2, stride=(2,2,2), padding=(1,0,1), output_padding=(1,1,0))
        y = F.conv_transpose3d(y, self.w3, None, stride=(1,1,2), padding=(2,2,1), dilation=(2,2,1), groups=3)
        q = F.conv_transpose3d(q, self.w2, self.b2, stride=(2,2,2), padding=(1,0,1), output_padding=(1,1,0))
        q = F.conv_transpose3d(q, self.w3, None, stride=(1,1,2), padding=(2,2,1), dilation=(2,2,1), groups=3)
        return y, q

def test():
    net = Model().half().float()
    net.eval()

    torch.manual_seed(0)
    y = torch.rand(1, 6, 4, 5, 6)
    q = torch.rand(2, 6, 4, 5, 6)

    a = net(y, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (y, q))
        mod.save("test_F_conv_transpose3d.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_F_conv_transpose3d.pt inputshape=[1,6,4,5,6],[2,6,4,5,6]") != 0:
            return False

        # ncnn inference
        import test_F_conv_transpose3d_ncnn
        b = test_F_conv_transpose3d_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (y, q))
        torch.export.save(ep, "test_F_conv_transpose3d_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_F_conv_transpose3d_export.pt2 inputshape=[1,6,4,5,6],[2,6,4,5,6]") != 0:
            return False

        # ncnn inference
        import test_F_conv_transpose3d_export_ncnn
        b = test_F_conv_transpose3d_export_ncnn.test_inference()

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
