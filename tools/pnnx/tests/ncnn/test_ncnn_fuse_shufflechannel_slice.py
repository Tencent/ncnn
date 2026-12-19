# Copyright 2022 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.conv = nn.Conv2d(in_channels=14, out_channels=24, kernel_size=1)

    def channel_shuffle(self, x):
        batchsize, num_channels, height, width = x.data.size()
        assert (num_channels % 4 == 0)
        x = x.reshape(batchsize * num_channels // 2, 2, height * width)
        x = x.permute(1, 0, 2)
        x = x.reshape(2, -1, num_channels // 2, height, width)
        return x[0], x[1]

    def forward(self, x):
        x = self.conv(x)
        x0, x1 = self.channel_shuffle(x)
        return x0, x1

def test():
    net = Model().half().float()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 14, 5, 6)

    a = net(x)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, x)
        mod.save("test_ncnn_fuse_shufflechannel_slice.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_ncnn_fuse_shufflechannel_slice.pt inputshape=[1,14,5,6]") != 0:
            return False

        # ncnn inference
        import test_ncnn_fuse_shufflechannel_slice_ncnn
        b = test_ncnn_fuse_shufflechannel_slice_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x,))
        torch.export.save(ep, "test_ncnn_fuse_shufflechannel_slice_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_ncnn_fuse_shufflechannel_slice_export.pt2 inputshape=[1,14,5,6]") != 0:
            return False

        # ncnn inference
        import test_ncnn_fuse_shufflechannel_slice_export_ncnn
        b = test_ncnn_fuse_shufflechannel_slice_export_ncnn.test_inference()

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
