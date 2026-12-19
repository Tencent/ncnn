# Copyright 2025 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
from packaging import version
import torch.nn as nn
import torch.nn.functional as F

class pixel_shuffle(nn.Module):
    def __init__(self, upscale=2):
        super(pixel_shuffle, self).__init__()
        self.upscale = upscale
                                
    def forward(self, x):
        n, c, h, w = x.shape
        upscale = self.upscale
        c //= upscale ** 2
        x = x.view(n, c, upscale, upscale, h, w)
        x = x.permute(0, 1, 4, 2, 5, 3).contiguous()
        x = x.view(n, c, h * upscale, w * upscale)

        return x

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.up_0 = pixel_shuffle(2)
        self.up_1 = pixel_shuffle(4)

    def forward(self, x):
        x = self.up_0(x)
        x = self.up_1(x)
        return x

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 64, 15, 15)

    a0 = net(x)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, x)
        mod.save("test_pnnx_fuse_pixel_shuffle.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_pnnx_fuse_pixel_shuffle.pt inputshape=[1,64,15,15]") != 0:
            return False

        # pnnx inference
        import test_pnnx_fuse_pixel_shuffle_pnnx
        b0 = test_pnnx_fuse_pixel_shuffle_pnnx.test_inference()

        if not (torch.equal(a0, b0)):
            return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x,))
    torch.export.save(ep, "test_pnnx_fuse_pixel_shuffle_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_pnnx_fuse_pixel_shuffle_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_pnnx_fuse_pixel_shuffle_export_pnnx
    b0 = test_pnnx_fuse_pixel_shuffle_export_pnnx.test_inference()

    return torch.equal(a0, b0)

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
