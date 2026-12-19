# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x):
        x = F.pixel_unshuffle(x, 4)
        x = F.pixel_unshuffle(x, 2)
        return x

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 3, 128, 128)

    a = net(x)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, x)
        mod.save("test_F_pixel_unshuffle.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_F_pixel_unshuffle.pt inputshape=[1,3,128,128]") != 0:
            return False

        # pnnx inference
        import test_F_pixel_unshuffle_pnnx
        b = test_F_pixel_unshuffle_pnnx.test_inference()

        if not (torch.equal(a, b)):
            return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x,))
    torch.export.save(ep, "test_F_pixel_unshuffle_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_F_pixel_unshuffle_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_F_pixel_unshuffle_export_pnnx
    c = test_F_pixel_unshuffle_export_pnnx.test_inference()

    return torch.equal(a, c)

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
