# Copyright 2022 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, z):
        x = torch.fft.ihfft2(x, norm="backward")
        y = torch.fft.ihfft2(y, dim=(1,3), norm="forward")
        z = torch.fft.ihfft2(z, norm="ortho")
        return x, y, z

def test():
    if version.parse(torch.__version__) < version.parse('1.11'):
        return True

    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 3, 120, 120)
    y = torch.rand(1, 100, 2, 120)
    z = torch.rand(1, 20, 20)

    a = net(x, y, z)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z))
        mod.save("test_torch_fft_ihfft2.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_torch_fft_ihfft2.pt inputshape=[1,3,120,120],[1,100,2,120],[1,20,20]") != 0:
            return False

        # pnnx inference
        import test_torch_fft_ihfft2_pnnx
        b = test_torch_fft_ihfft2_pnnx.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if not torch.equal(a0, b0):
                return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x, y, z))
    torch.export.save(ep, "test_torch_fft_ihfft2_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_torch_fft_ihfft2_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_torch_fft_ihfft2_export_pnnx
    c = test_torch_fft_ihfft2_export_pnnx.test_inference()

    if len(a) != len(c):
        return False
    for a0, c0 in zip(a, c):
        if a0.dtype != c0.dtype or not torch.equal(a0, c0):
            return False
    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
