# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
from packaging import version
import torchvision.models as models

def test():
    net = models.mobilenet_v3_small().half().float()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 3, 224, 224)

    a = net(x)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, x)
        mod.save("test_mobilenet_v3_small.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_mobilenet_v3_small.pt inputshape=[1,3,224,224]") != 0:
            return False

        # ncnn inference
        import test_mobilenet_v3_small_ncnn
        b = test_mobilenet_v3_small_ncnn.test_inference()

        if a.shape != b.shape or not torch.allclose(a, b, 1e-2, 1e-2):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x,))
        torch.export.save(ep, "test_mobilenet_v3_small_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_mobilenet_v3_small_export.pt2 inputshape=[1,3,224,224]") != 0:
            return False

        # ncnn inference
        import test_mobilenet_v3_small_export_ncnn
        b = test_mobilenet_v3_small_export_ncnn.test_inference()

        if a.shape != b.shape or not torch.allclose(a, b, 1e-2, 1e-2):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
