# Copyright 2022 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torchvision
import torchvision.models as models
from packaging import version

def test():
    if version.parse(torchvision.__version__) < version.parse('0.12'):
        return True

    net = models.vit_b_32()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 3, 224, 224)

    a = net(x)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        if version.parse(torch.__version__) >= version.parse('1.12.0'):
            mod = torch.jit.trace(net, x, check_trace=False)
        else:
            mod = torch.jit.trace(net, x)
        mod.save("test_vit_b_32.pt")

        # torchscript to pnnx
        if version.parse(torch.__version__) >= version.parse('2.0'):
            if os.system("../src/pnnx test_vit_b_32.pt") != 0:
                return False
        else:
            if os.system("../src/pnnx test_vit_b_32.pt inputshape=[1,3,224,224]") != 0:
                return False

        # pnnx inference
        import test_vit_b_32_pnnx
        b = test_vit_b_32_pnnx.test_inference()

        if a.shape != b.shape:
            return False
        if not (torch.allclose(a, b, 1e-4, 1e-4)):
            return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x,))
    torch.export.save(ep, "test_vit_b_32_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_vit_b_32_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_vit_b_32_export_pnnx
    b = test_vit_b_32_export_pnnx.test_inference()

    return a.shape == b.shape and torch.allclose(a, b, 1e-4, 1e-4)

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
