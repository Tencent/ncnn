# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torchvision.models as models
from packaging import version

def test():
    net = models.squeezenet1_1()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 3, 224, 224)

    a = net(x)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, x)
        mod.save("test_squeezenet1_1.pt")

        # torchscript to pnnx
        if version.parse(torch.__version__) >= version.parse('2.0'):
            if os.system("../src/pnnx test_squeezenet1_1.pt") != 0:
                return False
        else:
            if os.system("../src/pnnx test_squeezenet1_1.pt inputshape=[1,3,224,224]") != 0:
                return False

        # pnnx inference
        import test_squeezenet1_1_pnnx
        b = test_squeezenet1_1_pnnx.test_inference()

        if not (torch.equal(a, b)):
            return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x,))
    torch.export.save(ep, "test_squeezenet1_1_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_squeezenet1_1_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_squeezenet1_1_export_pnnx
    b = test_squeezenet1_1_export_pnnx.test_inference()

    return torch.equal(a, b)

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
