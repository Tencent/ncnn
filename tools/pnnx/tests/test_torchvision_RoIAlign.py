# Copyright 2022 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
from packaging import version
import torch.nn as nn
import torch.nn.functional as F
import torchvision

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.roi_align = torchvision.ops.RoIAlign(output_size=(3,3), spatial_scale=0.25, sampling_ratio=3, aligned=False)
        self.rois = nn.Parameter(torch.tensor([[0, 0, 10, 12, 20]], dtype=torch.float))

    def forward(self, x):
        x = self.roi_align(x, self.rois)
        return x

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 12, 64, 64)

    a = net(x)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, x)
        mod.save("test_torchvision_RoIAlign.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_torchvision_RoIAlign.pt inputshape=[1,12,64,64]") != 0:
            return False

        # pnnx inference
        import test_torchvision_RoIAlign_pnnx
        b = test_torchvision_RoIAlign_pnnx.test_inference()

        if not (torch.equal(a, b)):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x,))
        torch.export.save(ep, "test_torchvision_RoIAlign_export.pt2")

        # exported program to pnnx
        if os.system("../src/pnnx test_torchvision_RoIAlign_export.pt2 inputshape=[1,12,64,64]") != 0:
            return False

        # pnnx inference
        import test_torchvision_RoIAlign_export_pnnx
        b = test_torchvision_RoIAlign_export_pnnx.test_inference()

        if not (torch.equal(a, b)):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
