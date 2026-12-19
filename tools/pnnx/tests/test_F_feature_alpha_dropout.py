# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y):
        x = F.feature_alpha_dropout(x, training=False)
        y = F.feature_alpha_dropout(y, p=0.6, training=False)
        return x, y

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 3, 4, 12, 16)
    y = torch.rand(1, 5, 7, 9, 11)

    a0, a1 = net(x, y)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y))
        mod.save("test_F_feature_alpha_dropout.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_F_feature_alpha_dropout.pt inputshape=[1,3,4,12,16],[1,5,7,9,11]") != 0:
            return False

        # pnnx inference
        import test_F_feature_alpha_dropout_pnnx
        b0, b1 = test_F_feature_alpha_dropout_pnnx.test_inference()

        if not (torch.equal(a0, b0) and torch.equal(a1, b1)):
            return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x, y))
    torch.export.save(ep, "test_F_feature_alpha_dropout_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_F_feature_alpha_dropout_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_F_feature_alpha_dropout_export_pnnx
    c0, c1 = test_F_feature_alpha_dropout_export_pnnx.test_inference()

    return torch.equal(a0, c0) and torch.equal(a1, c1)

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
