# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import os

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x):
        return torch.as_strided(
            torch.cat([torch.empty(0), x.transpose(0, 1)], dim=0),
            (6,),
            (1,),
        )


def test():
    net = Model()
    net.eval()

    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)

    a = net(x)

    # export torchscript
    mod = torch.jit.trace(net, x)
    mod.save("test_pnnx_eliminate_empty_cat_layout.pt")

    # torchscript to pnnx
    if os.system("../src/pnnx test_pnnx_eliminate_empty_cat_layout.pt inputshape=[2,3]f32") != 0:
        return False

    # pnnx inference with the same input
    import test_pnnx_eliminate_empty_cat_layout_pnnx
    b = test_pnnx_eliminate_empty_cat_layout_pnnx.Model()(x)

    return torch.equal(a, b)


if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
