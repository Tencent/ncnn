# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import os

import numpy as np
import torch
import torch.nn as nn
import ncnn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x):
        e = torch.tensor([])
        return torch.cat([e, x], dim=-2)


def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 4, 8)

    a = net(x)

    # export torchscript
    mod = torch.jit.trace(net, x)
    mod.save("test_pnnx_eliminate_empty_cat.pt")

    # torchscript to pnnx
    if os.system("../../src/pnnx test_pnnx_eliminate_empty_cat.pt inputshape=[1,4,8]f32") != 0:
        return False

    # ncnn inference
    net = ncnn.Net()
    if net.load_param("test_pnnx_eliminate_empty_cat.ncnn.param") != 0:
        return False
    if net.load_model("test_pnnx_eliminate_empty_cat.ncnn.bin") != 0:
        return False

    input_names = net.input_names()
    output_names = net.output_names()
    if len(input_names) != 1 or len(output_names) != 1:
        return False

    ex = net.create_extractor()
    if ex.input(input_names[0], ncnn.Mat(x.numpy())) != 0:
        return False
    ret, out = ex.extract(output_names[0])
    if ret != 0:
        return False

    b = torch.from_numpy(np.array(out).copy())
    return a.shape == b.shape and torch.allclose(a, b)


if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
