# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import pnnx

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x):
        x = F.relu(x)
        return x

def test_convert():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 16)

    a0 = net(x)

    if version.parse(torch.__version__) < version.parse('2.16'):
        mod = torch.jit.trace(net, x)
        mod.save("test_F_relu_nconvert.pt")

        net2 = pnnx.convert("test_F_relu_nconvert.pt", x)

        b0 = net2(x)

        assert torch.equal(a0, b0)

    if version.parse(torch.__version__) >= version.parse('2.11'):
        ep = torch.export.export(net, (x,))
        torch.export.save(ep, "test_F_relu_nconvert.pt2")

        net2 = pnnx.convert("test_F_relu_nconvert.pt2", x)

        b0 = net2(x)

        assert torch.equal(a0, b0)

def test_convert_scalar():
    if version.parse(torch.__version__) < version.parse('2.11'):
        return

    net = Model().eval()
    x = torch.tensor(1.5)
    a = net(x)

    ep = torch.export.export(net, (x,))
    torch.export.save(ep, "test_scalar_convert.pt2")
    net2 = pnnx.convert("test_scalar_convert.pt2", input_shapes=[], input_types="f32")
    assert torch.equal(a, net2(x))
    net2 = pnnx.convert("test_scalar_convert.pt2", input_shapes=[], input_types=["f32"])
    assert torch.equal(a, net2(x))

    net2 = pnnx.convert("test_scalar_convert.pt2", input_shapes=[], input_types="f32", input_shapes2=[])
    assert torch.equal(a, net2(x))

    for path in ("test_scalar_convert.pt", "test_scalar_convert"):
        torch.export.save(ep, path)
        net2 = pnnx.convert(path)
        assert torch.equal(a, net2(x))
