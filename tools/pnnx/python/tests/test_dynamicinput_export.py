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

class Pair(nn.Module):
    def forward(self, x, y):
        return x.relu(), y.relu()

def test_export():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 16)
    x2 = torch.rand(1, 128)

    a0 = net(x)
    a1 = net(x2)

    net_pnnx = pnnx.export(net, "test_F_relu_dexport", x, x2)

    b0 = net_pnnx(x)
    b1 = net_pnnx(x2)

    assert torch.equal(a0, b0) and torch.equal(a1, b1)

    if version.parse('2.11') <= version.parse(torch.__version__) < version.parse('2.16'):
        net_pnnx = pnnx.export(net, "test_F_relu_dexport.pt2", x, x2)

        b0 = net_pnnx(x)
        b1 = net_pnnx(x2)

        assert torch.equal(a0, b0) and torch.equal(a1, b1)

def test_export_pt2_shapes():
    if version.parse(torch.__version__) < version.parse('2.11'):
        return

    net = Model().eval()
    net_pnnx = pnnx.export(net, "test_F_relu_shapes.pt2", input_shapes=[1, 16], input_types="f32",
                           input_shapes2=[1, 32], input_types2="f32")
    for width in (16, 32):
        x = torch.rand(1, width)
        assert torch.equal(net(x), net_pnnx(x))

    x = torch.rand(1, 16)
    x2 = torch.rand(3, 16)
    net_pnnx = pnnx.export(net, "test_F_relu_batch.pt2", x, x2)
    assert torch.equal(net(x), net_pnnx(x))
    assert torch.equal(net(x2), net_pnnx(x2))

    net_pnnx = pnnx.export(net, "test_F_relu_batch_shapes.pt2", input_shapes=[1, 16], input_types="f32",
                           input_shapes2=[3, 16], input_types2="f32")
    assert torch.equal(net(x), net_pnnx(x))
    assert torch.equal(net(x2), net_pnnx(x2))

    net_pnnx = pnnx.export(net, "test_F_relu_batch_default.pt2", x, input_shapes2=[3, 16])
    assert torch.equal(net(x), net_pnnx(x))
    assert torch.equal(net(x2), net_pnnx(x2))

    x2 = torch.rand(3, 1)
    net_pnnx = pnnx.export(net, "test_F_relu_mixed.pt2", x, x2)
    for t in (x, x2, torch.rand(4, 8)):
        assert torch.equal(net(t), net_pnnx(t))

    # use the complete second sample when the first batch is specialized
    args = (torch.rand(1, 4), torch.rand(2, 4))
    args2 = (torch.rand(3, 4), torch.rand(6, 4))
    net = Pair().eval()
    net_pnnx = pnnx.export(net, "test_pair.pt2", args, args2)
    ep = torch.export.load("test_pair.pt2")
    for a, b in zip(ep.example_inputs[0], args2):
        assert torch.equal(a, b)
    for data in (args, args2):
        a, b = net(*data)
        c, d = net_pnnx(*data)
        assert torch.equal(a, c) and torch.equal(b, d)

    # the second input needs its original batch to stay dynamic
    args2 = (torch.rand(3, 4), torch.rand(1, 4))
    net_pnnx = pnnx.export(net, "test_pair_mixed.pt2", args, args2)
    ep = torch.export.load("test_pair_mixed.pt2")
    x, y = ep.example_inputs[0]
    assert torch.equal(x, args2[0]) and torch.equal(y, args[1])
    for data in (args, args2, (torch.rand(4, 4), torch.rand(5, 4))):
        a, b = net(*data)
        c, d = net_pnnx(*data)
        assert torch.equal(a, c) and torch.equal(b, d)
