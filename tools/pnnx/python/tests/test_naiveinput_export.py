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

def test_export():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 16)

    a0 = net(x)

    net_pnnx = pnnx.export(net, "test_F_relu_nexport", x)

    b0 = net_pnnx(x)

    assert torch.equal(a0, b0)

    if version.parse('2.11') <= version.parse(torch.__version__) < version.parse('2.16'):
        net_pnnx = pnnx.export(net, "test_F_relu_nexport.pt2", x)

        b0 = net_pnnx(x)

        assert torch.equal(a0, b0)

class ScalarModel(nn.Module):
    def forward(self, x, y):
        return x * 3, torch.logical_not(y)

def test_export_pt2_types():
    if version.parse(torch.__version__) < version.parse('2.11'):
        return

    net = ScalarModel().eval()
    x = torch.tensor(1.5)
    y = torch.tensor([[True, False], [False, True]])
    a, b = net(x, y)
    converted = pnnx.export(net, "test_scalar_inputs.pt2", (x, y))
    c, d = converted(x, y)
    assert torch.equal(a, c) and torch.equal(b, d)

    converted = pnnx.export(net, "test_scalar_shapes.pt2", input_shapes=[[], [2, 2]], input_types=["f32", "bool"])
    c, d = converted(x, y)
    assert torch.equal(a, c) and torch.equal(b, d)

def test_export_pt2_device():
    if version.parse(torch.__version__) < version.parse('2.11'):
        return

    net = nn.Linear(4, 3).eval()
    x = torch.rand(2, 4)
    if torch.cuda.is_available():
        net = net.cuda()
        x = x.cuda()

    converted = pnnx.export(net, "test_linear_device.pt2", x, device="gpu", fp16=False)
    assert net.weight.device == x.device
    assert torch.allclose(net(x).cpu(), converted(x.cpu()), 1e-5, 1e-5)
