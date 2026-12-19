# Copyright 2023 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version
import importlib
from pathlib import Path
import subprocess

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.w0 = nn.Parameter(torch.rand(12, 15))
        self.w1 = nn.Parameter(torch.rand(12, 15))
        self.w2 = nn.Parameter(torch.rand(12, 15))
        self.w3 = nn.Parameter(torch.rand(12, 15))
        self.w4 = nn.Parameter(torch.rand(12, 15))
        self.w5 = nn.Parameter(torch.rand(12, 15))
        self.c0 = nn.Parameter(torch.ones(1))
        self.c1 = nn.Parameter(torch.ones(3) + 0.2)

    def forward(self, x):
        c10, c11, _ = torch.unbind(self.c1)
        x0 = x * 10 + self.c0 - c11
        x = x + self.w0 + x0
        x = x - self.w1 + x0.float()
        x = x * self.w2 + x0
        x = x / self.w3 + x0
        x = x // self.w4 + x0
        if version.parse(torch.__version__) >= version.parse('2.0'):
            x = x % self.w5 + x0
        else:
            x = torch.fmod(x, self.w5) + x0
        y = x.int()
        return x, y & 3, y | 3, y ^ 3, y << 3, y >> 3

class ConstantView(nn.Module):
    def __init__(self, cast):
        super().__init__()
        self.register_buffer('mean', torch.arange(3, dtype=torch.float32))
        self.cast = cast

    def forward(self, x):
        mean = self.mean.view(1, 3, 1, 1)
        if self.cast:
            mean = mean.type_as(x)
        return x + mean


def test_constant_view():
    x = torch.arange(12, dtype=torch.float32).reshape(1, 3, 2, 2)
    for cast in (False, True):
        name = 'test_pnnx_expression_constant_' + str(cast)
        net = ConstantView(cast).eval()
        torch.jit.trace(net, x).save(name + '.pt')
        expected = net(x)
        assert torch.equal(torch.jit.load(name + '.pt')(x), expected)
        subprocess.run(['../src/pnnx', name + '.pt', 'inputshape=[1,3,2,2]', 'fp16=0'], check=True)
        actual = importlib.import_module(name + '_pnnx').Model().eval()(x)
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert torch.equal(actual, expected)
        param = Path(name + '.pnnx.param').read_text()
        assert 'Tensor.reshape ' not in param and 'Tensor.view ' not in param


def test():
    if version.parse(torch.__version__) < version.parse('2.16'):
        test_constant_view()
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(12, 15)

    a = net(x)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, x)
        mod.save("test_pnnx_expression.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_pnnx_expression.pt inputshape=[12,15]") != 0:
            return False

        # pnnx inference
        import test_pnnx_expression_pnnx
        b = test_pnnx_expression_pnnx.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if not torch.equal(a0, b0):
                return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x,))
    torch.export.save(ep, "test_pnnx_expression_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_pnnx_expression_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_pnnx_expression_export_pnnx
    b = test_pnnx_expression_export_pnnx.test_inference()

    if len(a) != len(b):
        return False
    for a0, b0 in zip(a, b):
        if a0.dtype != b0.dtype or a0.shape != b0.shape or not torch.equal(a0, b0):
            return False
    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
