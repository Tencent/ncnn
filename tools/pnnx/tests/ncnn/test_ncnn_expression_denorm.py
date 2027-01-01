# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import os
import subprocess

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, scale):
        super(Model, self).__init__()
        self.scale = float(scale)

    def forward(self, x, y):
        return x * self.scale + y


def export_torchscript(net, args, path):
    if hasattr(torch.jit, "trace"):
        mod = torch.jit.trace(net, args)
    else:
        from torch.jit._trace import trace
        mod = trace(net, args)
    mod.save(path)


def convert_and_check(name, scale):
    net = Model(scale)
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 8)
    y = torch.rand(1, 8)
    a = net(x, y)

    pt_path = name + ".pt"
    pnnx_param = name + ".pnnx.param"
    ncnn_param = name + ".ncnn.param"
    ncnn_bin = name + ".ncnn.bin"

    for path in (pt_path, pnnx_param, name + ".pnnx.bin", ncnn_param, ncnn_bin, name + "_ncnn.py"):
        if os.path.exists(path):
            os.remove(path)

    export_torchscript(net, (x, y), pt_path)

    ret = subprocess.call(["../../src/pnnx", pt_path, "inputshape=[1,8]f32,[1,8]f32", "fp16=0"])
    if ret != 0:
        print("pnnx failed for", name, "exit", ret)
        return False

    if not os.path.isfile(pnnx_param) or os.path.getsize(pnnx_param) == 0:
        print("missing pnnx.param for", name)
        return False

    if not os.path.isfile(ncnn_param) or os.path.getsize(ncnn_param) == 0:
        print("missing ncnn.param for", name)
        return False

    if not os.path.isfile(ncnn_bin):
        print("missing ncnn.bin for", name)
        return False

    with open(ncnn_param, "r") as f:
        magic = f.readline().strip()
    if magic != "7767517":
        print("invalid ncnn.param magic for", name, magic)
        return False

    with open(pnnx_param, "r") as f:
        pnnx_text = f.read()
    if "pnnx.Expression" not in pnnx_text:
        print("expected pnnx.Expression in", pnnx_param)
        return False

    ncnn_py = name + "_ncnn.py"
    if not os.path.isfile(ncnn_py) or os.path.getsize(ncnn_py) == 0:
        print("missing ncnn py for", name)
        return False

    import importlib
    b = importlib.import_module(name + "_ncnn").test_inference()
    if not torch.allclose(a, b, 1e-4, 1e-4):
        print("inference mismatch for", name)
        print(a)
        print(b)
        return False

    return True


def test():
    cases = [
        ("test_ncnn_expression_denorm_issue", -4.928072e-40),
        ("test_ncnn_expression_denorm_pos", 1e-40),
        ("test_ncnn_expression_denorm_neg", -1e-40),
        ("test_ncnn_expression_denorm_normal", 9.190344e-01),
        ("test_ncnn_expression_denorm_zero", 0.0),
    ]

    for name, scale in cases:
        if not convert_and_check(name, scale):
            return False
    return True


if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
