# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.gate0 = nn.Linear(16, 32)
        self.up0 = nn.Linear(16, 32)
        self.gate1 = nn.Linear(16, 32)
        self.up1 = nn.Linear(16, 32)

    def forward(self, x):
        gate0 = self.gate0(x)
        up0 = self.up0(x)
        gate1 = self.gate1(x)
        up1 = self.up1(x)

        # both operand orders of the final mul must be fused into SwiGLU
        return F.silu(gate0) * up0, up1 * F.silu(gate1)

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)

    x = torch.rand(2, 5, 16)

    a = net(x)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, x)
        mod.save("test_ncnn_fuse_swiglu.pt")

        # torchscript to pnnx
        # export with a dynamic sequence length, the fusion must still apply to the same dynamic dims
        if os.system("../../src/pnnx test_ncnn_fuse_swiglu.pt inputshape=[2,5,16] inputshape2=[2,7,16] fp16=0") != 0:
            return False

        # both swish + mul pairs must be fused
        with open("test_ncnn_fuse_swiglu.ncnn.param") as f:
            layers = [line.split()[0] for line in f.readlines()[2:] if line.strip()]
        assert layers.count("SwiGLU") == 2
        assert "Swish" not in layers
        assert "BinaryOp" not in layers

        # ncnn inference
        import test_ncnn_fuse_swiglu_ncnn
        b = test_ncnn_fuse_swiglu_ncnn.test_inference()

        assert len(a) == len(b)
        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-3, 1e-3):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        dynamic_shapes = ({1: torch.export.Dim.AUTO},)
        ep = torch.export.export(net, (x,), dynamic_shapes=dynamic_shapes)
        torch.export.save(ep, "test_ncnn_fuse_swiglu_export.pt2")

        # exported program to pnnx
        # export with a dynamic sequence length, the fusion must still apply to the same dynamic dims
        if os.system("../../src/pnnx test_ncnn_fuse_swiglu_export.pt2 inputshape=[2,5,16] inputshape2=[2,7,16] fp16=0") != 0:
            return False

        # both swish + mul pairs must be fused
        with open("test_ncnn_fuse_swiglu_export.ncnn.param") as f:
            layers = [line.split()[0] for line in f.readlines()[2:] if line.strip()]
        assert layers.count("SwiGLU") == 2
        assert "Swish" not in layers
        assert "BinaryOp" not in layers

        # ncnn inference
        import test_ncnn_fuse_swiglu_export_ncnn
        b = test_ncnn_fuse_swiglu_export_ncnn.test_inference()

        assert len(a) == len(b)
        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-3, 1e-3):
                return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
