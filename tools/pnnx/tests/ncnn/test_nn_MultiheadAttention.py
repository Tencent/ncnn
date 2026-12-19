# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.need_weights = True

        self.attention_0_0 = nn.MultiheadAttention(embed_dim=64, num_heads=4)
        self.attention_0_1 = nn.MultiheadAttention(embed_dim=40, num_heads=4, kdim=30, vdim=20)

        if version.parse(torch.__version__) >= version.parse('1.9'):
            self.attention_1_0 = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
            self.attention_1_1 = nn.MultiheadAttention(embed_dim=40, num_heads=4, kdim=30, vdim=20, batch_first=True)

    def forward(self, xq, xk, xv, yq, yk, yv, xmask, ymask, zq):
        x0, _ = self.attention_0_0(xq, xq, xq, need_weights=self.need_weights)
        x1, _ = self.attention_0_0(xq, xk, xv, need_weights=self.need_weights)
        x2, _ = self.attention_0_0(xq, xk, xk, attn_mask=xmask, need_weights=self.need_weights)
        x3, _ = self.attention_0_1(yq, yk, yv, attn_mask=ymask, need_weights=self.need_weights)

        if version.parse(torch.__version__) < version.parse('1.9'):
            return x0, x1, x2, x3

        xq = xq.transpose(0, 1)
        xk = xk.transpose(0, 1)
        xv = xv.transpose(0, 1)
        yq = yq.transpose(0, 1)
        yk = yk.transpose(0, 1)
        yv = yv.transpose(0, 1)

        y0, _ = self.attention_1_0(xq, xq, xq, need_weights=self.need_weights)
        y1, _ = self.attention_1_0(xq, xk, xv, need_weights=self.need_weights)
        y2, _ = self.attention_1_0(xq, xk, xk, attn_mask=xmask, need_weights=self.need_weights)
        y3, _ = self.attention_1_1(yq, yk, yv, attn_mask=ymask, need_weights=self.need_weights)
        z0, _ = self.attention_1_0(zq, zq, zq, need_weights=self.need_weights)

        return x0, x1, x2, x3, y0, y1, y2, y3, z0

def test():
    torch.set_grad_enabled(False)

    net = Model().half().float()
    net.eval()

    torch.manual_seed(0)
    xq = torch.rand(20, 1, 64)
    xk = torch.rand(20, 1, 64)
    xv = torch.rand(20, 1, 64)
    yq = torch.rand(15, 1, 40)
    yk = torch.rand(24, 1, 30)
    yv = torch.rand(24, 1, 20)
    xmask = torch.rand(20, 20)
    ymask = torch.rand(4, 15, 24)
    zq = torch.rand(2, 9, 64)

    a = net(xq, xk, xv, yq, yk, yv, xmask, ymask, zq)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        if version.parse(torch.__version__) >= version.parse('1.12.0'):
            mod = torch.jit.trace(net, (xq, xk, xv, yq, yk, yv, xmask, ymask, zq), check_trace=False)
        else:
            mod = torch.jit.trace(net, (xq, xk, xv, yq, yk, yv, xmask, ymask, zq))
        mod.save("test_nn_MultiheadAttention.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_nn_MultiheadAttention.pt inputshape=[20,1,64],[20,1,64],[20,1,64],[15,1,40],[24,1,30],[24,1,20],[20,20],[4,15,24],[2,9,64]") != 0:
            return False

        # ncnn inference
        import test_nn_MultiheadAttention_ncnn
        b = test_nn_MultiheadAttention_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                print(ref)
                print(out)
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        # exercise packed qkv, packed kv and separate projections with sdpa
        net.need_weights = False
        a = net(xq, xk, xv, yq, yk, yv, xmask, ymask, zq)
        ep = torch.export.export(net, (xq, xk, xv, yq, yk, yv, xmask, ymask, zq))
        torch.export.save(ep, "test_nn_MultiheadAttention_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_nn_MultiheadAttention_export.pt2 inputshape=[20,1,64],[20,1,64],[20,1,64],[15,1,40],[24,1,30],[24,1,20],[20,20],[4,15,24],[2,9,64]") != 0:
            return False

        # ncnn inference
        import test_nn_MultiheadAttention_export_ncnn
        b = test_nn_MultiheadAttention_export_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for ref, out in zip(a, b):
            if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
                print(ref)
                print(out)
                return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
