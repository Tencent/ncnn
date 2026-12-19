# Copyright 2025 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

if version.parse(torch.__version__) < version.parse('2.1'):
    exit(0)

from transformers import CTRLConfig
from transformers.models.ctrl.modeling_ctrl import MultiHeadAttention

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        if hasattr(MultiHeadAttention, 'split_into_heads'):
            self.attn0 = MultiHeadAttention(d_model_size=192, num_heads=16)
            self.attn1 = MultiHeadAttention(d_model_size=66, num_heads=11)
        else:
            self.attn0 = MultiHeadAttention(CTRLConfig(n_embd=192, n_head=16))
            self.attn1 = MultiHeadAttention(CTRLConfig(n_embd=66, n_head=11))

    def forward(self, x, y):
        out0 = self.attn0(x, x, x, mask=None, attention_mask=None, head_mask=None, use_cache=False, output_attentions=True)
        out1 = self.attn1(y, y, y, mask=None, attention_mask=None, head_mask=None, use_cache=False, output_attentions=True)
        return out0[0], out1[0]

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(3, 16, 192)
    y = torch.rand(1, 5, 66)

    a = net(x, y)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y))
        mod.save("test_transformers_ctrl_attention.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_transformers_ctrl_attention.pt inputshape=[3,16,192],[1,5,66]") != 0:
            return False

        # pnnx inference
        import test_transformers_ctrl_attention_pnnx
        b = test_transformers_ctrl_attention_pnnx.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x, y))
    torch.export.save(ep, "test_transformers_ctrl_attention_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_transformers_ctrl_attention_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_transformers_ctrl_attention_export_pnnx
    b = test_transformers_ctrl_attention_export_pnnx.test_inference()

    if len(a) != len(b):
        return False
    for a0, b0 in zip(a, b):
        if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
            return False
    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
