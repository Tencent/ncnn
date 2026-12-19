# Copyright 2025 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

if version.parse(torch.__version__) < version.parse('2.1'):
    exit(0)

from transformers import DistilBertConfig
import transformers
if version.parse(transformers.__version__) < version.parse('5.0'):
    from transformers.models.distilbert.modeling_distilbert import MultiHeadSelfAttention, DistilBertSdpaAttention
else:
    from transformers.models.distilbert.modeling_distilbert import DistilBertSelfAttention

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        config0 = DistilBertConfig(dim=192, n_heads=12)
        if version.parse(transformers.__version__) < version.parse('5.0'):
            self.attn0 = MultiHeadSelfAttention(config0)
        else:
            self.attn0 = DistilBertSelfAttention(config0)

        config1 = DistilBertConfig(dim=66, n_heads=11)
        if version.parse(transformers.__version__) < version.parse('5.0'):
            self.attn1 = DistilBertSdpaAttention(config1)
        else:
            self.attn1 = DistilBertSelfAttention(config1)

    def forward(self, x, y, mask0, mask1):
        if version.parse(transformers.__version__) < version.parse('5.0'):
            out0 = self.attn0(x, x, x, mask=mask0, head_mask=None, output_attentions=True)
            out1 = self.attn1(y, y, y, mask=mask1, head_mask=None, output_attentions=False)
        else:
            out0 = self.attn0(x, attention_mask=mask0, output_attentions=True)
            out1 = self.attn1(y, attention_mask=mask1, output_attentions=False)
        return out0[0], out1[0]

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(3, 16, 192)
    y = torch.rand(1, 5, 66)

    if version.parse(transformers.__version__) < version.parse('5.0'):
        mask0 = torch.rand(3, 16)
        mask1 = torch.rand(1, 5)
    else:
        mask0 = torch.rand(3, 1, 16, 16)
        mask1 = torch.rand(1, 1, 5, 5)

    a = net(x, y, mask0, mask1)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, mask0, mask1))
        mod.save("test_transformers_distilbert_attention.pt")

        # torchscript to pnnx
        if version.parse(transformers.__version__) < version.parse('5.0'):
            if os.system("../src/pnnx test_transformers_distilbert_attention.pt inputshape=[3,16,192],[1,5,66],[3,16],[1,5]") != 0:
                return False
        else:
            if os.system("../src/pnnx test_transformers_distilbert_attention.pt inputshape=[3,16,192],[1,5,66],[3,1,16,16],[1,1,5,5]") != 0:
                return False

        # pnnx inference
        import test_transformers_distilbert_attention_pnnx
        b = test_transformers_distilbert_attention_pnnx.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x, y, mask0, mask1))
    torch.export.save(ep, "test_transformers_distilbert_attention_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_transformers_distilbert_attention_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_transformers_distilbert_attention_export_pnnx
    b = test_transformers_distilbert_attention_export_pnnx.test_inference()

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
