# Copyright 2025 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

if version.parse(torch.__version__) < version.parse('2.1'):
    exit(0)

from transformers import SqueezeBertConfig
from transformers.models.squeezebert.modeling_squeezebert import SqueezeBertSelfAttention

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        config0 = SqueezeBertConfig(vocab_size=30522, hidden_size=192, embedding_size=768, num_attention_heads=12)
        self.attn0 = SqueezeBertSelfAttention(config0, cin=config0.hidden_size)

        config1 = SqueezeBertConfig(vocab_size=30522, hidden_size=66, embedding_size=768, num_attention_heads=6)
        self.attn1 = SqueezeBertSelfAttention(config1, cin=config1.hidden_size)

    def forward(self, x, y, mask0, mask1):
        out0 = self.attn0(x, attention_mask=mask0, output_attentions=True)
        out1 = self.attn1(y, attention_mask=mask1, output_attentions=True)
        return out0["context_layer"], out1["context_layer"]

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(3, 192, 16)
    y = torch.rand(2, 66, 5)
    mask0 = torch.rand(12, 16, 16)
    mask1 = torch.rand(6, 5, 5)

    a = net(x, y, mask0, mask1)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, mask0, mask1))
        mod.save("test_transformers_squeezebert_attention.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_transformers_squeezebert_attention.pt inputshape=[3,192,16],[2,66,5],[12,16,16],[6,5,5]") != 0:
            return False

        # pnnx inference
        import test_transformers_squeezebert_attention_pnnx
        b = test_transformers_squeezebert_attention_pnnx.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x, y, mask0, mask1))
    torch.export.save(ep, "test_transformers_squeezebert_attention_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_transformers_squeezebert_attention_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_transformers_squeezebert_attention_export_pnnx
    b = test_transformers_squeezebert_attention_export_pnnx.test_inference()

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
