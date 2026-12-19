# Copyright 2025 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

if version.parse(torch.__version__) < version.parse('2.1'):
    exit(0)

from transformers import ProphetNetConfig
from transformers.models.prophetnet.modeling_prophetnet import ProphetNetAttention

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        config0 = ProphetNetConfig(vocab_size=30522, hidden_size=192, num_encoder_attention_heads=16, num_decoder_attention_heads=16)
        self.attn0 = ProphetNetAttention(config0, num_attn_heads=config0.num_decoder_attention_heads)

        config1 = ProphetNetConfig(vocab_size=30522, hidden_size=66, num_encoder_attention_heads=11, num_decoder_attention_heads=11)
        self.attn1 = ProphetNetAttention(config1, num_attn_heads=config1.num_decoder_attention_heads)

        # cross attention
        self.attn2 = ProphetNetAttention(config1, num_attn_heads=config1.num_decoder_attention_heads)
        self.attn3 = ProphetNetAttention(config1, num_attn_heads=config1.num_decoder_attention_heads)

    def forward(self, x, y, z, mask, cross_mask):
        out0 = self.attn0(x, key_value_states=None, attention_mask=None, layer_head_mask=None, past_key_value=None)
        out1 = self.attn1(y, key_value_states=None, attention_mask=mask, layer_head_mask=None, past_key_value=None)

        out2 = self.attn2(y, key_value_states=z, attention_mask=None, layer_head_mask=None, past_key_value=None)
        out3 = self.attn3(y, key_value_states=z, attention_mask=cross_mask, layer_head_mask=None, past_key_value=None)

        return out0[0], out1[0], out2[0], out3[0]

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(3, 16, 192)
    y = torch.rand(2, 5, 66)
    z = torch.rand(2, 7, 66)
    mask = torch.rand(2, 11, 1, 5)
    cross_mask = torch.rand(2, 11, 1, 7)

    a = net(x, y, z, mask, cross_mask)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, z, mask, cross_mask))
        mod.save("test_transformers_prophetnet_attention.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_transformers_prophetnet_attention.pt inputshape=[3,16,192],[2,5,66],[2,7,66],[2,11,1,5],[2,11,1,7]") != 0:
            return False

        # pnnx inference
        import test_transformers_prophetnet_attention_pnnx
        b = test_transformers_prophetnet_attention_pnnx.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x, y, z, mask, cross_mask))
    torch.export.save(ep, "test_transformers_prophetnet_attention_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_transformers_prophetnet_attention_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_transformers_prophetnet_attention_export_pnnx
    b = test_transformers_prophetnet_attention_export_pnnx.test_inference()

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
