# Copyright 2025 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

if version.parse(torch.__version__) < version.parse('2.1'):
    exit(0)

from transformers import DeepseekV3Config
from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3Attention, DeepseekV3RotaryEmbedding

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        config = DeepseekV3Config(hidden_size=192, num_attention_heads=16, num_key_value_heads=16, q_lora_rank=64, kv_lora_rank=128, attn_implementation='sdpa')
        # interleaved rotary embedding uses strided slices in recent transformers
        if hasattr(DeepseekV3Attention, "expand_kv"):
            config.rope_interleave = False
        self.rotary_emb = DeepseekV3RotaryEmbedding(config)
        self.attn0 = DeepseekV3Attention(config, layer_idx=1)

    def forward(self, x, mask0):
        batch_size = x.size(0)
        seq_length = x.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
        position_embeddings = self.rotary_emb(x, position_ids)
        out0 = self.attn0(x, position_embeddings=position_embeddings, attention_mask=mask0, head_mask=None, encoder_hidden_states=None, encoder_attention_mask=None, output_attentions=True)
        return out0[0]

def test():
    if version.parse(torch.__version__) < version.parse('2.4'):
        return True

    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 16, 192)

    mask0 = torch.rand(1, 1, 16, 16)

    a = net(x, mask0)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, mask0))
        mod.save("test_transformers_deepseek_v3_attention.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_transformers_deepseek_v3_attention.pt inputshape=[1,16,192],[1,1,16,16] fp16=0") != 0:
            return False

        # ncnn inference
        import test_transformers_deepseek_v3_attention_ncnn
        b = test_transformers_deepseek_v3_attention_ncnn.test_inference()

        if a.shape != b.shape or not torch.allclose(a, b, 1e-4, 1e-4):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x, mask0))
        torch.export.save(ep, "test_transformers_deepseek_v3_attention_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_transformers_deepseek_v3_attention_export.pt2 inputshape=[1,16,192],[1,1,16,16] fp16=0") != 0:
            return False

        # ncnn inference
        import test_transformers_deepseek_v3_attention_export_ncnn
        b = test_transformers_deepseek_v3_attention_export_ncnn.test_inference()

        if a.shape != b.shape or not torch.allclose(a, b, 1e-4, 1e-4):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
