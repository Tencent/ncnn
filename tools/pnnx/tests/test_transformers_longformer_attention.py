# Copyright 2025 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

if version.parse(torch.__version__) < version.parse('2.1'):
    exit(0)

from transformers import LongformerConfig
from transformers.models.longformer.modeling_longformer import LongformerAttention

import transformers

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        config0 = LongformerConfig(hidden_size=192, num_attention_heads=16, attention_window=[4] * 12)
        self.attn0 = LongformerAttention(config0)

    def forward(self, x, mask0):
        is_index_masked = mask0 < 0
        if version.parse(transformers.__version__) < version.parse('5.0'):
            out0 = self.attn0(x, attention_mask=mask0, layer_head_mask=None, is_index_masked=is_index_masked, is_index_global_attn=None, is_global_attn=None)
        else:
            out0 = self.attn0(x, attention_mask=mask0, is_index_masked=is_index_masked, is_index_global_attn=None, is_global_attn=None)
        return out0[0],

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(3, 16, 192)
    mask0 = torch.rand(3, 16)

    a = net(x, mask0)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, mask0))
        mod.save("test_transformers_longformer_attention.pt")

        # torchscript to pnnx
        if os.system("../src/pnnx test_transformers_longformer_attention.pt inputshape=[3,16,192],[3,16]") != 0:
            return False

        # pnnx inference
        import test_transformers_longformer_attention_pnnx
        b = test_transformers_longformer_attention_pnnx.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
                return False

    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    # export exported program
    ep = torch.export.export(net, (x, mask0))
    torch.export.save(ep, "test_transformers_longformer_attention_export.pt2")

    # exported program to pnnx
    if os.system("../src/pnnx test_transformers_longformer_attention_export.pt2 fp16=0") != 0:
        return False

    # pnnx inference
    import test_transformers_longformer_attention_export_pnnx
    b = test_transformers_longformer_attention_export_pnnx.test_inference()

    # The pt2 frontend exposes the single Tensor leaf of the output tuple.
    return len(a) == 1 and a[0].shape == b.shape and a[0].dtype == b.dtype and torch.allclose(a[0], b, 1e-4, 1e-4)

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
