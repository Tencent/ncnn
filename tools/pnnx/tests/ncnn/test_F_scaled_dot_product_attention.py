# Copyright 2025 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, q, k, v, m, k2, v2, m2, q3, k3, v3, q4, k4, v4, q5, k5, v5, m5, q6, k6, v6, q7, k7, v7):
        x = F.scaled_dot_product_attention(q, k, v)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        w = F.scaled_dot_product_attention(q3, k3, v3)
        u = F.scaled_dot_product_attention(q4, k4, v4)
        t = F.scaled_dot_product_attention(q5, k5, v5, attn_mask=m5)
        r = F.scaled_dot_product_attention(q6, k6, v6)
        s = F.scaled_dot_product_attention(q7, k7, v7)
        sm = F.scaled_dot_product_attention(q7, k7, v7, attn_mask=m5)

        if version.parse(torch.__version__) >= version.parse('2.5'):
            z = F.scaled_dot_product_attention(q, k2, v2, enable_gqa=True)
            z2 = F.scaled_dot_product_attention(q, k2, v2, attn_mask=m2, enable_gqa=True)
        else:
            k2_stack = k2.repeat_interleave(q.size(-3)//k2.size(-3), -3)
            v2_stack = v2.repeat_interleave(q.size(-3)//v2.size(-3), -3)
            z = F.scaled_dot_product_attention(q, k2_stack, v2_stack)
            k2_stack = k2.clone().repeat_interleave(q.size(-3)//k2.size(-3), -3)
            v2_stack = v2.clone().repeat_interleave(q.size(-3)//v2.size(-3), -3)
            z2 = F.scaled_dot_product_attention(q, k2_stack, v2_stack, attn_mask=m2)

        return x, y, z, z2, w, u, t, r, s, sm

class Mask(nn.Module):
    def __init__(self):
        super(Mask, self).__init__()
        self.register_buffer("mask", torch.tensor([[True, False, True], [False, False, False]]))

    def forward(self, q, k, v, row, col, mask):
        a = F.scaled_dot_product_attention(q, k, v, scale=0.0)
        b = F.scaled_dot_product_attention(q, k, v, row)
        c = F.scaled_dot_product_attention(q, k, v, col)
        d = F.scaled_dot_product_attention(q, k, v, mask)
        e = F.scaled_dot_product_attention(q, k, v, self.mask)
        return a, b, c, d, e

class DynamicMask(nn.Module):
    def forward(self, q, k, v, row, col):
        a = F.scaled_dot_product_attention(q, k, v, row)
        b = F.scaled_dot_product_attention(q, k, v, col)
        c = F.scaled_dot_product_attention(q, k, v, row[:, :1])
        return a, b, c

class SharedMask(nn.Module):
    def forward(self, x, y, mask):
        a = F.scaled_dot_product_attention(x, x, x, mask)
        b = F.scaled_dot_product_attention(y, y, y, mask)
        return a, b

def test():
    if version.parse(torch.__version__) < version.parse('2.0'):
        return True

    net = Model()
    net.eval()

    torch.manual_seed(0)
    q = torch.rand(1, 8, 128, 64)
    k = torch.rand(1, 8, 48, 64)
    v = torch.rand(1, 8, 48, 77)
    m = torch.rand(1, 8, 128, 48)
    k2 = torch.rand(1, 2, 48, 64)
    v2 = torch.rand(1, 2, 48, 77)
    m2 = torch.rand(1, 1, 128, 48)
    q3 = torch.rand(2, 4, 16, 8)
    k3 = torch.rand(2, 4, 7, 8)
    v3 = torch.rand(2, 4, 7, 9)
    q4 = torch.rand(4, 16, 8)
    k4 = torch.rand(4, 7, 8)
    v4 = torch.rand(4, 7, 9)
    q5 = torch.rand(2, 4, 16, 8)
    k5 = torch.rand(4, 7, 8)
    v5 = torch.rand(4, 7, 9)
    m5 = torch.rand(16, 7)
    q6 = torch.rand(4, 16, 8)
    k6 = torch.rand(2, 4, 7, 8)
    v6 = torch.rand(2, 4, 7, 9)
    q7 = torch.rand(16, 8)
    k7 = torch.rand(7, 8)
    v7 = torch.rand(7, 9)

    a = net(q, k, v, m, k2, v2, m2, q3, k3, v3, q4, k4, v4, q5, k5, v5, m5, q6, k6, v6, q7, k7, v7)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (q, k, v, m, k2, v2, m2, q3, k3, v3, q4, k4, v4, q5, k5, v5, m5, q6, k6, v6, q7, k7, v7))
        mod.save("test_F_scaled_dot_product_attention.pt")

        # torchscript to pnnx
        os.system("../../src/pnnx test_F_scaled_dot_product_attention.pt inputshape=[1,8,128,64],[1,8,48,64],[1,8,48,77],[1,8,128,48],[1,2,48,64],[1,2,48,77],[1,1,128,48],[2,4,16,8],[2,4,7,8],[2,4,7,9],[4,16,8],[4,7,8],[4,7,9],[2,4,16,8],[4,7,8],[4,7,9],[16,7],[4,16,8],[2,4,7,8],[2,4,7,9],[16,8],[7,8],[7,9]")

        # ncnn inference
        import test_F_scaled_dot_product_attention_ncnn
        b = test_F_scaled_dot_product_attention_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-3, 1e-3):
                return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export pt2
        ep = torch.export.export(net, (q, k, v, m, k2, v2, m2, q3, k3, v3, q4, k4, v4, q5, k5, v5, m5, q6, k6, v6, q7, k7, v7))
        torch.export.save(ep, "test_F_scaled_dot_product_attention_export.pt2")

        # pt2 to pnnx
        os.system("../../src/pnnx test_F_scaled_dot_product_attention_export.pt2 inputshape=[1,8,128,64],[1,8,48,64],[1,8,48,77],[1,8,128,48],[1,2,48,64],[1,2,48,77],[1,1,128,48],[2,4,16,8],[2,4,7,8],[2,4,7,9],[4,16,8],[4,7,8],[4,7,9],[2,4,16,8],[4,7,8],[4,7,9],[16,7],[4,16,8],[2,4,7,8],[2,4,7,9],[16,8],[7,8],[7,9]")

        # ncnn inference
        import test_F_scaled_dot_product_attention_export_ncnn
        b = test_F_scaled_dot_product_attention_export_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-3, 1e-3):
                return False

        net = Mask().eval()
        torch.manual_seed(0)
        inputs = (torch.rand(2, 8), torch.rand(3, 8), torch.rand(3, 5), torch.rand(1, 3), torch.rand(2, 1), torch.randint(2, (2, 3), dtype=torch.bool))
        ep = torch.export.export(net, inputs)
        torch.export.save(ep, "test_sdpa_mask.pt2")
        os.system("../../src/pnnx test_sdpa_mask.pt2 fp16=0")

        import test_sdpa_mask_ncnn
        a = net(*inputs)
        b = test_sdpa_mask_ncnn.test_inference()
        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
                return False

        import ncnn
        net = DynamicMask().eval()
        inputs = (torch.rand(4, 8), torch.rand(6, 8), torch.rand(6, 5), torch.rand(1, 6), torch.randint(2, (4, 1), dtype=torch.bool))
        inputs2 = (torch.rand(7, 8), torch.rand(9, 8), torch.rand(9, 5), torch.rand(1, 9), torch.randint(2, (7, 1), dtype=torch.bool))
        dim = torch.export.Dim.AUTO
        ep = torch.export.export(net, inputs, dynamic_shapes=({0: dim}, {0: dim}, {0: dim}, {1: dim}, {0: dim}))
        torch.export.save(ep, "test_sdpa_dynamic_mask.pt2")
        os.system("../../src/pnnx test_sdpa_dynamic_mask.pt2 inputshape=[4,8],[6,8],[6,5],[1,6],[4,1]bool inputshape2=[7,8],[9,8],[9,5],[1,9],[7,1]bool fp16=0")

        with ncnn.Net() as ncnn_net:
            ncnn_net.load_param("test_sdpa_dynamic_mask.ncnn.param")
            ncnn_net.load_model("test_sdpa_dynamic_mask.ncnn.bin")
            for data in (inputs, inputs2):
                with ncnn_net.create_extractor() as ex:
                    for i, x in enumerate(data):
                        ex.input("in%d" % i, ncnn.Mat(x.numpy()).clone())
                    for i, a0 in enumerate(net(*data)):
                        _, out = ex.extract("out%d" % i)
                        b0 = torch.from_numpy(out.numpy())
                        if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
                            return False

        # a fully masked row must be zero for every head, even when heads == length
        net = SharedMask().eval()
        inputs = (torch.rand(2, 4, 4, 5), torch.rand(2, 4, 5), torch.ones(4, 4, dtype=torch.bool))
        inputs2 = (torch.rand(2, 4, 7, 5), torch.rand(2, 7, 5), torch.ones(7, 7, dtype=torch.bool))
        ep = torch.export.export(net, inputs, dynamic_shapes=({2: dim}, {1: dim}, {0: dim, 1: dim}))
        torch.export.save(ep, "test_sdpa_shared_mask.pt2")
        os.system("../../src/pnnx test_sdpa_shared_mask.pt2 inputshape=[2,4,4,5],[2,4,5],[4,4]bool inputshape2=[2,4,7,5],[2,7,5],[7,7]bool fp16=0")

        with ncnn.Net() as ncnn_net:
            ncnn_net.load_param("test_sdpa_shared_mask.ncnn.param")
            ncnn_net.load_model("test_sdpa_shared_mask.ncnn.bin")
            for x, y, mask in (inputs, inputs2):
                mask[1] = False
                a, b = net(x, y, mask)
                with ncnn_net.create_extractor() as ex:
                    ex.input("in0", ncnn.Mat(x.numpy(), batch_index=0).clone())
                    ex.input("in1", ncnn.Mat(y.numpy()).clone())
                    ex.input("in2", ncnn.Mat(mask.numpy()).clone())
                    _, out0 = ex.extract("out0")
                    _, out1 = ex.extract("out1")
                    c = torch.from_numpy(out0.numpy(batch_index=0))
                    d = torch.from_numpy(out1.numpy())
                    if a.shape != c.shape or not torch.allclose(a, c, 1e-4, 1e-4):
                        return False
                    if b.shape != d.shape or not torch.allclose(b, d, 1e-4, 1e-4):
                        return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
