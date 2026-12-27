# Copyright 2025 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

def floor_divide(a, b):
    # tensor // truncates towards zero before torch 1.13
    if isinstance(a, torch.Tensor) and version.parse(torch.__version__) < version.parse('1.13'):
        return torch.div(a, b, rounding_mode='floor')
    return a // b

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.conv0 = nn.Conv2d(in_channels=3, out_channels=15, kernel_size=1)

    def forward(self, x, y, z, q):
        out0 = x[x.size(0)//128:x.size(0)-3]
        out0 = out0.clone() * 2

        out1 = y[...,y.size(0)//8]
        out1 = out1.clone() * 3.3

        z = self.conv0(z)
        out2 = z[:,x.size(0)//64-y.size(1)//128,z.size(3)-3:floor_divide(-z.size(2), 7),z.size(2)//3]
        out2 = out2.clone() * 1.5

        out3 = z[...,x.size(0)//128:floor_divide(-z.size(2), 10),z.size(3)//8:floor_divide(-z.size(3), 8)]
        out3 = out3.clone() * -10

        q = self.conv0(q)
        out4 = q[:,:,q.size(2)//3:q.size(2)-q.size(2)//3,q.size(3)//4:q.size(3)-q.size(3)//4]
        out4 = out4.clone() * 0.5

        return out0, out1, out2, out3, out4

def test_ncnn(name, net, inputs, inputs2):
    pnnx_model = __import__(name + "_pnnx").Model().eval()
    a = net(*inputs2)[2]
    b = pnnx_model(*inputs2)[2]
    if a.numel() != 0 or not torch.equal(a, b):
        return False

    import ncnn
    with ncnn.Net() as ncnn_net:
        ncnn_net.load_param(name + ".ncnn.param")
        ncnn_net.load_model(name + ".ncnn.bin")

        # also exercise out2 with the second index inputs and a nonempty slice
        inputs3 = (inputs2[0], inputs2[1], inputs[2], inputs2[3])
        for args in (inputs, inputs2, inputs3):
            a = net(*args)
            with ncnn_net.create_extractor() as ex:
                for i, x in enumerate(args):
                    ex.input("in%d" % i, ncnn.Mat(x.numpy(), batch_index=233 if i < 2 else 0).clone())

                for i, a0 in enumerate(a):
                    # the second input produces an empty slice for out2
                    if i == 2 and a0.numel() == 0:
                        continue
                    _, out = ex.extract("out%d" % i)
                    b0 = torch.from_numpy(out.numpy(batch_index=233 if i < 2 else 0))
                    if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
                        return False
    return True

def test():
    torch.manual_seed(0)

    net = Model().half().float()
    net.eval()

    torch.manual_seed(0)
    x0 = torch.rand(128)
    y0 = torch.rand(64, 16)
    z0 = torch.rand(1, 3, 39, 16)
    q0 = torch.rand(2, 3, 39, 16)

    x1 = torch.rand(256)
    y1 = torch.rand(32, 128)
    z1 = torch.rand(1, 3, 15, 33)
    q1 = torch.rand(2, 3, 15, 33)

    inputs = (x0, y0, z0, q0)
    inputs2 = (x1, y1, z1, q1)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        if version.parse(torch.__version__) < version.parse('2.0'):
            mod = torch.jit.trace(net, inputs)
        else:
            mod = torch.jit.trace(net, inputs, _store_inputs=False)
        mod.save("test_ncnn_slice_expr.pt")

        # torchscript to pnnx
        os.system("../../src/pnnx test_ncnn_slice_expr.pt inputshape=[128],[64,16],[1,3,39,16],[2,3,39,16] inputshape2=[256],[32,128],[1,3,15,33],[2,3,15,33]")

        if not test_ncnn("test_ncnn_slice_expr", net, inputs, inputs2):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export pt2
        d1 = {0: torch.export.Dim.AUTO}
        d2 = {0: torch.export.Dim.AUTO, 1: torch.export.Dim.AUTO}
        d4 = {2: torch.export.Dim.AUTO, 3: torch.export.Dim.AUTO}
        dynamic_shapes = (d1, d2, d4, d4)
        ep = torch.export.export(net, inputs, dynamic_shapes=dynamic_shapes)
        torch.export.save(ep, "test_ncnn_slice_expr_export.pt2")

        # pt2 to pnnx
        os.system("../../src/pnnx test_ncnn_slice_expr_export.pt2 inputshape=[128],[64,16],[1,3,39,16],[2,3,39,16] inputshape2=[256],[32,128],[1,3,15,33],[2,3,15,33]")

        if not test_ncnn("test_ncnn_slice_expr_export", net, inputs, inputs2):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
