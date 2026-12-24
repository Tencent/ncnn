# Copyright 2025 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.conv0 = nn.Conv2d(in_channels=3, out_channels=5, kernel_size=1)
        self.conv1 = nn.Conv2d(in_channels=5, out_channels=8, kernel_size=1)
        self.conv2 = nn.Conv2d(in_channels=8, out_channels=3, kernel_size=1)

    def forward(self, x, y, z):
        x = x.reshape(x.size(0) // 128, y.size(1), -1)
        x = x * 2
        x = x.reshape(-1, y.size(0) // 2, 4)
        x = x * 3.3

        z = self.conv0(z)
        z = z.reshape(z.size(0), -1, z.size(3) * 3, z.size(2) // 3)
        z = self.conv1(z)
        z = z.permute(1, 0, 2, 3)
        z = z.reshape(-1, 1, z.size(2) // 3, z.size(3) * 3)
        z = z.permute(1, 0, 3, 2)
        z = self.conv2(z)
        z = z * 1.5

        return x, z

def test_ncnn(name, net, inputs, inputs2):
    import ncnn
    with ncnn.Net() as ncnn_net:
        ncnn_net.load_param(name + ".ncnn.param")
        ncnn_net.load_model(name + ".ncnn.bin")

        for args in (inputs, inputs2):
            a = net(*args)
            with ncnn_net.create_extractor() as ex:
                for i, x in enumerate(args):
                    ex.input("in%d" % i, ncnn.Mat(x.numpy(), batch_index=233 if i < 2 else 0).clone())

                for i, a0 in enumerate(a):
                    _, out = ex.extract("out%d" % i)
                    b0 = torch.from_numpy(out.numpy(batch_index=233 if i < 1 else 0))
                    if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
                        return False
    return True

def test():
    net = Model().half().float()
    net.eval()

    torch.manual_seed(0)
    x0 = torch.rand(128)
    y0 = torch.rand(64, 16)
    z0 = torch.rand(1, 3, 39, 16)

    x1 = torch.rand(256)
    y1 = torch.rand(32, 128)
    z1 = torch.rand(1, 3, 15, 33)

    inputs = (x0, y0, z0)
    inputs2 = (x1, y1, z1)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        if version.parse(torch.__version__) < version.parse('2.0'):
            mod = torch.jit.trace(net, inputs)
        else:
            mod = torch.jit.trace(net, inputs, _store_inputs=False)
        mod.save("test_ncnn_reshape_expr.pt")

        # torchscript to pnnx
        os.system("../../src/pnnx test_ncnn_reshape_expr.pt inputshape=[128],[64,16],[1,3,39,16] inputshape2=[256],[32,128],[1,3,15,33]")

        if not test_ncnn("test_ncnn_reshape_expr", net, inputs, inputs2):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export pt2
        dynamic_shapes = tuple({i: torch.export.Dim.AUTO for i in range(x.dim()) if x.size(i) != y.size(i)}
                               for x, y in zip(inputs, inputs2))
        ep = torch.export.export(net, (x1, y0, z1), dynamic_shapes=dynamic_shapes)
        torch.export.save(ep, "test_ncnn_reshape_expr_export.pt2")

        # pt2 to pnnx
        os.system("../../src/pnnx test_ncnn_reshape_expr_export.pt2 inputshape=[128],[64,16],[1,3,39,16] inputshape2=[256],[32,128],[1,3,15,33]")

        if not test_ncnn("test_ncnn_reshape_expr_export", net, inputs, inputs2):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
