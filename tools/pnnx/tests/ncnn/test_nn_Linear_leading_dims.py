# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.linear = nn.Linear(17, 8)
        self.linear_no_bias = nn.Linear(17, 8, bias=False)

    def forward(self, x, y, z):
        z = F.max_pool2d(z, 1)
        return self.linear(x), self.linear_no_bias(x), self.linear(y), self.linear_no_bias(y), self.linear(z), self.linear_no_bias(z)

def test_ncnn(name, net, inputs, inputs2):
    import ncnn
    with ncnn.Net() as ncnn_net:
        ncnn_net.opt.num_threads = 2
        ncnn_net.load_param(name + ".ncnn.param")
        ncnn_net.load_model(name + ".ncnn.bin")

        for args in (inputs, inputs2):
            a = net(*args)
            with ncnn_net.create_extractor() as ex:
                for i, x in enumerate(args):
                    ex.input("in%d" % i, ncnn.Mat(x.numpy(), batch_index=0 if i == 2 else 233).clone())

                for i, a0 in enumerate(a):
                    _, out = ex.extract("out%d" % i)
                    b0 = torch.from_numpy(out.numpy(batch_index=0 if a0.dim() == out.dims + 1 else 233))
                    if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-3, 1e-3):
                        return False
    return True

def test():
    torch.manual_seed(0)
    net = Model().half().float()
    net.eval()

    inputs = (torch.rand(1, 5, 17), torch.rand(2, 3, 5, 17), torch.rand(2, 3, 5, 17))
    inputs2 = (torch.rand(4, 7, 17), torch.rand(3, 4, 7, 17), torch.rand(3, 4, 7, 17))

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, inputs)
        mod.save("test_nn_Linear_leading_dims.pt")

        # torchscript to pnnx
        os.system("../../src/pnnx test_nn_Linear_leading_dims.pt inputshape=[1,5,17],[2,3,5,17],[2,3,5,17] inputshape2=[4,7,17],[3,4,7,17],[3,4,7,17] fp16=0")

        if not test_ncnn("test_nn_Linear_leading_dims", net, inputs, inputs2):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export pt2
        d2 = {0: torch.export.Dim.AUTO, 1: torch.export.Dim.AUTO}
        d3 = {0: torch.export.Dim.AUTO, 1: torch.export.Dim.AUTO, 2: torch.export.Dim.AUTO}
        dynamic_shapes = (d2, d3, d3)
        ep = torch.export.export(net, inputs2, dynamic_shapes=dynamic_shapes)
        torch.export.save(ep, "test_nn_Linear_leading_dims_export.pt2")

        # pt2 to pnnx
        os.system("../../src/pnnx test_nn_Linear_leading_dims_export.pt2 inputshape=[1,5,17],[2,3,5,17],[2,3,5,17] inputshape2=[4,7,17],[3,4,7,17],[3,4,7,17] fp16=0")

        if not test_ncnn("test_nn_Linear_leading_dims_export", net, inputs, inputs2):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
