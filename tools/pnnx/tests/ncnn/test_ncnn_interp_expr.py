# Copyright 2025 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, z, qx, qy, qz):
        out0 = F.interpolate(x, size=(x.size(2)//6), mode='nearest')
        out1 = F.interpolate(x, size=(y.size(1)*2), mode='linear', align_corners=True)
        out2 = F.interpolate(y, size=(z.size(3)+2,z.size(2)-2), mode='nearest')
        out3 = F.interpolate(z, size=(y.size(1)*2,y.size(1)*4), mode='bilinear', align_corners=True)
        out4 = F.interpolate(z, size=(y.size(3),y.size(2)), mode='bicubic', align_corners=False)

        out5 = F.interpolate(qx, size=(qx.size(2)//6), mode='nearest')
        out6 = F.interpolate(qx, size=(qy.size(1)*2), mode='linear', align_corners=True)
        out7 = F.interpolate(qy, size=(qz.size(3)+2,qz.size(2)-2), mode='nearest')
        out8 = F.interpolate(qz, size=(qy.size(1)*2,qy.size(1)*4), mode='bilinear', align_corners=True)
        out9 = F.interpolate(qz, size=(qy.size(3),qy.size(2)), mode='bicubic', align_corners=False)

        return out0, out1, out2, out3, out4, out5, out6, out7, out8, out9

def test_ncnn(name, net, inputs, inputs2):
    import ncnn
    with ncnn.Net() as ncnn_net:
        ncnn_net.load_param(name + ".ncnn.param")
        ncnn_net.load_model(name + ".ncnn.bin")

        for args in (inputs, inputs2):
            a = net(*args)
            with ncnn_net.create_extractor() as ex:
                for i, x in enumerate(args):
                    ex.input("in%d" % i, ncnn.Mat(x.numpy(), batch_index=0).clone())

                for i, a0 in enumerate(a):
                    _, out = ex.extract("out%d" % i)
                    b0 = torch.from_numpy(out.numpy(batch_index=0))
                    if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
                        return False
    return True

def test():
    net = Model().half().float()
    net.eval()

    torch.manual_seed(0)
    x0 = torch.rand(1, 13, 120)
    y0 = torch.rand(1, 3, 32, 32)
    z0 = torch.rand(1, 1, 64, 48)
    qx0 = torch.rand(2, 13, 120)
    qy0 = torch.rand(2, 3, 32, 32)
    qz0 = torch.rand(2, 1, 64, 48)

    x1 = torch.rand(1, 15, 40)
    y1 = torch.rand(1, 5, 14, 12)
    z1 = torch.rand(1, 2, 50, 44)
    qx1 = torch.rand(2, 15, 40)
    qy1 = torch.rand(2, 5, 14, 12)
    qz1 = torch.rand(2, 2, 50, 44)

    inputs = (x0, y0, z0, qx0, qy0, qz0)
    inputs2 = (x1, y1, z1, qx1, qy1, qz1)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, inputs)
        mod.save("test_ncnn_interp_expr.pt")

        # torchscript to pnnx
        os.system("../../src/pnnx test_ncnn_interp_expr.pt inputshape=[1,13,120],[1,3,32,32],[1,1,64,48],[2,13,120],[2,3,32,32],[2,1,64,48] inputshape2=[1,15,40],[1,5,14,12],[1,2,50,44],[2,15,40],[2,5,14,12],[2,2,50,44]")

        if not test_ncnn("test_ncnn_interp_expr", net, inputs, inputs2):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export pt2
        dynamic_shapes = tuple({i: torch.export.Dim.AUTO for i in range(x.dim()) if x.size(i) != y.size(i)}
                               for x, y in zip(inputs, inputs2))
        ep = torch.export.export(net, inputs2, dynamic_shapes=dynamic_shapes)
        torch.export.save(ep, "test_ncnn_interp_expr_export.pt2")

        # pt2 to pnnx
        os.system("../../src/pnnx test_ncnn_interp_expr_export.pt2 inputshape=[1,13,120],[1,3,32,32],[1,1,64,48],[2,13,120],[2,3,32,32],[2,1,64,48] inputshape2=[1,15,40],[1,5,14,12],[1,2,50,44],[2,15,40],[2,5,14,12],[2,2,50,44]")

        if not test_ncnn("test_ncnn_interp_expr_export", net, inputs, inputs2):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
