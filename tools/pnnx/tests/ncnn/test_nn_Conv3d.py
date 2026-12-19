# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.conv_0 = nn.Conv3d(in_channels=12, out_channels=16, kernel_size=3)
        self.conv_1 = nn.Conv3d(in_channels=16, out_channels=20, kernel_size=(2,3,4), stride=(2,2,1), padding=2, dilation=1)
        self.conv_2 = nn.Conv3d(in_channels=20, out_channels=24, kernel_size=(1,2,3), stride=1, padding=(2,4,1), dilation=1, groups=1, bias=False)
        if version.parse(torch.__version__) < version.parse('1.9'):
            self.conv_3 = nn.Conv3d(in_channels=24, out_channels=28, kernel_size=(5,4,3), stride=1, padding=0, dilation=1, groups=4, bias=True)
            self.conv_4 = nn.Conv3d(in_channels=28, out_channels=32, kernel_size=3, stride=1, padding=1, dilation=(1,2,2), groups=2, bias=False, padding_mode='zeros')
        else:
            self.conv_3 = nn.Conv3d(in_channels=24, out_channels=28, kernel_size=(5,4,3), stride=1, padding='valid', dilation=1, groups=4, bias=True)
            self.conv_4 = nn.Conv3d(in_channels=28, out_channels=32, kernel_size=3, stride=1, padding='same', dilation=(1,2,2), groups=2, bias=False, padding_mode='zeros')
        if version.parse(torch.__version__) >= version.parse('1.10'):
            self.conv_5 = nn.Conv3d(in_channels=32, out_channels=32, kernel_size=2, stride=2, padding=3, dilation=1, groups=32, bias=True, padding_mode='reflect')
            self.conv_6 = nn.Conv3d(in_channels=32, out_channels=28, kernel_size=2, stride=1, padding=2, dilation=1, groups=1, bias=False, padding_mode='replicate')
            # self.conv_7 = nn.Conv3d(in_channels=28, out_channels=24, kernel_size=3, stride=2, padding=(5,6,7), dilation=2, groups=1, bias=True, padding_mode='circular')

        self.conv_8 = nn.Conv3d(in_channels=28, out_channels=24, kernel_size=3, stride=2, padding=(5,6,7), dilation=2, groups=1, bias=True)
        if version.parse(torch.__version__) < version.parse('2.1'):
            self.conv_8 = torch.nn.utils.weight_norm(self.conv_8)
        else:
            self.conv_8 = torch.nn.utils.parametrizations.weight_norm(self.conv_8)

    def forward(self, x):
        x = self.conv_0(x)
        x = self.conv_1(x)
        x = self.conv_2(x)
        x = self.conv_3(x)
        x = self.conv_4(x)
        if version.parse(torch.__version__) < version.parse('1.10'):
            return x

        x = self.conv_5(x)
        x = self.conv_6(x)
        #x = self.conv_7(x)
        x = self.conv_8(x)

        return x

class ModelBatch(nn.Module):
    def __init__(self):
        super(ModelBatch, self).__init__()

        self.conv = nn.Conv3d(3, 4, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

def test():
    net = Model().half().float()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(1, 12, 48, 48, 64)

    a = net(x)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, x)
        mod.save("test_nn_Conv3d.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_nn_Conv3d.pt inputshape=[1,12,48,48,64]") != 0:
            return False

        # ncnn inference
        import test_nn_Conv3d_ncnn
        b = test_nn_Conv3d_ncnn.test_inference()

        if a.shape != b.shape or not torch.allclose(a, b, 1e-3, 1e-3):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x,))
        torch.export.save(ep, "test_nn_Conv3d_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_nn_Conv3d_export.pt2 inputshape=[1,12,48,48,64]") != 0:
            return False

        # ncnn inference
        import test_nn_Conv3d_export_ncnn
        b = test_nn_Conv3d_export_ncnn.test_inference()

        if a.shape != b.shape or not torch.allclose(a, b, 1e-3, 1e-3):
            return False

    return test_batch()

def test_batch():
    net = ModelBatch().half().float()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(2, 3, 5, 7, 9)

    a = net(x)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, x)
        mod.save("test_nn_Conv3d_batch.pt")

        # torchscript to pnnx
        if os.system("../../src/pnnx test_nn_Conv3d_batch.pt inputshape=[2,3,5,7,9]") != 0:
            return False

        # ncnn inference
        import test_nn_Conv3d_batch_ncnn
        b = test_nn_Conv3d_batch_ncnn.test_inference()

        if a.shape != b.shape or not torch.allclose(a, b, 1e-3, 1e-3):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export exported program
        ep = torch.export.export(net, (x,))
        torch.export.save(ep, "test_nn_Conv3d_batch_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_nn_Conv3d_batch_export.pt2 inputshape=[2,3,5,7,9]") != 0:
            return False

        # ncnn inference
        import test_nn_Conv3d_batch_export_ncnn
        b = test_nn_Conv3d_batch_export_ncnn.test_inference()

        if a.shape != b.shape or not torch.allclose(a, b, 1e-3, 1e-3):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
