# Copyright 2024 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, y, q):
        out0 = torch.stft(x, n_fft=64, window=torch.hann_window(44), win_length=44, center=True, normalized=True, return_complex=True)
        out1 = torch.stft(x, n_fft=128, center=False, onesided=True, return_complex=True)
        out2 = torch.stft(y, n_fft=512, window=torch.hamming_window(256), win_length=256, hop_length=128, center=True, pad_mode='constant', onesided=True, return_complex=True)
        out3 = torch.stft(y, n_fft=512, center=True, onesided=False, return_complex=True)
        out4 = torch.stft(q, n_fft=64, window=torch.hann_window(44), win_length=44, center=True, normalized=True, return_complex=True)
        out0 = torch.view_as_real(out0)
        out1 = torch.view_as_real(out1)
        out2 = torch.view_as_real(out2)
        out3 = torch.view_as_real(out3)
        out4 = torch.view_as_real(out4)
        return out0, out1, out2, out3, out4

class ModelReshape(nn.Module):
    def forward(self, x):
        # splitting each waveform in two changes the number of frames
        x = x.reshape(4, -1)
        x = torch.stft(x, n_fft=16, hop_length=4, window=torch.hann_window(16), center=False, return_complex=True)
        return x.reshape(2, 9, -1).abs()

def test_reshape(pt2):
    import os
    import ncnn

    net = ModelReshape().eval()
    x = torch.rand(2, 128)
    x2 = torch.rand(2, 160)

    if pt2:
        name = "test_torch_stft_reshape_export"
        ep = torch.export.export(net, (x,), dynamic_shapes=({1: torch.export.Dim.AUTO},))
        torch.export.save(ep, name + ".pt2")
    else:
        name = "test_torch_stft_reshape"
        mod = torch.jit.trace(net, x)
        mod.save(name + ".pt")

    os.system("../../src/pnnx " + name + (".pt2" if pt2 else ".pt") + " inputshape=[2,128] inputshape2=[2,160] fp16=0")

    with ncnn.Net() as ncnn_net:
        ncnn_net.load_param(name + ".ncnn.param")
        ncnn_net.load_model(name + ".ncnn.bin")

        for data in (x, x2):
            a = net(data)
            with ncnn_net.create_extractor() as ex:
                ex.input("in0", ncnn.Mat(data.numpy()).clone())
                _, out = ex.extract("out0")
                b = torch.from_numpy(out.numpy())
                if a.shape != b.shape or not torch.allclose(a, b, 1e-4, 1e-4):
                    return False
    return True

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    x = torch.rand(2560)
    y = torch.rand(1000)
    q = torch.rand(2, 2560)

    a = net(x, y, q)

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, (x, y, q))
        mod.save("test_torch_stft.pt")

        # torchscript to pnnx
        os.system("../../src/pnnx test_torch_stft.pt inputshape=[2560],[1000],[2,2560]")

        # ncnn inference
        import test_torch_stft_ncnn
        b = test_torch_stft_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-3, 1e-3):
                return False

        if not test_reshape(False):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export pt2
        ep = torch.export.export(net, (x, y, q))
        torch.export.save(ep, "test_torch_stft_export.pt2")

        # pt2 to pnnx
        os.system("../../src/pnnx test_torch_stft_export.pt2 inputshape=[2560],[1000],[2,2560]")

        # ncnn inference
        import test_torch_stft_export_ncnn
        b = test_torch_stft_export_ncnn.test_inference()

        if len(a) != len(b):
            return False
        for a0, b0 in zip(a, b):
            if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-3, 1e-3):
                return False

        if not test_reshape(True):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
