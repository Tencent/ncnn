# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torchaudio
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.normalized = "frame_length" if version.parse(torchaudio.__version__) >= version.parse("0.13.0") else False

    def forward(self, x, y, z):
        out0 = torchaudio.functional.spectrogram(x, n_fft=32, window=torch.hann_window(24), win_length=24, hop_length=8, pad=0, center=True, normalized=True, power=1)
        out1 = torchaudio.functional.spectrogram(x, n_fft=32, window=torch.hann_window(32), win_length=32, hop_length=8, pad=0, center=True, normalized=False, power=None)
        out2 = torchaudio.functional.spectrogram(y, n_fft=32, window=torch.hamming_window(24), win_length=24, hop_length=8, pad=8, center=False, pad_mode="constant", onesided=False, normalized=self.normalized, power=2)
        out3 = torchaudio.functional.spectrogram(x, n_fft=32, window=torch.hann_window(24), win_length=24, hop_length=8, pad=0, center=True, normalized=False, power=2)
        out4 = torchaudio.functional.spectrogram(x.transpose(0, 1), n_fft=32, window=torch.hann_window(24), win_length=24, hop_length=8, pad=0, center=True, normalized=False, power=2)

        # keep the input batch axis fixed before moving it to the waveform time axis
        out5 = torchaudio.functional.spectrogram(z, n_fft=4, window=torch.hann_window(4), win_length=4, hop_length=2, pad=0, center=False, normalized=False, power=2)
        out6 = torchaudio.functional.spectrogram(z.t(), n_fft=4, window=torch.hann_window(4), win_length=4, hop_length=2, pad=0, center=False, normalized=False, power=2)
        out7 = torchaudio.functional.spectrogram(z.t(), n_fft=4, window=torch.hann_window(4), win_length=4, hop_length=2, pad=2, center=False, normalized=False, power=2)
        out8 = torchaudio.functional.spectrogram(z.t(), n_fft=4, window=torch.hann_window(4), win_length=4, hop_length=2, pad=2, center=False, normalized=False, power=None)
        if torch.is_complex(out1):
            out1 = torch.view_as_real(out1)
        if torch.is_complex(out8):
            out8 = torch.view_as_real(out8)
        return out0, out1, out2, out3, out4, out5, out6, out7, out8

class ModelPT2(Model):
    def __init__(self):
        super(ModelPT2, self).__init__()
        self.register_buffer("window", torch.hann_window(32))
        self.register_buffer("norm", self.window.norm())

    def forward(self, x, y, z):
        outputs = super().forward(x, y, z)

        # changing the order of two dynamic dimensions must preserve the reshape
        packed = x.reshape(-1, x.size(2))
        a = torch.stft(packed, 32, 8, window=torch.hann_window(32), center=True, return_complex=True)
        b = torch.stft(packed, 32, 8, window=torch.hann_window(32), center=False, return_complex=True)
        a = a.reshape(x.size(1), x.size(0), a.size(1), a.size(2)).abs().pow(2)
        b = b.reshape(x.size(1), x.size(0), b.size(1), b.size(2)).abs()
        c = torch.stft(packed, 32, 4, window=self.window, center=True, return_complex=True)
        d = torch.stft(packed, 32, 4, window=self.window, center=False, return_complex=True)
        c = (c.reshape(x.size(1), x.size(0), c.size(1), c.size(2)) / self.norm).abs().pow(2)
        d = (d.reshape(x.size(1), x.size(0), d.size(1), d.size(2)) / self.norm).abs()
        return outputs + (a, b, c, d)

class Spectrogram(nn.Module):
    def forward(self, x):
        window = torch.hann_window(32)
        a = torchaudio.functional.spectrogram(x, 0, window, 32, 8, 32, 2, "window")
        b = torchaudio.functional.spectrogram(x, 0, window, 32, 8, 32, 2, False, pad_mode="circular")
        c = torchaudio.functional.spectrogram(x.reshape(6, 128), 0, window, 32, 8, 32, 2, False)
        d = torch.stft(x.reshape(6, 128), 32, 8, window=window, center=False, return_complex=True)
        e = torch.view_as_real(d / window.norm())
        return a, b, c, e

class SpectrogramMagnitude(nn.Module):
    def forward(self, x):
        window = torch.hann_window(32)
        a = torchaudio.functional.spectrogram(x, 0, window, 32, 8, 32, None, "window", center=False)
        b = torchaudio.functional.spectrogram(x, 0, window, 32, 8, 32, 1, "window", center=False)
        c = torchaudio.functional.spectrogram(x, 0, window, 32, 8, 32, 2, "window", center=False)
        d = torchaudio.functional.spectrogram(x, 0, window, 32, 8, 32, 2, False)
        e = torchaudio.functional.spectrogram(x, 0, window, 32, 4, 32, 1, False)

        # keep the reshape when the leading dimensions change order
        packed = x.reshape(-1, x.size(2))
        f = torch.stft(packed, 32, 8, window=window, center=False, return_complex=True)
        g = torch.stft(packed, 32, 4, window=window, center=True, return_complex=True)
        f = f.reshape(x.size(1), x.size(0), f.size(1), f.size(2)).abs()
        g = (g.reshape(x.size(1), x.size(0), g.size(1), g.size(2)) / window.norm()).abs().pow(2)
        return torch.view_as_real(a), b, c, (d + 1e-5).log(), e * 3, f, g

class SpectrogramReshape(nn.Module):
    def forward(self, x):
        y = torch.nn.functional.avg_pool1d(x, 2)
        z = torch.stft(y.reshape(-1, y.size(1)), 32, 8, window=torch.hann_window(32), return_complex=True)
        return z.reshape(x.size(0) * 17, 1, z.size(-1)).abs(), y

def test_spectrogram():
    import os
    import ncnn

    torch.manual_seed(0)
    x = torch.rand(2, 3, 128)
    net = Spectrogram().eval()
    a = net(x)
    ep = torch.export.export(net, (x,))
    torch.export.save(ep, "test_spectrogram.pt2")
    os.system("../../src/pnnx test_spectrogram.pt2 fp16=0")

    import test_spectrogram_ncnn
    b = test_spectrogram_ncnn.test_inference()
    if len(a) != len(b):
        return False
    for a0, b0 in zip(a, b):
        if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
            return False

    net = SpectrogramMagnitude().eval()
    a = net(x)
    ep = torch.export.export(net, (x,))
    torch.export.save(ep, "test_spectrogram_magnitude.pt2")
    os.system("../../src/pnnx test_spectrogram_magnitude.pt2 fp16=0")

    import test_spectrogram_magnitude_ncnn
    b = test_spectrogram_magnitude_ncnn.test_inference()
    if len(a) != len(b):
        return False
    for a0, b0 in zip(a, b):
        if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
            return False

    # avg_pool1d consumes a waveform without a batch axis
    torch.manual_seed(0)
    x = torch.rand(3, 128)
    x2 = torch.rand(4, 160)
    net = SpectrogramReshape().eval()
    dynamic_shapes = ({0: torch.export.Dim.AUTO, 1: torch.export.Dim.AUTO},)
    ep = torch.export.export(net, (x,), dynamic_shapes=dynamic_shapes)
    torch.export.save(ep, "test_spectrogram_reshape.pt2")
    os.system("../../src/pnnx test_spectrogram_reshape.pt2 inputshape=[3,128] inputshape2=[4,160] fp16=0")

    with ncnn.Net() as ncnn_net:
        ncnn_net.load_param("test_spectrogram_reshape.ncnn.param")
        ncnn_net.load_model("test_spectrogram_reshape.ncnn.bin")

        for data in (x, x2):
            a = net(data)
            with ncnn_net.create_extractor() as ex:
                ex.input("in0", ncnn.Mat(data.numpy()).clone())
                for i, a0 in enumerate(a):
                    _, out = ex.extract("out%d" % i)
                    b0 = torch.from_numpy(out.numpy())
                    if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
                        return False
    return True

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
                    ex.input("in%d" % i, ncnn.Mat(x.numpy(), batch_index=0).clone())

                for i, a0 in enumerate(a):
                    _, out = ex.extract("out%d" % i)
                    b0 = torch.from_numpy(out.numpy(batch_index=0))
                    if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-3, 1e-3):
                        return False
    return True

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    inputs = (torch.rand(2, 3, 128), torch.rand(2, 3, 2, 128), torch.rand(8, 64))
    inputs2 = (torch.rand(3, 4, 160), torch.rand(3, 2, 4, 160), torch.rand(10, 80))

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, inputs)
        mod.save("test_torchaudio_F_spectrogram_batch.pt")

        # torchscript to pnnx
        os.system("../../src/pnnx test_torchaudio_F_spectrogram_batch.pt inputshape=[2,3,128],[2,3,2,128],[8,64] inputshape2=[3,4,160],[3,2,4,160],[10,80] fp16=0")

        if not test_ncnn("test_torchaudio_F_spectrogram_batch", net, inputs, inputs2):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        if not test_spectrogram():
            return False

        # export pt2
        net = ModelPT2().eval()
        dynamic_shapes = tuple({i: torch.export.Dim.AUTO for i in range(x.dim())} for x in inputs)
        ep = torch.export.export(net, inputs, dynamic_shapes=dynamic_shapes).run_decompositions({})
        torch.export.save(ep, "test_torchaudio_F_spectrogram_batch_export.pt2")

        # pt2 to pnnx
        os.system("../../src/pnnx test_torchaudio_F_spectrogram_batch_export.pt2 inputshape=[2,3,128],[2,3,2,128],[8,64] inputshape2=[3,4,160],[3,2,4,160],[10,80] fp16=0")

        if not test_ncnn("test_torchaudio_F_spectrogram_batch_export", net, inputs, inputs2):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
