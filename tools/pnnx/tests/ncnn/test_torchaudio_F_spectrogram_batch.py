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
        return a, b, c

class SpectrogramReshape(nn.Module):
    def forward(self, x):
        y = torch.nn.functional.avg_pool1d(x, 2)
        z = torch.stft(y.reshape(-1, y.size(1)), 32, 8, window=torch.hann_window(32), return_complex=True)
        return z.reshape(x.size(0) * 17, 1, z.size(-1)).abs(), y

def test_spectrogram():
    import os

    torch.manual_seed(0)
    x = torch.rand(2, 3, 128)
    net = Spectrogram().eval()
    a = net(x)
    ep = torch.export.export(net, (x,))
    torch.export.save(ep, "test_spectrogram.pt2")
    if os.system("../../src/pnnx test_spectrogram.pt2 fp16=0") != 0:
        return False

    import test_spectrogram_ncnn
    b = test_spectrogram_ncnn.test_inference()
    if len(a) != len(b):
        return False
    for ref, out in zip(a, b):
        if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
            return False

    # avg_pool1d consumes a waveform without a batch axis
    torch.manual_seed(0)
    x = torch.rand(3, 128)
    net = SpectrogramReshape().eval()
    a = net(x)
    dynamic_shapes = ({0: torch.export.Dim.AUTO, 1: torch.export.Dim.AUTO},)
    ep = torch.export.export(net, (x,), dynamic_shapes=dynamic_shapes)
    torch.export.save(ep, "test_spectrogram_reshape.pt2")
    if os.system("../../src/pnnx test_spectrogram_reshape.pt2 inputshape=[3,128] inputshape2=[4,160] fp16=0") != 0:
        return False

    import test_spectrogram_reshape_ncnn
    b = test_spectrogram_reshape_ncnn.test_inference()
    if len(a) != len(b):
        return False
    for ref, out in zip(a, b):
        if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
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
        if os.system("../../src/pnnx test_torchaudio_F_spectrogram_batch.pt inputshape=[2,3,128],[2,3,2,128],[8,64] inputshape2=[3,4,160],[3,2,4,160],[10,80] fp16=0") != 0:
            return False

        # ncnn inference
        import ncnn
        with ncnn.Net() as ncnn_net:
            ncnn_net.opt.num_threads = 2
            if ncnn_net.load_param("test_torchaudio_F_spectrogram_batch.ncnn.param") != 0 or ncnn_net.load_model("test_torchaudio_F_spectrogram_batch.ncnn.bin") != 0:
                return False
            for input_index, args in enumerate((inputs, inputs2)):
                a = net(*args)
                with ncnn_net.create_extractor() as ex:
                    for i, x in enumerate(args):
                        if ex.input("in%d" % i, ncnn.Mat(x.numpy(), batch_index=0).clone()) != 0:
                            return False
                    for i, a0 in enumerate(a):
                        ret, out = ex.extract("out%d" % i)
                        if ret != 0:
                            return False
                        b0 = torch.from_numpy(out.numpy(batch_index=0).copy())
                        if a0.shape != b0.shape:
                            print("input set %d output %d shape mismatch: torch %s ncnn %s" % (input_index, i, tuple(a0.shape), tuple(b0.shape)))
                            return False
                        if not torch.allclose(a0, b0, 1e-3, 1e-3):
                            print("input set %d output %d shape %s max error %g" % (input_index, i, tuple(a0.shape), (a0 - b0).abs().max().item()))
                            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        if not test_spectrogram():
            return False

        # export exported program
        net = ModelPT2().eval()
        dynamic_shapes = ({0: torch.export.Dim.AUTO, 1: torch.export.Dim.AUTO, 2: torch.export.Dim.AUTO}, {0: torch.export.Dim.AUTO, 1: torch.export.Dim.AUTO, 2: torch.export.Dim.AUTO, 3: torch.export.Dim.AUTO}, {0: torch.export.Dim.AUTO, 1: torch.export.Dim.AUTO})
        ep = torch.export.export(net, inputs, dynamic_shapes=dynamic_shapes).run_decompositions({})
        torch.export.save(ep, "test_torchaudio_F_spectrogram_batch_export.pt2")

        # exported program to pnnx
        if os.system("../../src/pnnx test_torchaudio_F_spectrogram_batch_export.pt2 inputshape=[2,3,128],[2,3,2,128],[8,64] inputshape2=[3,4,160],[3,2,4,160],[10,80] fp16=0") != 0:
            return False

        # ncnn inference
        import ncnn
        with ncnn.Net() as ncnn_net:
            ncnn_net.opt.num_threads = 2
            if ncnn_net.load_param("test_torchaudio_F_spectrogram_batch_export.ncnn.param") != 0 or ncnn_net.load_model("test_torchaudio_F_spectrogram_batch_export.ncnn.bin") != 0:
                return False
            for input_index, args in enumerate((inputs, inputs2)):
                a = net(*args)
                with ncnn_net.create_extractor() as ex:
                    for i, x in enumerate(args):
                        if ex.input("in%d" % i, ncnn.Mat(x.numpy(), batch_index=0).clone()) != 0:
                            return False
                    for i, a0 in enumerate(a):
                        ret, out = ex.extract("out%d" % i)
                        if ret != 0:
                            return False
                        b0 = torch.from_numpy(out.numpy(batch_index=0).copy())
                        if a0.shape != b0.shape:
                            print("input set %d output %d shape mismatch: torch %s ncnn %s" % (input_index, i, tuple(a0.shape), tuple(b0.shape)))
                            return False
                        if not torch.allclose(a0, b0, 1e-3, 1e-3):
                            print("input set %d output %d shape %s max error %g" % (input_index, i, tuple(a0.shape), (a0 - b0).abs().max().item()))
                            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
