# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torchaudio
from packaging import version

class MelScale(nn.Module):
    def __init__(self, fb):
        super(MelScale, self).__init__()
        self.register_buffer("fb", fb)

    def forward(self, x):
        shape = x.size()
        x = x.reshape(-1, shape[-2], shape[-1])
        x = torch.matmul(x.transpose(1, 2), self.fb).transpose(1, 2)
        return x.reshape(shape[:-2] + x.shape[-2:])

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.mel = torchaudio.transforms.MelSpectrogram(n_fft=32, win_length=24, hop_length=8, n_mels=8)
        self.magnitude = torchaudio.transforms.MelSpectrogram(n_fft=32, win_length=24, hop_length=8, n_mels=8, power=1)
        self.normalized = torchaudio.transforms.MelSpectrogram(n_fft=32, win_length=24, hop_length=8, n_mels=8, normalized=True)

        self.mel_scale = MelScale(self.mel.mel_scale.fb)

    def forward(self, x, y, z):
        out0 = self.mel(x)
        out1 = self.mel(y)
        out2 = self.mel(z)
        out3 = self.magnitude(x)
        out4 = self.magnitude(y)
        out5 = self.magnitude(z)
        out6 = self.normalized(x)
        out7 = self.normalized(y)
        out8 = self.normalized(z)
        # exercise the pack and unpack operations used by older torchaudio versions
        out9 = self.mel_scale(self.mel.spectrogram(x))
        out10 = self.mel_scale(self.mel.spectrogram(y))
        out11 = self.mel_scale(self.mel.spectrogram(z))
        out12 = self.mel_scale(self.magnitude.spectrogram(x))
        out13 = self.mel_scale(self.magnitude.spectrogram(y))
        out14 = self.mel_scale(self.magnitude.spectrogram(z))
        out15 = self.mel_scale(self.normalized.spectrogram(x))
        out16 = self.mel_scale(self.normalized.spectrogram(y))
        out17 = self.mel_scale(self.normalized.spectrogram(z))
        return out0, out1, out2, out3, out4, out5, out6, out7, out8, out9, out10, out11, out12, out13, out14, out15, out16, out17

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
                    ex.input("in%d" % i, ncnn.Mat(x.numpy(), batch_index=233 if x.dim() == 1 else 0).clone())

                for i, a0 in enumerate(a):
                    _, out = ex.extract("out%d" % i)
                    b0 = torch.from_numpy(out.numpy(batch_index=0 if a0.dim() == out.dims + 1 else 233))
                    if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-3, 1e-3):
                        return False
    return True

def test():
    net = Model()
    net.eval()

    torch.manual_seed(0)
    inputs = (torch.rand(128), torch.rand(1, 128), torch.rand(2, 3, 128))
    inputs2 = (torch.rand(160), torch.rand(1, 160), torch.rand(2, 3, 160))

    import os

    if version.parse(torch.__version__) < version.parse('2.16'):
        # export torchscript
        mod = torch.jit.trace(net, inputs)
        mod.save("test_torchaudio_MelSpectrogram.pt")

        # torchscript to pnnx
        os.system("../../src/pnnx test_torchaudio_MelSpectrogram.pt inputshape=[128],[1,128],[2,3,128] inputshape2=[160],[1,160],[2,3,160] fp16=0")

        if not test_ncnn("test_torchaudio_MelSpectrogram", net, inputs, inputs2):
            return False

    if version.parse(torch.__version__) >= version.parse('2.11'):
        # export pt2
        dynamic_shapes = ({0: torch.export.Dim.AUTO}, {1: torch.export.Dim.AUTO}, {2: torch.export.Dim.AUTO})
        ep = torch.export.export(net, inputs, dynamic_shapes=dynamic_shapes).run_decompositions({})
        torch.export.save(ep, "test_torchaudio_MelSpectrogram_export.pt2")

        # pt2 to pnnx
        os.system("../../src/pnnx test_torchaudio_MelSpectrogram_export.pt2 inputshape=[128],[1,128],[2,3,128] inputshape2=[160],[1,160],[2,3,160] fp16=0")

        if not test_ncnn("test_torchaudio_MelSpectrogram_export", net, inputs, inputs2):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
