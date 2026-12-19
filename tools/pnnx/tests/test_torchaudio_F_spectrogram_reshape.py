# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
from packaging import version
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.register_buffer("window", torch.hann_window(32))

    def forward(self, x, y, z):
        x = torch.stft(x.reshape(-1, 128), n_fft=32, hop_length=8, window=self.window, return_complex=True)
        y = torch.stft(y.reshape(-1, 128), n_fft=32, hop_length=8, window=self.window, return_complex=True)
        z = torch.stft(z.reshape(-1, 128), n_fft=32, hop_length=8, window=self.window, return_complex=True)
        out0 = x.reshape(17, 17).abs().pow(2)
        out1 = y.reshape(1, 17, 17).abs().pow(2)
        out2 = z.reshape(1, 1, 17, 17).abs().pow(2)
        return out0, out1, out2

class ReshapeModel(nn.Module):
    def __init__(self):
        super(ReshapeModel, self).__init__()

        self.register_buffer("window", torch.hann_window(32))

    def forward(self, x):
        shape = x.size()
        packed = x.reshape(-1, shape[-1])
        spec = torch.stft(packed, n_fft=32, hop_length=8, window=self.window, return_complex=True)
        return spec.reshape(1, 1, 1, -1).abs().pow(2)

def test(pt2):
    net = Model()
    net.eval()

    torch.manual_seed(0)
    inputs = (torch.rand(128), torch.rand(1, 128), torch.rand(1, 1, 128))
    inputs2 = (torch.rand(160), torch.rand(1, 160), torch.rand(1, 1, 160))

    name = "test_torchaudio_F_spectrogram_reshape"
    if pt2:
        name += "_export"
        ep = torch.export.export(net, inputs)
        torch.export.save(ep, name + ".pt2")
    else:
        mod = torch.jit.trace(net, inputs)
        mod.save(name + ".pt")

    suffix = ".pt2" if pt2 else ".pt"
    import os
    if os.system("../src/pnnx " + name + suffix + " inputshape=[128],[1,128],[1,1,128]") != 0:
        return False

    # pnnx inference
    import importlib
    converted = importlib.import_module(name + "_pnnx").Model()
    converted.eval()
    a = net(*inputs)
    b = converted(*inputs)
    if len(a) != len(b):
        return False
    for a0, b0 in zip(a, b):
        if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
            return False
    with open(name + ".pnnx.param") as f:
        if f.read().count("torch.stft " if pt2 else "torchaudio.functional.spectrogram ") != 3:
            return False

    # flattening the frequency and time axes must keep the reshape
    net = ReshapeModel()
    net.eval()
    name = "test_torchaudio_F_spectrogram_reshape_flatten"
    if pt2:
        name += "_export"
        ep = torch.export.export(net, (inputs[2],), dynamic_shapes=({2: torch.export.Dim.AUTO},))
        torch.export.save(ep, name + ".pt2")
    else:
        mod = torch.jit.trace(net, inputs[2])
        mod.save(name + ".pt")
    if os.system("../src/pnnx " + name + suffix + " inputshape=[1,1,128] inputshape2=[1,1,160]") != 0:
        return False

    converted = importlib.import_module(name + "_pnnx").Model()
    converted.eval()
    for args in (inputs, inputs2):
        a = net(args[2])
        b = converted(args[2])
        if a.shape != b.shape or not torch.allclose(a, b, 1e-4, 1e-4):
            return False
    with open(name + ".pnnx.param") as f:
        if "torchaudio.functional.spectrogram " in f.read():
            return False
    return True

if __name__ == "__main__":
    if version.parse(torch.__version__) < version.parse('2.16') and not test(False):
        exit(1)
    if version.parse(torch.__version__) >= version.parse('2.11') and not test(True):
        exit(1)
