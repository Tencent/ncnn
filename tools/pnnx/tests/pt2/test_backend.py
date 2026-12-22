# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import importlib.util
import pathlib
import subprocess

import torch
from packaging import version


class Identity(torch.nn.Module):
    def forward(self, x):
        return x * torch.ones_like(x)


class Like(torch.nn.Module):
    def forward(self, x):
        y = x + torch.ones_like(x)
        return y + torch.full_like(y, 2.25)


class FullLike(torch.nn.Module):
    def forward(self, x):
        y = x - torch.full_like(x, True)
        return y * torch.full_like(y, 3)


class HalfWeight(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('weight', torch.tensor([1.25, -2.5, 0.125, 4.0], dtype=torch.float16))

    def forward(self, x):
        return x * self.weight


class ConstantIndices(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.embedding = torch.nn.Embedding(10, 4)
        self.register_buffer('indices', torch.tensor([[0, 3, 9]], dtype=dtype))

    def forward(self, x):
        return self.embedding(self.indices) + x


class SliceCopy(torch.nn.Module):
    def forward(self, x):
        a = x.new_empty(2, 7, 4)
        a[:, :3] = x[:, :3]
        a[:, 3:7] = x[:, 3:]
        b = x.new_empty(2, 7, 4)
        b[:, :4] = x[:, 3:]
        b[:, 4:11] = x[:, :3]
        return a + b


class DynamicPad(torch.nn.Module):
    def forward(self, x):
        y = torch.nn.functional.pad(x, (x.size(1), x.size(1)))
        y = torch.stft(y.reshape(-1, y.size(-1)), 32, 8, window=torch.hann_window(32), center=False, return_complex=True)
        return y.reshape(x.size(0), x.size(1), y.size(-2), y.size(-1)).abs()


class WindowNorm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('window', torch.hann_window(32))
        self.register_buffer('norm', self.window.norm().reshape(1, 1, 1))

    def forward(self, x):
        y = torch.stft(x.reshape(1, 128), 32, 8, window=self.window, return_complex=True)
        return (y.reshape(17, 17) / self.norm).abs().pow(2)


class InverseSpectrogram(torch.nn.Module):
    def forward(self, x):
        y = torch.view_as_complex(x).reshape(1, 17, 17)
        y = torch.istft(y, 32, 8, window=torch.hann_window(32), length=120)
        return y.reshape(-1)


def check_spectrogram():
    # dynamic padding is not the fixed center padding inserted by stft
    name = 'test_pt2_backend_stft_pad'
    dynamic_shapes = ({0: torch.export.Dim.AUTO, 1: torch.export.Dim.AUTO, 2: torch.export.Dim.AUTO},)
    ep = torch.export.export(DynamicPad(), (torch.zeros(2, 3, 128),), dynamic_shapes=dynamic_shapes)
    torch.export.save(ep, name + '.pt2')
    subprocess.run(['../../src/pnnx', name + '.pt2', 'inputshape=[2,3,128]', 'inputshape2=[3,4,160]'], check=True)
    net = load_module(pathlib.Path(name + '_pnnx.py')).Model().eval()
    for shape in ((2, 3, 128), (3, 4, 160)):
        x = torch.rand(*shape)
        a = net(x)
        b = DynamicPad()(x)
        if a.shape != b.shape or not torch.allclose(a, b, 1e-4, 1e-4):
            return False
    param = pathlib.Path(name + '.ncnn.param').read_text()
    if 'Spectrogram ' not in param:
        return False
    if any(line.startswith('Spectrogram ') and '5=1' in line.split() for line in param.splitlines()):
        return False
    if 'F.pad ' in param:
        if 'pnnx.Expression ' not in param:
            return False
    else:
        torch.manual_seed(0)
        ref = DynamicPad()(torch.rand(2, 3, 128))
        out = load_module(pathlib.Path(name + '_ncnn.py')).test_inference()
        if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
            return False

    # window normalization broadcasts a new leading dimension
    name = 'test_pt2_backend_window_norm'
    torch.manual_seed(0)
    x = torch.rand(128)
    model = WindowNorm().eval()
    ep = torch.export.export(model, (x,))
    torch.export.save(ep, name + '.pt2')
    subprocess.run(['../../src/pnnx', name + '.pt2', 'fp16=0'], check=True)
    ref = model(x)
    out = load_module(pathlib.Path(name + '_pnnx.py')).Model().eval()(x)
    if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
        return False
    param = pathlib.Path(name + '.ncnn.param').read_text()
    if 'torch.stft ' in param:
        if 'BinaryOp ' not in param or 'Spectrogram ' in param:
            return False
    else:
        out = load_module(pathlib.Path(name + '_ncnn.py')).test_inference()
        if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
            return False

    # inverse spectrogram does not implement explicit length
    name = 'test_pt2_backend_istft_length'
    ep = torch.export.export(InverseSpectrogram(), (torch.zeros(17, 17, 2),))
    torch.export.save(ep, name + '.pt2')
    subprocess.run(['../../src/pnnx', name + '.pt2'], check=True)
    torch.manual_seed(0)
    x = torch.rand(17, 17, 2)
    ref = InverseSpectrogram()(x)
    out = load_module(pathlib.Path(name + '_pnnx.py')).Model().eval()(x)
    if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
        return False
    param = pathlib.Path(name + '.ncnn.param').read_text()
    if 'torch.istft ' in param:
        if 'torch.view_as_complex ' not in param or 'InverseSpectrogram ' in param:
            return False
    else:
        out = load_module(pathlib.Path(name + '_ncnn.py')).test_inference()
        if ref.shape != out.shape or not torch.allclose(ref, out, 1e-4, 1e-4):
            return False
    return True


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(name, model, x, options=()):
    prefix = 'test_pt2_backend_' + name
    model.eval()
    torch.export.save(torch.export.export(model, (x,)), prefix + '.pt2')

    # Start with fresh backend paths so artifact checks refer to this run.
    ncnn_paths = [pathlib.Path(prefix + suffix) for suffix in ('.ncnn.param', '.ncnn.bin', '_ncnn.py')]
    for path in ncnn_paths:
        path.unlink(missing_ok=True)
    result = subprocess.run(['../../src/pnnx', prefix + '.pt2', 'fp16=0', *options],
                            capture_output=True, text=True, timeout=90)
    if result.returncode != 0:
        print(name, result.stderr)
        return False
    for suffix in ('.pnnx.param', '.pnnx.bin', '_pnnx.py'):
        if not pathlib.Path(prefix + suffix).is_file():
            return False
    actual = load_module(pathlib.Path(prefix + '_pnnx.py')).Model().eval()(x)
    expected = model(x)
    if actual.dtype != expected.dtype or actual.shape != expected.shape or not torch.allclose(actual, expected, 2e-5, 2e-5):
        print(name, 'pnnx output mismatch')
        return False

    if not all(path.is_file() for path in ncnn_paths):
        return False
    if x.dtype in (torch.int32, torch.int64):
        if 'Embed' not in ncnn_paths[0].read_text() or 'dtype=torch.int)' not in ncnn_paths[2].read_text():
            return False
        if x.dtype == torch.int64 and 'replace ncnn input torch.long type with torch.int' not in result.stderr:
            return False
    if isinstance(model, ConstantIndices):
        # Confirm that this actually tests serialized integer indices rather
        # than an embedding result folded into a floating-point attribute.
        if 'Embed' not in ncnn_paths[0].read_text() or 'MemoryData' not in ncnn_paths[0].read_text():
            return False

    # The generated ncnn example creates the same seed-0 inputs as test(). For
    # int64 embedding it explicitly creates i32 inputs, not reinterpreted bytes.
    actual = load_module(ncnn_paths[2]).test_inference()
    if actual.shape != expected.shape or not torch.allclose(actual, expected, 2e-5, 2e-5):
        print(name, 'ncnn output mismatch', actual, expected)
        return False
    return True


def test():
    if version.parse(torch.__version__) < version.parse('2.11'):
        return True

    torch.set_num_threads(1)
    if not check_spectrogram():
        return False

    torch.manual_seed(0)
    if not check('slice_copy', SliceCopy(), torch.rand(2, 7, 4)):
        return False

    torch.manual_seed(0)
    x = torch.rand(2, 4)
    if not check('identity', Identity(), x):
        return False
    if not check('like', Like(), x):
        return False
    if pathlib.Path('test_pt2_backend_like.ncnn.bin').stat().st_size != 0:
        return False
    if not check('full_like', FullLike(), x):
        return False
    if not check('half_weight', HalfWeight(), x):
        return False
    for dtype in (torch.int32, torch.int64):
        for shape in ((3,), (1, 3), (2, 3)):
            model = torch.nn.Embedding(10, 4).eval()
            torch.manual_seed(0)
            indices = torch.randint(10, shape, dtype=dtype)
            name = 'embedding_' + str(dtype).split('.')[-1] + '_' + '_'.join(map(str, shape))
            if not check(name, model, indices):
                return False
        # Keep the functional embedding form as well as the optlevel=2 module.
        model = torch.nn.Embedding(10, 4).eval()
        torch.manual_seed(0)
        indices = torch.randint(10, (1, 3), dtype=dtype)
        if not check('functional_embedding_' + str(dtype).split('.')[-1], model, indices, options=('optlevel=0',)):
            return False
        model = ConstantIndices(dtype).eval()
        torch.manual_seed(0)
        if not check('constant_indices_' + str(dtype).split('.')[-1], model, torch.rand(1, 3, 4)):
            return False

    return True


if __name__ == '__main__':
    exit(0 if test() else 1)
