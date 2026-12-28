# SPDX-License-Identifier: BSD-3-Clause

import ncnn
import subprocess
import torch
import torch.nn.functional as F
from packaging import version


class Chunk(torch.nn.Module):
    def __init__(self, save, variant):
        super().__init__()
        self.save = save
        self.variant = variant

    def normalize(self, x):
        eps = 1e-4 if self.variant == 'eps' else 1e-6
        return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)

    def forward(self, q, k, v, decay, beta, state=None):
        n = q.shape[1]
        size = 8
        pad = (size - n % size) % size
        q, k, v, decay, beta = [x.transpose(1, 2) for x in (q, k, v, decay, beta)]
        q = self.normalize(q)
        k = self.normalize(k)
        q = q * (0.5 if self.variant == 'scale' else q.shape[-1] ** -0.5)
        q, k, v = [F.pad(x, (0, 0, 0, pad)) for x in (q, k, v)]
        decay, beta = [F.pad(x, (0, pad)) for x in (decay, beta)]
        kb = k * beta.unsqueeze(-1)
        vb = v * beta.unsqueeze(-1)
        q, k, kb, vb = [x.reshape(1, 2, -1, size, x.shape[-1]) for x in (q, k, kb, vb)]
        g = decay.reshape(1, 2, -1, size).cumsum(3)
        mask = torch.ones(size, size, dtype=torch.bool).triu(0 if self.variant == 'mask' else 1)
        weights = (g.unsqueeze(4) - g.unsqueeze(3)).masked_fill(mask, float('-inf')).exp()
        a = (kb @ k.transpose(-1, -2)) * weights
        attn = (q @ k.transpose(-1, -2)) * weights
        scale = g.exp().unsqueeze(-1)
        u = torch.linalg.solve_triangular(a, vb, upper=self.variant == 'upper', unitriangular=True)
        r = torch.linalg.solve_triangular(a, kb * scale, upper=False, unitriangular=True)
        if state is None:
            state = torch.ones(1, 2, 32, 16) if self.variant == 'init' else torch.zeros(1, 2, 32, 16)
        out = torch.zeros_like(u)
        q = q * scale
        k = k * (g[..., -1:] - g).exp().unsqueeze(-1)
        end = g[..., -1].exp()[..., None, None]
        for i in range((n + pad) // size):
            residual = u[:, :, i] - r[:, :, i] @ state
            j = (n + pad) // size - 1 - i if self.variant == 'order' else i
            out[:, :, i] = q[:, :, j] @ state + attn[:, :, i] @ residual
            state = state * end[:, :, i] + k[:, :, i].transpose(-1, -2) @ residual
        out = out.reshape(1, 2, -1, 16)[:, :, :n].transpose(1, 2)
        return (out, state) if self.save else out


def check(n, cached, save, variant=''):
    torch.manual_seed(0)
    args = [torch.rand(1, n, 2, dim) for dim in (32, 32, 16)]
    args += [-torch.rand(1, n, 2), torch.rand(1, n, 2)]
    if cached:
        args.append(torch.rand(1, 2, 32, 16))
    model = Chunk(save, variant).eval()
    stem = 'test_chunk_gdr_%d_%d_%d_%s' % (n, cached, save, variant)
    torch.jit.trace(model, tuple(args), check_trace=False).save(stem + '.pt')
    shapes = ','.join(str(list(x.shape)).replace(' ', '') for x in args)
    subprocess.run(['../../src/pnnx', stem + '.pt', 'inputshape=' + shapes, 'fp16=0'], check=True)
    with open(stem + '.ncnn.param') as f:
        layers = [line.split() for line in f.readlines()[2:] if line.strip()]
    fused = [l for l in layers if l[0] == 'GatedDeltaRule']
    if variant:
        assert not fused, stem
        return
    assert len(fused) == 1 and int(fused[0][2]) == len(args) and int(fused[0][3]) == 1 + int(save), stem
    assert all(l[0] in ('Input', 'Permute', 'GatedDeltaRule') for l in layers)
    net = ncnn.Net()
    net.opt.use_fp16_storage = False
    net.opt.use_fp16_arithmetic = False
    assert net.load_param(stem + '.ncnn.param') == 0
    assert net.load_model(stem + '.ncnn.bin') == 0
    actual = []
    with net.create_extractor() as ex:
        for i, x in enumerate(args):
            assert ex.input('in%d' % i, ncnn.Mat(x.numpy(), batch_index=0).clone()) == 0
        for i in range(1 + int(save)):
            ret, y = ex.extract('out%d' % i)
            assert ret == 0
            actual.append(torch.from_numpy(y.numpy(batch_index=0)).clone())
    expected = model(*args)
    if not save:
        expected = (expected,)
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        assert a.shape == b.shape and torch.allclose(a, b, rtol=1e-4, atol=1e-5), stem


if __name__ == '__main__' and version.parse('1.11') <= version.parse(torch.__version__) < version.parse('2.16'):
    check(5, False, False)
    check(8, False, True)
    check(13, True, True)
    check(16, True, True)
    check(19, False, True)
    check(13, True, False)
    check(128, False, True)
    for variant in ('scale', 'eps', 'mask', 'upper', 'order', 'init'):
        check(13, False, True, variant)
