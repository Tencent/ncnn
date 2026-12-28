# SPDX-License-Identifier: BSD-3-Clause

import importlib
import subprocess
import torch
from packaging import version


class Model(torch.nn.Module):
    def __init__(self, eps=1e-6, wrong_scale=False, reverse=False, save=True, nonzero=False, late_query=False, dependent=False):
        super().__init__()
        self.eps = eps
        self.wrong_scale = wrong_scale
        self.reverse = reverse
        self.save = save
        self.nonzero = nonzero
        self.late_query = late_query
        self.dependent = dependent

    def normalize(self, x):
        return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + self.eps)

    def forward(self, query, key, value, g, beta, state=None):
        k, v, b, d = [x.transpose(1, 2).contiguous() for x in (key, value, beta, g)]
        k = self.normalize(k)
        if not self.late_query:
            q = self.normalize(query.transpose(1, 2).contiguous())
            q = q / (2.0 if self.wrong_scale else q.shape[-1] ** 0.5)
        if state is None:
            shape = (1, v.shape[1], k.shape[-1], v.shape[-1])
            state = v.new_ones(shape) if self.nonzero else v.new_zeros(shape)
        out = torch.zeros_like(v)
        for t in range(k.shape[2]):
            kt = k[:, :, t]
            vt = v[:, :, t]
            state = state * d[:, :, t].exp()[..., None, None]
            gate = b[:, :, k.shape[2] - 1 - t if self.reverse else t].unsqueeze(-1)
            prediction = (state * kt.unsqueeze(-1)).sum(dim=-2)
            residual = (vt - prediction) * gate
            state = state + kt.unsqueeze(-1) * residual.unsqueeze(-2)
            if self.late_query:
                q = query.transpose(1, 2).contiguous()
                if self.dependent:
                    q = q + state.sum(-1).unsqueeze(2)
                q = self.normalize(q)
                q = q / (q.shape[-1] ** 0.5)
            qt = q[:, :, t]
            out[:, :, t] = (state * qt.unsqueeze(-1)).sum(dim=-2)
        out = out.transpose(1, 2).contiguous()
        return (out, state) if self.save else out


def check(tag, model, length, initial, fuse):
    torch.manual_seed(0)
    args = [torch.rand(1, length, 2, 32) for _ in range(2)]
    args.append(torch.rand(1, length, 2, 16))
    args.extend(torch.rand(1, length, 2) for _ in range(2))
    if initial:
        args.append(torch.rand(1, 2, 32, 16))
    model.eval()
    expected = model(*args)
    stem = 'test_ncnn_gdr_' + tag
    torch.jit.trace(model, tuple(args)).save(stem + '.pt')
    shapes = ','.join(str(list(x.shape)).replace(' ', '') for x in args)
    subprocess.run(['../../src/pnnx', stem + '.pt', 'inputshape=' + shapes, 'fp16=0'], check=True)
    with open(stem + '.ncnn.param') as f:
        layers = [s.split() for s in f.readlines()[2:] if s.strip()]
    gd = [s for s in layers if s[0] == 'GatedDeltaRule']
    if not fuse:
        assert not gd
        return
    assert len(gd) == 1 and int(gd[0][2]) == len(args) and '0=1' in gd[0]
    assert int(gd[0][3]) == (2 if model.save else 1)
    assert all(s[0] in ('Input', 'Permute', 'GatedDeltaRule') for s in layers)
    produced = set()
    for layer in layers:
        n = int(layer[2])
        assert all(x in produced for x in layer[4:4 + n])
        produced.update(layer[4 + n:4 + n + int(layer[3])])
    actual = importlib.import_module(stem + '_ncnn').test_inference()
    if not model.save:
        actual, expected = (actual,), (expected,)
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        assert a.shape == b.shape and torch.allclose(a, b, rtol=3e-3, atol=3e-3)


if __name__ == '__main__' and version.parse(torch.__version__) < version.parse('2.16'):
    check('decode', Model(), 1, True, True)
    check('prefill', Model(), 3, False, True)
    check('cached', Model(), 2, True, True)
    check('output_only', Model(save=False), 2, False, True)
    check('read_cache', Model(save=False), 1, True, True)
    check('epsilon', Model(eps=1e-3), 1, True, False)
    check('scale', Model(wrong_scale=True), 2, True, False)
    check('order', Model(reverse=True), 2, True, False)
    check('constant_state', Model(nonzero=True), 2, False, False)
    check('late_query', Model(late_query=True), 1, True, True)
    check('dependent_query', Model(late_query=True, dependent=True), 1, True, False)
