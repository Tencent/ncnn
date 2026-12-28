# SPDX-License-Identifier: BSD-3-Clause

import importlib
import subprocess
import torch
from packaging import version


class Model(torch.nn.Module):
    def __init__(self, dim, trim, keep_tail):
        super().__init__()
        self.dim = dim
        self.trim = trim
        self.keep_tail = keep_tail

    def forward(self, x, y):
        end = x.shape[1] - self.trim
        a, tail = torch.tensor_split(x, [end], dim=self.dim)
        b, _ = torch.tensor_split(y, [end], dim=self.dim)
        if self.keep_tail:
            return a + b, tail
        return a + b


def check(tag, dim=1, trim=0, keep_tail=False):
    torch.manual_seed(0)
    args = torch.rand(1, 7, 16), torch.rand(1, 7, 16)
    model = Model(dim, trim, keep_tail).eval()
    stem = 'test_tensor_split_empty_tail_' + tag
    torch.jit.trace(model, args).save(stem + '.pt')
    subprocess.run(['../../src/pnnx', stem + '.pt', 'inputshape=[1,7,16],[1,7,16]', 'fp16=0'], check=True)

    with open(stem + '.pnnx.param') as f:
        splits = [line for line in f if line.startswith(('aten::tensor_split ', 'torch.tensor_split '))]
    if trim or keep_tail:
        # Only the IR is checked here. ncnn need not support empty outputs.
        assert splits
        return
    assert not splits
    actual = importlib.import_module(stem + '_ncnn').test_inference()
    expected = model(*args)
    assert actual.shape == expected.shape
    assert torch.allclose(actual, expected, rtol=1e-3, atol=1e-3)


if __name__ == '__main__' and version.parse('1.8') <= version.parse(torch.__version__) < version.parse('2.16'):
    check('full')
    check('negative_axis', dim=-2)
    check('partial', trim=1)
    check('live', keep_tail=True)
