# SPDX-License-Identifier: BSD-3-Clause

import importlib
import subprocess
import torch
from packaging import version


class Model(torch.nn.Module):
    def __init__(self, bias):
        super().__init__()
        self.embedding = torch.nn.Embedding(32, 16)
        self.head = torch.nn.Linear(16, 32, bias=bias)
        self.head.weight = self.embedding.weight

    def forward(self, ids):
        x = self.embedding(ids)
        return self.head(x[:, -1:])


def check(bias):
    torch.manual_seed(123)
    model = Model(bias).eval()
    torch.manual_seed(0)
    ids = torch.randint(10, (1, 7), dtype=torch.int)
    expected = model(ids)
    stem = 'test_nn_Linear_tied_weight_%d' % bias
    torch.jit.trace(model, ids).save(stem + '.pt')
    subprocess.run(['../../src/pnnx', stem + '.pt', 'inputshape=[1,7]i32', 'fp16=0'], check=True)

    with open(stem + '.pnnx.param') as f:
        linear = [line.split() for line in f if line.startswith('nn.Linear ')]
    assert len(linear) == 1 and linear[0][2] == '1'
    actual = importlib.import_module(stem + '_ncnn').test_inference()
    assert actual.shape == expected.shape
    assert torch.allclose(actual, expected, rtol=3e-3, atol=3e-3)


if __name__ == '__main__' and version.parse(torch.__version__) < version.parse('2.16'):
    check(False)
    check(True)
