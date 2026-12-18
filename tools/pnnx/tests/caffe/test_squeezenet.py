# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import os
from pathlib import Path
import shutil

import torch

from common import inference, ncnn_inference

def test():
    source = Path(os.environ["CAFFE_TEST_MODEL_DIR"])
    torch.set_num_threads(1)
    # use the same BGR mean subtraction as examples/squeezenet.cpp
    torch.manual_seed(0)
    x = torch.randint(0, 256, (1, 3, 227, 227)).float()
    x -= torch.tensor([104., 117., 123.]).reshape(1, 3, 1, 1)
    reference = ncnn_inference(source / 'squeezenet_v1.1.param', source / 'squeezenet_v1.1.bin', [x], [0])[0]
    assert reference.shape == (1000,), reference.shape
    for fp16 in (0, 1):
        prefix = 'squeezenet_fp%d' % (16 if fp16 else 32)
        for suffix in ('.prototxt', '.caffemodel'):
            shutil.copyfile(source / ('squeezenet_v1.1' + suffix), prefix + suffix)
        if os.system("../../src/pnnx %s.prototxt fp16=%d" % (prefix, fp16)) != 0:
            return False
        b, c = inference(prefix, [x])
        pytorch, actual = b[0], c[0]
        # the example flattens the singleton spatial dimensions after global pooling
        assert actual.shape == (1000, 1, 1), actual.shape
        actual = actual[:, 0, 0]
        assert isinstance(pytorch, torch.Tensor)
        assert pytorch.shape == (1, 1000, 1, 1), pytorch.shape
        pytorch = pytorch[0, :, 0, 0]
        rtol, atol = (1e-2, 1e-3) if fp16 else (1e-4, 1e-5)
        if not torch.allclose(pytorch, reference, 1e-4, 1e-5):
            return False
        if not torch.allclose(actual, reference, rtol, atol) or not torch.allclose(actual, pytorch, rtol, atol):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
