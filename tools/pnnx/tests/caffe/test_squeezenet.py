# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import os
from pathlib import Path
import shutil

import torch

from caffe_utils import compare, convert, inference, ncnn_inference

def test():
    source = Path(os.environ["CAFFE_TEST_MODEL_DIR"])
    for suffix in ('prototxt', 'caffemodel'):
        name = 'squeezenet_v1.1.' + suffix
        shutil.copyfile(source / name, name)
    torch.set_num_threads(1)
    # use the same BGR mean subtraction as examples/squeezenet.cpp
    torch.manual_seed(0)
    x = torch.randint(0, 256, (1, 3, 227, 227)).float()
    x -= torch.tensor([104., 117., 123.]).reshape(1, 3, 1, 1)
    reference = ncnn_inference(source / 'squeezenet_v1.1.param', source / 'squeezenet_v1.1.bin', [x], [0])[0]
    assert reference.shape == (1000,), reference.shape
    for fp16 in (0, 1):
        prefix = 'squeezenet_fp%d' % (16 if fp16 else 32)
        convert('squeezenet_v1.1', prefix, fp16)
        b, c = inference(prefix, x)
        pytorch, actual = b[0], c[0]
        # the example flattens the singleton spatial dimensions after global pooling
        assert actual.shape == (1000, 1, 1), actual.shape
        actual = actual[:, 0, 0]
        assert isinstance(pytorch, torch.Tensor)
        assert pytorch.shape == (1, 1000, 1, 1), pytorch.shape
        pytorch = pytorch[0, :, 0, 0]
        if not compare(actual, reference, fp16) or not compare(pytorch, reference):
            return False
        if not compare(actual, pytorch, fp16):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
