# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import subprocess

import torch
import torch.nn.functional as F

from caffe_utils import blob, compare, convert, input_layer, layer, pnnx, save_caffe

def test():
    torch.manual_seed(0)
    x = torch.rand(1, 4, 7, 8)
    proto = input_layer(x.shape)
    a = []

    weights = ''
    for axis in (1, 2, -1):
        y = x.flatten(axis)
        for transpose in (False, True):
            name = 'linear%d_%d' % (axis, transpose)
            w = torch.rand(5, y.shape[-1]) - .5
            b = torch.rand(5) - .5 if axis == 1 else None
            params = 'inner_product_param { num_output: 5 axis: %d transpose: %s %s }' % (
                axis, str(transpose).lower(), '' if b is not None else 'bias_term: false')
            proto += layer(name, 'InnerProduct', ['data'], [name], params)
            weights += layer(name, 'InnerProduct', [], [], blob(w.t() if transpose else w) + (blob(b) if b is not None else ''))
            a.append(F.linear(y, w, b))

    save_caffe("test_caffe_dense_ops", proto, weights)
    subprocess.run([pnnx, "test_caffe_dense_ops.prototxt", "fp16=0"], check=True)

    import test_caffe_dense_ops_pnnx
    b = test_caffe_dense_ops_pnnx.test_inference()

    import test_caffe_dense_ops_ncnn
    c = test_caffe_dense_ops_ncnn.test_inference()

    if len(a) != len(b) or len(a) != len(c):
        return False
    for a0, b0, c0 in zip(a, b, c):
        if not compare(a0, b0):
            return False
        # ncnn InnerProduct may store weights in fp16 even for an fp32 model
        if a0.shape != c0.shape or not torch.allclose(a0, c0, 1e-3, 1e-3):
            return False

    convert("test_caffe_dense_ops", "test_caffe_dense_ops_fp16", fp16=1)
    import test_caffe_dense_ops_fp16_ncnn
    c = test_caffe_dense_ops_fp16_ncnn.test_inference()
    if len(a) != len(c):
        return False
    for a0, c0 in zip(a, c):
        if not compare(a0, c0, 1):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
