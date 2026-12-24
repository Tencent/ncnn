# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import importlib
import os
from pathlib import Path

import ncnn
import numpy as np
import torch

from common import input_layer, ncnn_inference, save_caffe

def reference(x, top_k, values, axis):
    # caffe breaks ties by preferring the larger index
    # without an axis out_max_val adds a value row after the indices
    # https://github.com/BVLC/caffe/blob/master/src/caffe/layers/argmax_layer.cpp
    data = x.numpy()
    if axis is None:
        rows = data.reshape(data.shape[0], -1)
    else:
        axis %= data.ndim
        moved = np.moveaxis(data, axis, -1)
        rows = moved.reshape(-1, moved.shape[-1])
    indices, maxima = [], []
    for row in rows:
        pairs = sorted(((float(value), index) for index, value in enumerate(row)), reverse=True)[:top_k]
        maxima.append([pair[0] for pair in pairs])
        indices.append([pair[1] for pair in pairs])
    indices = np.asarray(indices, dtype=np.float32)
    maxima = np.asarray(maxima, dtype=np.float32)
    if axis is None:
        shape = [1] * max(3, data.ndim)
        shape[0], shape[1], shape[2] = data.shape[0], 2 if values else 1, top_k
        result = np.stack((indices, maxima), axis=1) if values else indices
        return torch.from_numpy(result.reshape(shape))
    result = maxima if values else indices
    result = result.reshape(*moved.shape[:-1], top_k)
    return torch.from_numpy(np.moveaxis(result, -1, axis).copy())

def test_unbatched():
    proto = """
input: "data" input_shape { dim: 4 }
layer { name: "reshape" type: "Reshape" bottom: "data" top: "x" reshape_param { shape { dim: 1 dim: 4 } } }
layer { name: "argmax" type: "ArgMax" bottom: "x" top: "out" argmax_param { top_k: 2 } }
"""
    torch.manual_seed(0)
    a = reference(torch.rand(1, 4), 2, False, None)

    save_caffe("test_caffe_argmax_unbatched", proto)
    if os.system("../../src/pnnx test_caffe_argmax_unbatched.prototxt fp16=0") != 0:
        return False

    import test_caffe_argmax_unbatched_pnnx
    b = test_caffe_argmax_unbatched_pnnx.test_inference()
    if not torch.equal(a, b):
        return False

    if ncnn.create_layer('ArgMax') is None:
        # the final reshape must retain all three dimensions
        layers = Path("test_caffe_argmax_unbatched.ncnn.param").read_text().splitlines()
        return layers[-1].startswith('Reshape ') and {'0=2', '1=1', '2=1'}.issubset(layers[-1].split())

    import test_caffe_argmax_unbatched_ncnn
    c = test_caffe_argmax_unbatched_ncnn.test_inference()
    return torch.equal(a, c)

def test():
    torch.set_num_threads(1)
    x = torch.tensor([-2., 4., 1., 4., 0., -1., 2., 4., 3., 1., 4., -2., 3., 4., 1., 0., 2., 4., -3., 2., 4., 0., -1., 4.]).reshape(1, 3, 2, 4)
    negative = torch.tensor([-4., -1., -2., -3., -1., -5., -8., -1., -6., -7., -2., -1.]).reshape(1, 3, 1, 4)
    vector = torch.tensor([2., -1., 2., 1., 2., 0., -3., 2.]).reshape(1, 8, 1, 1)
    has_argmax = ncnn.create_layer('ArgMax') is not None
    skipped = 0
    for name, value, top_k, values, axis in [
        ("default", x, 1, False, None),
        ("pairs", x, 3, True, None),
        ("flat", x, x.numel(), False, None),
        ("negative_indices", negative, 1, False, None),
        ("negative_pairs", negative, 3, True, None),
        ("batch", x, 1, True, 0),
        ("channel", x, 1, True, 1),
        ("height", x, 1, True, 2),
        ("width", x, 1, True, -1),
        ("vector", vector, 1, False, 1),
        ("vector_indices", vector, 2, False, 1),
        ("vector_values", vector, 2, True, 1),
        ("vector_all", vector, 8, True, 1),
    ]:
        params = ""
        if name != "default":
            params = 'argmax_param { top_k: %d out_max_val: %s %s }' % (
                top_k, str(values).lower(), '' if axis is None else 'axis: %d' % axis)
        proto = input_layer(value.shape) + 'layer { name: "argmax" type: "ArgMax" bottom: "data" top: "out" %s }' % params
        name = "test_caffe_argmax_" + name
        save_caffe(name, proto)
        ref = reference(value, top_k, values, axis)
        if os.system("../../src/pnnx %s.prototxt fp16=0" % name) != 0:
            return False
        module = importlib.import_module(name + '_pnnx')
        with torch.no_grad():
            pytorch = module.Model().eval()(value)
        assert pytorch.dtype == torch.float32
        if pytorch.shape != ref.shape or not torch.allclose(pytorch, ref, 1e-4, 1e-5):
            return False
        if not values:
            assert torch.equal(pytorch, ref)
        elif axis is None:
            assert torch.equal(pytorch[:, 0], ref[:, 0])

        # axis top-1 values use reduction or identity in a default ncnn build
        needs_argmax = not (axis is not None and values and top_k == 1)
        layers = Path(name + '.ncnn.param').read_text().splitlines()[2:]
        assert any(line.startswith('ArgMax ') for line in layers) == needs_argmax, name
        if needs_argmax and not has_argmax:
            skipped += 1
            continue

        native = ncnn_inference(name + '.ncnn.param', name + '.ncnn.bin', [value], [0])[0]
        assert native.dtype == torch.float32
        if native.shape != ref[0].shape or not torch.allclose(native, ref[0], 1e-4, 1e-5):
            return False
        if not values:
            assert torch.equal(native, ref[0])
        elif axis is None:
            assert torch.equal(native[0], ref[0, 0])

    if skipped:
        print('skipped %d native inference checks because ncnn was built without ArgMax' % skipped)

    return test_unbatched()

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
