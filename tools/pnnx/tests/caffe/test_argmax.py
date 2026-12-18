# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import importlib
from pathlib import Path
import subprocess

import ncnn
import numpy as np
import torch

from common import input_layer, layer, ncnn_inference, pnnx, save_caffe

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

def test():
    torch.set_num_threads(1)
    x = torch.tensor([-2., 4., 1., 4., 0., -1., 2., 4., 3., 1., 4., -2., 3., 4., 1., 0., 2., 4., -3., 2., 4., 0., -1., 4.]).reshape(1, 3, 2, 4)
    cases = [('default', x, 1, False, None, '')]
    for top_k in (1, 3, x.numel()):
        for values in (False, True):
            cases.append(('flat_k%d_values%d' % (top_k, values), x, top_k, values, None, None))
    # aligned flattened lengths exclude allocation padding in the unchanged
    # native ArgMax. Unaligned lengths are checked as conversion diagnostics
    negative = torch.tensor([-4., -1., -2., -3., -1., -5., -8., -1., -6., -7., -2., -1.]).reshape(1, 3, 1, 4)
    cases.append(('negative_indices', negative, 1, False, None, None))
    cases.append(('negative_pairs', negative, 3, True, None, None))
    for i, axis in enumerate((0, 1, 2, -1)):
        cases.append(('axis_values%d' % i, x, 1, True, axis, None))
    vector = torch.tensor([2., -1., 2., 1., 2., 0., -3., 2.]).reshape(1, 8, 1, 1)
    for top_k in (1, 2, 8):
        for values in (False, True):
            cases.append(('vector_k%d_values%d' % (top_k, values), vector, top_k, values, 1, None))
    has_argmax = ncnn.create_layer('ArgMax') is not None
    skipped = 0
    for name, value, top_k, values, axis, params in cases:
        if params is None:
            params = 'argmax_param { top_k: %d out_max_val: %s %s }' % (
                top_k, str(values).lower(), '' if axis is None else 'axis: %d' % axis)
        proto = input_layer(value.shape) + layer('argmax', 'ArgMax', ['data'], ['out'], params)
        save_caffe(name, proto)
        ref = reference(value, top_k, values, axis)
        subprocess.run([pnnx, name + '.prototxt', 'fp16=0'], check=True)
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

    for name, shape, params in [
        ('unaligned_flat', (1, 3, 2, 3), 'argmax_param { top_k: 18 }'),
        ('unaligned_negative', (1, 3, 1, 3), 'argmax_param { top_k: 1 }'),
        ('unaligned_axis', (1, 6, 1, 1), 'argmax_param { axis: 1 top_k: 2 out_max_val: true }'),
        ('invalid_topk', (1, 3, 2, 3), 'argmax_param { top_k: 0 }'),
        ('axis_indices_multiple_slices', (1, 3, 2, 3), 'argmax_param { axis: 1 }'),
        ('axis_topk_multiple_slices', (1, 3, 2, 3), 'argmax_param { axis: 1 top_k: 2 out_max_val: true }'),
        ('batch_two', (2, 3, 2, 3), '')]:
        proto = input_layer(shape) + layer('argmax', 'ArgMax', ['data'], ['out'], params)
        save_caffe(name, proto)
        result = subprocess.run([pnnx, name + '.prototxt'], capture_output=True, text=True)
        assert result.returncode != 0 and 'ArgMax' in result.stderr, result.stderr
        if name.startswith('unaligned'):
            assert 'allocation padding' in result.stderr and 'argmax' in result.stderr, result.stderr

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
