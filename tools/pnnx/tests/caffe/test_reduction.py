# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import subprocess

import numpy as np
import torch
import torch.nn.functional as F

from common import input_layer, inputs, layer, pnnx, save_caffe

def reference(x, operation, axis, coeff):
    # caffe reduces every dimension from axis onward, then applies coeff
    # numpy is independent of the generated Torch and native reduction graphs
    value = x.numpy()
    axis = axis if axis >= 0 else value.ndim + axis
    axes = tuple(range(axis, value.ndim))
    if operation == 'ASUM':
        value = np.abs(value)
    elif operation == 'SUMSQ':
        value = np.square(value)
    if operation == 'MEAN':
        value = np.mean(value, axis=axes)
    else:
        value = np.sum(value, axis=axes)
    return torch.from_numpy(np.asarray(value * np.float32(coeff)))

def test():
    torch.manual_seed(0)
    data = torch.rand(1, 3, 4, 5)
    x = data * 2 - 1
    y = torch.rand(7) * 2 - 1
    proto = inputs([x.shape, y.shape])
    proto += layer('signed', 'Power', ['data0'], ['x'], 'power_param { scale: 2 shift: -1 }')
    proto += layer('vector', 'Power', ['data1'], ['y'], 'power_param { scale: 2 shift: -1 }')
    proto += layer('default', 'Reduction', ['x'], ['default'])
    a = [x.sum()]

    for operation in ('SUM', 'ASUM', 'SUMSQ', 'MEAN'):
        for axis in (0, 1, 2, -1):
            for coeff in (1., -.25):
                name = operation + str(len(a))
                params = 'reduction_param { operation: %s axis: %d coeff: %s }' % (operation, axis, coeff)
                proto += layer(name, 'Reduction', ['x'], [name], params)
                a.append(reference(x, operation, axis, coeff))
        name = operation + '_vector'
        params = 'reduction_param { operation: %s axis: -1 coeff: 0.5 }' % operation
        proto += layer(name, 'Reduction', ['y'], [name], params)
        a.append(reference(y, operation, -1, .5))

    # a scalar has a known rank even when its shape is empty
    scalar_ops = [
        ('ReLU', '', torch.relu),
        ('Sigmoid', '', torch.sigmoid),
        ('TanH', '', torch.tanh),
        ('AbsVal', '', torch.abs),
        ('ELU', '', F.elu),
        ('ReLU6', '', F.relu6),
        ('Power', 'power_param { power: 2 scale: 0.5 shift: 1 }', lambda v: (v * .5 + 1) ** 2),
        ('Power', 'power_param { power: 0.5 scale: 0.5 shift: 1 }', lambda v: (v * .5 + 1).sqrt()),
        ('Exp', '', torch.exp),
        ('Log', 'log_param { shift: 1 }', lambda v: (v + 1).log()),
        ('BNLL', '', F.softplus),
        ('Threshold', 'threshold_param { threshold: 0 }', lambda v: (v > 0).float()),
        ('Dropout', '', lambda v: v),
    ]
    for i, coeff in enumerate((-.01, .01)):
        reduced = 'reduced%d' % i
        proto += layer(reduced, 'Reduction', ['data0'], [reduced], 'reduction_param { coeff: %s }' % coeff)
        value = data.sum() * coeff
        for j, (kind, params, fn) in enumerate(scalar_ops):
            name = 'scalar%d_%d' % (i, j)
            proto += layer(name, kind, [reduced], [name], params)
            a.append(fn(value))

    proto += layer('sum', 'Reduction', ['x'], ['sum'])
    proto += layer('relu', 'ReLU', ['sum'], ['positive'])
    proto += layer('split', 'Split', ['positive'], ['a', 'b'])
    proto += layer('dropout', 'Dropout', ['a'], ['c'])
    proto += layer('add', 'Eltwise', ['b', 'c'], ['out'])
    a.append(x.sum().relu() * 2)

    save_caffe("test_caffe_reduction", proto)
    subprocess.run([pnnx, "test_caffe_reduction.prototxt", "fp16=0"], check=True)

    import test_caffe_reduction_pnnx
    b = test_caffe_reduction_pnnx.test_inference()

    import test_caffe_reduction_ncnn
    c = test_caffe_reduction_ncnn.test_inference()

    if len(a) != len(b) or len(a) != len(c):
        return False
    for a0, b0, c0 in zip(a, b, c):
        if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-5):
            return False
        # ncnn stores a scalar in a one-element mat and may restore a batch axis
        if a0.ndim <= 1 and c0.shape in ((1,), (1, 1)):
            c0 = c0.reshape_as(a0)
        if a0.shape != c0.shape or not torch.allclose(a0, c0, 1e-4, 1e-5):
            return False

    for name, shape, params in [
        ('invalid_axis', (1, 3, 4, 5), 'reduction_param { axis: 4 }'),
        ('unsupported_batch', (2, 3, 4, 5), 'reduction_param { axis: 0 }')]:
        proto = input_layer(shape) + layer('reduce', 'Reduction', ['data'], ['out'], params)
        save_caffe(name, proto)
        result = subprocess.run([pnnx, name + '.prototxt'], capture_output=True, text=True)
        assert result.returncode != 0 and 'Reduction' in result.stderr, result.stderr
    for index, (kind, params, _) in enumerate(scalar_ops):
        name = 'unknown_shape_%s_%d' % (kind, index)
        proto = 'input: "data"\n' + layer('pointwise', kind, ['data'], ['out'], params)
        save_caffe(name, proto)
        result = subprocess.run([pnnx, name + '.prototxt'], capture_output=True, text=True)
        assert result.returncode != 0 and 'input shape is unknown' in result.stderr, result.stderr
    unknown_split = 'input: "data"\n' + layer('split', 'Split', ['data'], ['a', 'b'])
    unknown_split += layer('relu', 'ReLU', ['a'], ['out'])
    unknown_eltwise = 'input: "unknown"\n' + input_layer(x.shape)
    unknown_eltwise += layer('reduce', 'Reduction', ['data'], ['reduced'])
    unknown_eltwise += layer('sum', 'Eltwise', ['reduced', 'unknown'], ['out'])
    for name, proto in [('unknown_shape_split', unknown_split), ('unknown_shape_eltwise', unknown_eltwise),
                        ('unknown_input', 'input: "data"'), ('unknown_layer', layer('in', 'Input', [], ['data']))]:
        save_caffe(name, proto)
        result = subprocess.run([pnnx, name + '.prototxt'], capture_output=True, text=True)
        assert result.returncode != 0 and 'shape is unknown' in result.stderr, result.stderr

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
