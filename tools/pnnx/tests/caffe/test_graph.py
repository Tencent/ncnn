# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import subprocess

import torch
import torch.nn.functional as F

from common import blob, encode_weights, inference, input_layer, inputs, layer, pnnx, save_caffe

def test_branches():
    x = torch.randn(1, 4, 3, 2)
    proto = input_layer(x.shape)
    proto += layer('split', 'Split', ['data'], ['left', 'right'])
    proto += layer('abs', 'AbsVal', ['left'], ['abs'])
    proto += layer('power', 'Power', ['right'], ['power'], 'power_param { power: 2 shift: 1 }')
    proto += layer('log', 'Log', ['abs'], ['log'], 'log_param { base: 2 shift: 1 }')
    proto += layer('cat', 'Concat', ['log', 'power'], ['cat'])
    proto += layer('slice', 'Slice', ['cat'], ['a', 'b'])
    proto += layer('drop', 'Dropout', ['a'], ['a'])
    proto += layer('cat_one', 'Concat', ['b'], ['out'])
    proto += layer('slice_one', 'Slice', ['out'], ['out2'])
    save_caffe('graph', proto)
    subprocess.run([pnnx, 'graph.prototxt', 'fp16=0'], check=True)
    outputs, native = inference('graph', [x])
    if len(native) != 2 or len(outputs) != 2:
        return False
    refs = [(x.abs() + 1).log2(), (x + 1).square()]
    for a0, b0, c0 in zip(refs, outputs, native):
        if a0.shape != b0.shape or a0[0].shape != c0.shape:
            return False
        if not torch.allclose(a0, b0, 1e-4, 1e-5) or not torch.allclose(a0[0], c0, 1e-4, 1e-5):
            return False

    return True

def test_split_outputs():
    x = torch.randn(1, 3, 4, 5)
    proto = input_layer(x.shape) + layer('relu', 'ReLU', ['data'], ['y'])
    proto += layer('split', 'Split', ['y'], ['a', 'b'])
    save_caffe('split', proto)
    subprocess.run([pnnx, 'split.prototxt', 'fp16=0'], check=True)
    outputs, native = inference('split', [x])
    if len(outputs) != 2 or len(native) != 2:
        return False
    y = x.relu()
    for a, b in zip(outputs, native):
        if a.shape != y.shape or b.shape != y[0].shape:
            return False
        if not torch.allclose(a, y, 1e-4, 1e-5) or not torch.allclose(b, y[0], 1e-4, 1e-5):
            return False

    proto = input_layer(x.shape) + layer('split', 'Split', ['data'], ['a', 'b'])
    proto += layer('relu', 'ReLU', ['b'], ['y'])
    save_caffe('shared_input', proto)
    subprocess.run([pnnx, 'shared_input.prototxt', 'fp16=0'], check=True)
    outputs, native = inference('shared_input', [x], output_batch_axes=[0, 0])
    for result in (outputs, native):
        if result[0].shape != x.shape or result[1].shape != y.shape:
            return False
        if not torch.allclose(result[0], x, 1e-4, 1e-5) or not torch.allclose(result[1], y, 1e-4, 1e-5):
            return False

    return True

def test_shared_scale():
    x = torch.rand(1, 1, 2, 3)
    w = torch.rand(2, 3)
    scale = layer('scale', 'Scale', ['data0', 'data1'], ['out'], 'scale_param { axis: 2 }')
    softmax = layer('softmax', 'Softmax', ['data1'], ['prob'], 'softmax_param { axis: 0 }')
    for i, branches in enumerate((softmax + scale, scale + softmax)):
        # equal-sized modules written in the same second can reuse stale bytecode
        prefix = 'shared%d' % i
        save_caffe(prefix, inputs([x.shape, w.shape]) + branches)
        subprocess.run([pnnx, prefix + '.prototxt', 'fp16=0'], check=True)
        outputs, native = inference(prefix, [x, w], [0, 233])
        if len(outputs) != 2 or len(native) != 2:
            return False
        prob = w.softmax(0)
        if outputs[i].shape != prob.shape or native[i].shape != prob.shape:
            return False
        if not torch.allclose(outputs[i], prob, 1e-4, 1e-5) or not torch.allclose(native[i], prob, 1e-4, 1e-5):
            return False
        ref = x * w
        if outputs[1 - i].shape != ref.shape or native[1 - i].shape != ref[0].shape:
            return False
        if not torch.allclose(outputs[1 - i], ref, 1e-4, 1e-5) or not torch.allclose(native[1 - i], ref[0], 1e-4, 1e-5):
            return False

    return True

def test_image_scale():
    x = torch.rand(2, 3, 2, 2, 3)
    w = torch.rand(3, 2, 2, 3)
    weights = layer('conv', 'Convolution', [], [], blob(torch.eye(2).reshape(2, 2, 1, 1)))
    encoded = encode_weights(weights)
    ref = x * w
    for split in (False, True):
        proto = inputs([x.shape, w.shape])
        if split:
            proto += layer('split', 'Split', ['data1'], ['image', 'weight'])
        conv = layer('conv', 'Convolution', ['image' if split else 'data1'], ['conv'],
                     'convolution_param { num_output: 2 kernel_size: 1 bias_term: false }')
        scale = layer('scale', 'Scale', ['data0', 'weight' if split else 'data1'], ['out'])
        for i, branches in enumerate((conv + scale, scale + conv)):
            name = 'image_scale_%d_%d' % (split, i)
            save_caffe(name, proto + branches, encoded)
            subprocess.run([pnnx, name + '.prototxt', 'fp16=0'], check=True)
            outputs, native = inference(name, [x, w], output_batch_axes=[0, 0])
            for result in (outputs, native):
                if result[i].shape != w.shape or result[1 - i].shape != ref.shape:
                    return False
                if not torch.allclose(result[i], w, 1e-4, 1e-5) or not torch.allclose(result[1 - i], ref, 1e-4, 1e-5):
                    return False

    return True

def test_computed_scale():
    x = torch.rand(4, 1, 2, 3)
    w = torch.randn(1, 2, 3)
    proto = inputs([x.shape, w.shape])
    proto += layer('sigmoid', 'Sigmoid', ['data1'], ['weight'])
    proto += layer('scale', 'Scale', ['data0', 'weight'], ['out'])
    save_caffe('gate', proto)
    subprocess.run([pnnx, 'gate.prototxt', 'fp16=0'], check=True)
    outputs, native = inference('gate', [x, w], output_batch_axes=[0])
    ref = x * w.sigmoid()
    if outputs[0].shape != ref.shape or native[0].shape != ref.shape:
        return False
    if not torch.allclose(outputs[0], ref, 1e-4, 1e-5) or not torch.allclose(native[0], ref, 1e-4, 1e-5):
        return False

    return True

def test_batch_conflicts():
    proto = inputs([(1, 1, 2, 3), (2, 3)])
    scale = layer('scale', 'Scale', ['data0', 'data1'], ['out'], 'scale_param { axis: 2 }')
    other = layer('other', 'Input', [], ['other'], 'input_param { shape { dim: 2 dim: 3 } }')
    eltwise = layer('sum', 'Eltwise', ['data1', 'other'], ['sum'])
    for branches in (eltwise + scale, scale + eltwise):
        save_caffe('conflict', proto + other + branches)
        result = subprocess.run([pnnx, 'conflict.prototxt'], capture_output=True, text=True)
        assert result.returncode != 0 and 'different batch axis' in result.stderr, result.stderr

    return True

def test_identity():
    proto = input_layer((1, 3, 4, 5)) + layer('drop', 'Dropout', ['data'], ['out'])
    save_caffe('identity', proto)
    subprocess.run([pnnx, 'identity.prototxt', 'fp16=0'], check=True)

    import identity_pnnx
    b = identity_pnnx.test_inference()

    import identity_ncnn
    c = identity_ncnn.test_inference()
    return b.shape == c.shape and torch.allclose(b, c, 1e-4, 1e-5)

def test_linear_batchnorm():
    for shape, features in [((1, 4), 5), ((1, 3, 4), 5), ((1, 3, 4), 3)]:
        x = torch.randn(shape)
        weight = torch.randn(features, 4)
        bias = torch.randn(features)
        channels = features if x.ndim == 2 else shape[1]
        mean = torch.randn(channels)
        var = torch.rand(channels) + .5
        reference = F.batch_norm(F.linear(x, weight, bias), mean, var)
        name = 'linear_bn_%d_%d' % (x.ndim, features)
        proto = input_layer(shape)
        proto += layer('fc', 'InnerProduct', ['data'], ['fc'],
                       'inner_product_param { num_output: %d axis: -1 }' % features)
        proto += layer('bn', 'BatchNorm', ['fc'], ['out'])
        weights = layer('fc', 'InnerProduct', [], [], blob(weight) + blob(bias))
        weights += layer('bn', 'BatchNorm', [], [], blob(mean) + blob(var) + blob(torch.ones(1)))
        save_caffe(name, proto, weights)
        subprocess.run([pnnx, name + '.prototxt', 'fp16=0'], check=True)
        outputs, native = inference(name, [x])
        if outputs[0].shape != reference.shape or native[0].shape != reference[0].shape:
            return False
        if not torch.allclose(outputs[0], reference, 1e-4, 1e-5) or not torch.allclose(native[0], reference[0], 1e-4, 1e-5):
            return False

    return True

def test_weight_layout():
    proto = input_layer((1, 2, 3, 3)) + layer('conv', 'Convolution', ['data'], ['out'],
        'convolution_param { num_output: 4 kernel_size: 1 bias_term: false }')
    weights = layer('conv', 'Convolution', [], [], blob(torch.ones(2, 4, 1, 1)))
    save_caffe('layout', proto, weights)
    result = subprocess.run([pnnx, 'layout.prototxt'], capture_output=True, text=True)
    assert result.returncode != 0 and 'weight shape' in result.stderr, result.stderr

    return True

def test_unsupported_layouts():
    for shape, kind, params, diagnostic in [
        ((1, 4, 4, 4), 'Reorg', 'reorg_param { stride: 2 reverse: true }', 'reverse Reorg'),
        ((1, 536870912, 2, 2), 'Reorg', 'reorg_param { stride: 2 }', 'channel count'),
        ((1, 1, 4, 4), 'Pooling', 'pooling_param { pool: AVE kernel_size: 2 stride: 4 }', 'empty window'),
        ((1, 1, 4, 4), 'Pooling', 'pooling_param { pool: AVE kernel_size: 2 stride: 5 }', 'empty window'),
        ((1, 3, 4), 'LRN', '', 'rank=4'),
        ((1, 2, 3, 4, 5, 6), 'Permute', 'permute_param { order: 0 order: 2 }', 'four non-batch'),
    ]:
        proto = input_layer(shape) + layer('invalid', kind, ['data'], ['out'], params)
        save_caffe('invalid', proto)
        result = subprocess.run([pnnx, 'invalid.prototxt'], capture_output=True, text=True)
        assert result.returncode != 0 and diagnostic in result.stderr, result.stderr

    return True

def test():
    torch.manual_seed(0)
    return (test_branches() and test_identity() and test_split_outputs()
            and test_shared_scale() and test_image_scale() and test_computed_scale()
            and test_batch_conflicts() and test_linear_batchnorm()
            and test_weight_layout() and test_unsupported_layouts())

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
