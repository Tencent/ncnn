# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import os
from pathlib import Path
import shutil
import subprocess

import torch
import torch.nn.functional as F

from test_utils import blob, convert, inference, input_layer, layer, load_module


def test_optimization_levels(pnnx):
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
    Path('graph.prototxt').write_text(proto)
    Path('graph.caffemodel').write_bytes(b'')
    for level in range(3):
        prefix = 'graph%d' % level
        convert(pnnx, 'graph.prototxt', prefix, optlevel=level)
        outputs, native = inference(prefix, x)
        assert len(native) == len(outputs) == 2
        for output, ref in zip(native, outputs):
            torch.testing.assert_close(output, ref[0])
        torch.testing.assert_close(outputs[0], (x.abs() + 1).log2())
        torch.testing.assert_close(outputs[1], (x + 1).square())


def test_identity(pnnx):
    proto = input_layer((1, 3, 4, 5)) + layer('drop', 'Dropout', ['data'], ['out'])
    Path('identity.prototxt').write_text(proto)
    Path('identity.caffemodel').write_bytes(b'')
    convert(pnnx, 'identity.prototxt', 'identity')
    reference = load_module('identity_pnnx').test_inference()
    output = load_module('identity_ncnn').test_inference()
    torch.testing.assert_close(output, reference)


def test_linear_batchnorm(pnnx, protoc, schema):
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
        Path(name + '.prototxt').write_text(proto)
        encoded = subprocess.check_output([protoc, '--proto_path=' + str(schema.parent),
                                           '--encode=caffe.NetParameter', str(schema)], input=weights.encode())
        Path(name + '.caffemodel').write_bytes(encoded)
        for level in range(3):
            prefix = name + '_opt%d' % level
            convert(pnnx, name + '.prototxt', prefix, optlevel=level)
            fused = 'nn.BatchNorm1d' not in Path(prefix + '.pnnx.param').read_text()
            assert fused == (level == 2 and x.ndim == 2)
            outputs, native = inference(prefix, x)
            torch.testing.assert_close(outputs[0], reference)
            torch.testing.assert_close(native[0], reference[0])


def test_argmax_export(pnnx):
    # the ncnn exporter runs at every optimization level
    proto = input_layer((1, 3, 1, 1)) + layer('argmax', 'ArgMax', ['data'], ['out'])
    Path('argmax.prototxt').write_text(proto)
    Path('argmax.caffemodel').write_bytes(b'')
    for level in range(3):
        result = subprocess.run([pnnx, 'argmax.prototxt', 'optlevel=%d' % level], capture_output=True, text=True)
        assert result.returncode != 0 and 'allocation padding' in result.stderr, result.stderr


def test_unsupported_layouts(pnnx):
    for shape, kind, params, diagnostic in [
        ((1, 4, 4, 4), 'Reorg', 'reorg_param { stride: 2 reverse: true }', 'reverse Reorg'),
        ((1, 536870912, 2, 2), 'Reorg', 'reorg_param { stride: 2 }', 'channel count'),
        ((1, 3, 4), 'LRN', '', 'rank=4'),
        ((1, 2, 3, 4, 5, 6), 'Permute', 'permute_param { order: 0 order: 2 }', 'four non-batch'),
    ]:
        proto = input_layer(shape) + layer('invalid', kind, ['data'], ['out'], params)
        Path('invalid.prototxt').write_text(proto)
        Path('invalid.caffemodel').write_bytes(b'')
        result = subprocess.run([pnnx, 'invalid.prototxt'], capture_output=True, text=True)
        assert result.returncode != 0 and diagnostic in result.stderr, result.stderr


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pnnx', required=True)
    parser.add_argument('--protoc', required=True)
    parser.add_argument('--schema', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    pnnx = shutil.which(args.pnnx)
    protoc = shutil.which(args.protoc)
    schema = Path(args.schema).resolve()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    os.chdir(args.output_dir)
    torch.manual_seed(0)
    test_optimization_levels(pnnx)
    test_identity(pnnx)
    test_argmax_export(pnnx)
    test_linear_batchnorm(pnnx, protoc, schema)
    test_unsupported_layouts(pnnx)
