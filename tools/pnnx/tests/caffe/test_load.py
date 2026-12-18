# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

from pathlib import Path
import subprocess

import torch

from common import inference, input_layer, layer, pnnx, save_caffe

def test_invalid_models(x):
    # invalid inputs must fail as Caffe input, without falling back to ONNX
    errors = [('missing', None, None), ('malformed', 'layer {', b''),
              ('missing_weights', input_layer(x.shape), None),
              ('malformed_weights', input_layer(x.shape), b'\xff'),
              ('missing_bottom', input_layer(x.shape) + layer('broken', 'ReLU', ['absent'], ['out']), b''),
              ('duplicate_input', input_layer(x.shape) + input_layer(x.shape), b''),
              ('missing_conv_weights', input_layer(x.shape) + layer('conv', 'Convolution', ['data'], ['out'],
                  'convolution_param { num_output: 4 kernel_size: 3 }'), b''),
              ('unsupported', input_layer(x.shape) + layer('unsupported_layer', 'NotACaffeOperator', ['data'], ['out']), b'')]
    for name, axis, tiles in [('tile_zero', 1, 0), ('tile_invalid_axis', 4, 2), ('tile_batch_repeat', 0, 2)]:
        errors.append((name, input_layer(x.shape) + layer('op', 'Tile', ['data'], ['out'],
            'tile_param { axis: %d tiles: %d }' % (axis, tiles)), b''))
    for kind, base in [('Exp', 0), ('Exp', -2), ('Log', 0), ('Log', -2), ('Log', 1)]:
        errors.append(('%s_invalid_base_%s' % (kind, base),
            input_layer(x.shape) + layer('op', kind, ['data'], ['out'],
                '%s_param { base: %s }' % (kind.lower(), base)), b''))
    diagnostic_cases = [
        ('conv_axis', 'Convolution', 'convolution_param { num_output: 4 kernel_size: 1 axis: 0 }', 'axis=0 is unsupported'),
        ('conv_group', 'Convolution', 'convolution_param { num_output: 4 kernel_size: 1 group: 3 }', 'divisible by group'),
        ('pool_method', 'Pooling', 'pooling_param { pool: STOCHASTIC kernel_size: 2 }', 'expected MAX(0) or AVE(1)'),
        ('pool_stride', 'Pooling', 'pooling_param { kernel_size: 2 stride: 0 }', 'require positive input/kernel/stride'),
        ('linear_axis', 'InnerProduct', 'inner_product_param { num_output: 2 axis: 0 }', 'expected a non-batch axis'),
        ('linear_weights', 'InnerProduct', 'inner_product_param { num_output: 2 }', 'requires 2 weight blobs, got 0'),
        ('batchnorm_weights', 'BatchNorm', '', 'expected 2 or 3 statistic blobs, got 0'),
        ('scale_axis', 'Scale', 'scale_param { axis: 5 }', 'axis'),
    ]
    for name, proto, weights in errors:
        if proto is not None:
            Path(name + '.prototxt').write_text(proto)
        if weights is not None:
            Path(name + '.caffemodel').write_bytes(weights)
        result = subprocess.run([pnnx, name + '.prototxt'], capture_output=True, text=True)
        assert result.returncode != 0, (name, result.stdout, result.stderr)
        assert 'caffe' in result.stderr.lower(), (name, result.stderr)
        if name == 'unsupported':
            assert 'unsupported_layer' in result.stderr and 'NotACaffeOperator' in result.stderr
            assert result.stderr.count('unsupported operator type') == 1, result.stderr
            assert 'invalid weights or unknown input shape' not in result.stderr, result.stderr

    for name, kind, params, reason in diagnostic_cases:
        proto = input_layer(x.shape) + layer('invalid_op', kind, ['data'], ['out'], params)
        save_caffe(name, proto)
        result = subprocess.run([pnnx, name + '.prototxt'], capture_output=True, text=True)
        if result.returncode == 0 or reason not in result.stderr:
            return False
        if result.stderr.count('caffe layer invalid_op') != 1 or 'caffe.' + kind not in result.stderr:
            return False

    return True

def test_model_path(x):
    directory = Path('models.测试 with spaces')
    directory.mkdir(exist_ok=True)
    path = directory / 'network.v1.prototxt'
    path.write_text(input_layer(x.shape) + layer('relu', 'ReLU', ['data'], ['out']))
    path.with_suffix('.caffemodel').write_bytes(b'')
    subprocess.run([pnnx, str(path), 'fp16=0', 'pnnxpy=path_case_pnnx.py',
                    'ncnnparam=path_case.ncnn.param', 'ncnnbin=path_case.ncnn.bin'], check=True)
    pytorch, actual = inference('path_case', [x])
    if len(pytorch) != 1 or len(actual) != 1:
        return False
    a = x.relu()
    if pytorch[0].shape != a.shape or actual[0].shape != a[0].shape:
        return False
    if not torch.allclose(pytorch[0], a, 1e-4, 1e-5) or not torch.allclose(actual[0], a[0], 1e-4, 1e-5):
        return False

    return True

def test():
    torch.manual_seed(0)
    x = torch.randn(1, 4, 7, 8)
    if not test_invalid_models(x):
        return False
    if not test_model_path(x):
        return False

    proto = input_layer((1, 4, 3, 3)) + layer('relu', 'ReLU', ['data'], ['relu'])
    proto += layer('leaky', 'ReLU', ['relu'], ['relu'], 'relu_param { negative_slope: 0.1 }')
    proto += layer('cat', 'Concat', ['data', 'relu'], ['out'], 'concat_param { axis: 1 }')
    save_caffe('override', proto)
    subprocess.run([pnnx, 'override.prototxt', 'fp16=0', 'inputshape=[1,4,7,8]'], check=True)
    b, c = inference('override', [x])
    a = torch.cat([x, x.relu()], 1)
    if a.shape != b[0].shape or a[0].shape != c[0].shape:
        return False
    if not torch.allclose(a, b[0], 1e-4, 1e-5) or not torch.allclose(a[0], c[0], 1e-4, 1e-5):
        return False

    proto = 'input: "data" input_shape { dim: 1 dim: 4 dim: 7 dim: 8 }'
    proto += layer('dropout', 'Dropout', ['data'], ['out'], 'dropout_param { dropout_ratio: 0.75 }')
    proto += layer('training', 'NotACaffeOperator', ['training_data'], ['training_output'], 'include { phase: TRAIN }')
    save_caffe('phase', proto)
    subprocess.run([pnnx, 'phase.prototxt', 'fp16=0'], check=True)
    b, c = inference('phase', [x])
    if x.shape != b[0].shape or x[0].shape != c[0].shape:
        return False
    if not torch.allclose(x, b[0], 1e-4, 1e-5) or not torch.allclose(x[0], c[0], 1e-4, 1e-5):
        return False

    proto = layer('memory', 'MemoryData', [], ['data'],
                  'memory_data_param { batch_size: 1 channels: 4 height: 7 width: 8 }')
    proto += layer('relu', 'ReLU', ['data'], ['out'])
    save_caffe('memory', proto)
    subprocess.run([pnnx, 'memory.prototxt', 'fp16=0'], check=True)
    b, c = inference('memory', [x])
    a = x.relu()
    if a.shape != b[0].shape or a[0].shape != c[0].shape:
        return False
    if not torch.allclose(a, b[0], 1e-4, 1e-5) or not torch.allclose(a[0], c[0], 1e-4, 1e-5):
        return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
