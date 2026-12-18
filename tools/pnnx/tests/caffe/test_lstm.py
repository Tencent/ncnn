# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import importlib
from pathlib import Path
import subprocess
import tempfile

import ncnn
import numpy as np
import torch

from common import blob, encode_weights, inference, input_layer, layer, pnnx, save_caffe

def reference(x, weight, bias, recurrent):
    # independent step equations and original IFOG storage order, following
    # https://github.com/BVLC/caffe/blob/master/src/caffe/layers/lstm_unit_layer.cpp
    # one-input legacy inference starts with zero state and continues thereafter
    hidden = bias.size // 4
    h = np.zeros(hidden, dtype=np.float32)
    c = np.zeros(hidden, dtype=np.float32)
    sequence = []
    for t, value in enumerate(x):
        gates = weight @ value + bias + recurrent @ h
        i, f, o, g = np.split(gates, 4)
        i = 1 / (1 + np.exp(-i))
        f = 1 / (1 + np.exp(-f))
        o = 1 / (1 + np.exp(-o))
        c = f * c + i * np.tanh(g)
        h = o * np.tanh(c)
        sequence.append(h.copy())
    return torch.from_numpy(np.stack(sequence))

def recurrent_inference(prefix, x, batched):
    module = importlib.import_module(prefix + '_pnnx')
    with torch.no_grad():
        model = module.Model().eval()
        result = model(x)
        # repeated inference must start from zero state, not carry hidden state
        repeated = model(x)
        assert repeated.dtype == result.dtype and repeated.device == result.device
        assert torch.equal(repeated, result)
    with ncnn.Net() as net:
        net.opt.num_threads = 1
        net.opt.use_vulkan_compute = False
        net.opt.use_fp16_packed = False
        net.opt.use_fp16_storage = False
        net.opt.use_fp16_arithmetic = False
        if net.load_param(prefix + '.ncnn.param') != 0:
            raise RuntimeError(prefix)
        if net.load_model(prefix + '.ncnn.bin') != 0:
            raise RuntimeError(prefix)
        assert len(net.input_names()) == 1
        assert len(net.output_names()) == 1
        previous = None
        for _ in range(2):
            with net.create_extractor() as ex:
                # remove the singleton batch axis for ncnn
                value = x[:, 0] if batched else x
                if ex.input(net.input_names()[0], ncnn.Mat(value.numpy()).clone()) != 0:
                    raise RuntimeError(prefix)
                ret, output = ex.extract(net.output_names()[0])
                assert ret == 0
                actual = torch.from_numpy(np.array(output).copy())
            if previous is not None:
                assert actual.dtype == previous.dtype and actual.device == previous.device
                assert torch.equal(actual, previous)
            previous = actual
    return result, actual

def test():
    torch.set_num_threads(1)
    torch.manual_seed(13)
    input_size, hidden_size = 3, 4
    weight = torch.rand(4 * hidden_size, input_size) - .5
    bias = torch.rand(4 * hidden_size) - .5
    recurrent = torch.rand(4 * hidden_size, hidden_size) - .5
    weights = layer('lstm', 'LSTM', [], [], blob(weight) + blob(bias) + blob(recurrent))
    encoded = encode_weights(weights)
    for batched in (False, True):
        for length in (1, 5):
            x = torch.rand(length, input_size) * 2 - 1
            ref = reference(x.numpy(), weight.numpy(), bias.numpy(), recurrent.numpy())
            if batched:
                x = x.unsqueeze(1)
            name = 'lstm_%d_%d' % (batched, length)
            proto = input_layer(x.shape) + layer('lstm', 'LSTM', ['data'], ['out'],
                'recurrent_param { num_output: %d }' % hidden_size)
            for fp16 in (0, 1):
                prefix = name + '_fp%d' % fp16
                save_caffe(prefix, proto, encoded)
                subprocess.run([pnnx, prefix + '.prototxt', 'fp16=%d' % fp16], check=True)
                rtol, atol = (1e-2, 1e-3) if fp16 else (1e-4, 1e-5)
                pytorch, native = recurrent_inference(prefix, x, batched)
                expected = ref.unsqueeze(1) if batched else ref
                if pytorch.shape != expected.shape or native.shape != ref.shape:
                    return False
                if not torch.allclose(pytorch, expected, 1e-4, 1e-5) or not torch.allclose(native, ref, rtol, atol):
                    return False

    for batched in (False, True):
        x = torch.randn(5, input_size)
        ref = reference(x.relu().numpy(), weight.numpy(), bias.numpy(), recurrent.numpy())
        if batched:
            x = x.unsqueeze(1)
            ref = ref.unsqueeze(1)
        proto = input_layer(x.shape) + layer('relu', 'ReLU', ['data'], ['values'])
        proto += layer('lstm', 'LSTM', ['values'], ['out'], 'recurrent_param { num_output: 4 }')
        proto += layer('abs', 'AbsVal', ['values'], ['other'])
        prefix = 'computed_%d' % batched
        save_caffe(prefix, proto, encoded)
        subprocess.run([pnnx, prefix + '.prototxt', 'fp16=0'], check=True)
        pytorch, native = inference(prefix, [x], output_batch_axes=[1 if batched else 233, 0])
        for outputs in (pytorch, native):
            if outputs[0].shape != ref.shape or outputs[1].shape != x.shape:
                return False
            if not torch.allclose(outputs[0], ref, 1e-4, 1e-5) or not torch.allclose(outputs[1], x.relu(), 1e-4, 1e-5):
                return False

    x = torch.rand(5, 1, input_size)
    scale = torch.arange(5, dtype=torch.float32)
    ref = reference(x[:, 0].numpy(), weight.numpy(), bias.numpy(), recurrent.numpy())
    ref = ref.unsqueeze(1) * scale.reshape(5, 1, 1)
    lstm = layer('lstm', 'LSTM', ['data'], ['seq'], 'recurrent_param { num_output: 4 }')
    proto = input_layer(x.shape) + layer('weight', 'Input', [], ['w'], 'input_param { shape { dim: 5 } }')
    proto += lstm + layer('scale', 'Scale', ['seq', 'w'], ['out'], 'scale_param { axis: 0 }')
    save_caffe('time_scale', proto, encoded)
    subprocess.run([pnnx, 'time_scale.prototxt', 'fp16=0'], check=True)
    pytorch, native = inference('time_scale', [x, scale], [1, 233])
    if pytorch[0].shape != ref.shape or native[0].shape != ref.shape:
        return False
    if not torch.allclose(pytorch[0], ref, 1e-4, 1e-5) or not torch.allclose(native[0], ref, 1e-4, 1e-5):
        return False

    softmax = layer('softmax', 'Softmax', ['data'], ['prob'], 'softmax_param { axis: 1 }')
    for branches in (softmax + lstm, lstm + softmax):
        save_caffe('shared', input_layer(x.shape) + branches, encoded)
        result = subprocess.run([pnnx, 'shared.prototxt'], capture_output=True, text=True)
        assert result.returncode != 0 and 'non-batch' in result.stderr, result.stderr

    proto = input_layer(x.shape) + layer('values', 'Input', [], ['values'],
        'input_param { shape { dim: 1 dim: 5 dim: 1 dim: 3 } }')
    scale = layer('scale', 'Scale', ['values', 'data'], ['out'])
    for branches in (scale + lstm, lstm + scale):
        save_caffe('conflict', proto + branches, encoded)
        result = subprocess.run([pnnx, 'conflict.prototxt'], capture_output=True, text=True)
        assert result.returncode != 0 and 'conflicting batch axes' in result.stderr, result.stderr

    for kind, params in [('Concat', 'concat_param { axis: 1 }'), ('Tile', 'tile_param { axis: 1 tiles: 2 }')]:
        proto = input_layer((5, 1, input_size))
        proto += layer('lstm', 'LSTM', ['data'], ['seq'], 'recurrent_param { num_output: 4 }')
        proto += layer('invalid', kind, ['seq', 'seq'] if kind == 'Concat' else ['seq'], ['out'], params)
        save_caffe('batch_axis', proto, encoded)
        result = subprocess.run([pnnx, 'batch_axis.prototxt'], capture_output=True, text=True)
        assert result.returncode != 0 and 'batch' in result.stderr and 'invalid' in result.stderr, result.stderr

    # continuation cannot be represented by the unchanged native LSTM protocol
    # check both supported input ranks and both mask ranks before any export
    for data_rank in (2, 3):
        for mask_rank in (1, 2):
            shape = (5, input_size) if data_rank == 2 else (5, 1, input_size)
            mask_shape = (5,) if mask_rank == 1 else (5, 1)
            name = 'unsupported_continuation_%d_%d' % (data_rank, mask_rank)
            proto = input_layer(shape)
            proto += layer('continuation_input', 'Input', [], ['cont'],
                           'input_param { shape { %s } }' % ' '.join('dim: %d' % d for d in mask_shape))
            proto += layer('lstm', 'LSTM', ['data', 'cont'], ['out'], 'recurrent_param { num_output: 4 }')
            save_caffe(name, proto, encoded)
            with tempfile.TemporaryDirectory() as directory:
                result = subprocess.run([pnnx, str(Path(name + '.prototxt').resolve())],
                                        cwd=directory, capture_output=True, text=True)
                assert result.returncode != 0, name
                assert 'lstm' in result.stderr and 'caffe.LSTM' in result.stderr, result.stderr
                assert 'continuation' in result.stderr and 'unsupported' in result.stderr, result.stderr
                assert not any(Path(directory).iterdir())

    # exposed state and larger sequence batches remain unsupported
    for name, proto in [
        ('continuation_shape', input_layer((5, 1, input_size)) +
         layer('continuation_input', 'Input', [], ['cont'], 'input_param { shape { dim: 4 dim: 1 } }') +
         layer('lstm', 'LSTM', ['data', 'cont'], ['out'], 'recurrent_param { num_output: 4 }')),
        ('exposed_state', input_layer((5, 1, input_size)) +
         layer('lstm', 'LSTM', ['data'], ['out'], 'recurrent_param { num_output: 4 expose_hidden: true }')),
        ('batch_two', input_layer((5, 2, input_size)) +
         layer('lstm', 'LSTM', ['data'], ['out'], 'recurrent_param { num_output: 4 }')),
        ('invalid_rank', input_layer((1, 1, 5, input_size)) +
         layer('lstm', 'LSTM', ['data'], ['out'], 'recurrent_param { num_output: 4 }')),
        ('invalid_hidden_size', input_layer((5, input_size)) +
         layer('lstm', 'LSTM', ['data'], ['out'], 'recurrent_param { num_output: 0 }')),
        ('invalid_weight_size', input_layer((5, input_size + 1)) +
         layer('lstm', 'LSTM', ['data'], ['out'], 'recurrent_param { num_output: 4 }'))]:
        save_caffe(name, proto, encoded)
        result = subprocess.run([pnnx, name + '.prototxt'], capture_output=True, text=True)
        assert result.returncode != 0 and 'LSTM' in result.stderr, result.stderr
        reasons = {'invalid_rank': 'expected rank2 or rank3',
                   'invalid_hidden_size': 'must be positive',
                   'invalid_weight_size': 'weight blob sizes'}
        if name in reasons:
            assert reasons[name] in result.stderr and 'lstm' in result.stderr, result.stderr

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
