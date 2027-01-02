# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import importlib
import os

import ncnn
import numpy as np
import torch

from common import encode_weights, inference, input_layer, save_caffe, weight_layer

def reference(x, weight, bias, recurrent):
    # independent step equations and original IFOG storage order, following
    # https://github.com/BVLC/caffe/blob/master/src/caffe/layers/lstm_unit_layer.cpp
    # one-input legacy inference starts with zero state and continues thereafter
    hidden = bias.size // 4
    h = np.zeros(hidden, dtype=np.float32)
    c = np.zeros(hidden, dtype=np.float32)
    sequence = []
    for value in x:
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
    weights = weight_layer("lstm", "LSTM", weight, bias, recurrent)
    encoded = encode_weights(weights)
    for batched in (False, True):
        for length in (1, 5):
            x = torch.rand(length, input_size) * 2 - 1
            ref = reference(x.numpy(), weight.numpy(), bias.numpy(), recurrent.numpy())
            if batched:
                x = x.unsqueeze(1)
            name = 'lstm_%d_%d' % (batched, length)
            proto = input_layer(x.shape) + """
layer { name: "lstm" type: "LSTM" bottom: "data" top: "out" recurrent_param { num_output: 4 } }
"""
            for fp16 in (0, 1):
                prefix = name + '_fp%d' % fp16
                save_caffe(prefix, proto, encoded)
                if os.system("../../src/pnnx %s.prototxt fp16=%d" % (prefix, fp16)) != 0:
                    return False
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
        proto = input_layer(x.shape) + """
layer { name: "relu" type: "ReLU" bottom: "data" top: "values" }
layer { name: "lstm" type: "LSTM" bottom: "values" top: "out" recurrent_param { num_output: 4 } }
layer { name: "abs" type: "AbsVal" bottom: "values" top: "other" }
"""
        prefix = 'lstm_computed_%d' % batched
        save_caffe(prefix, proto, encoded)
        if os.system("../../src/pnnx %s.prototxt fp16=0" % prefix) != 0:
            return False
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
    proto = """
input: "data" input_shape { dim: 5 dim: 1 dim: 3 }
input: "w" input_shape { dim: 5 }
layer { name: "lstm" type: "LSTM" bottom: "data" top: "seq" recurrent_param { num_output: 4 } }
layer { name: "scale" type: "Scale" bottom: "seq" bottom: "w" top: "out" scale_param { axis: 0 } }
"""
    save_caffe('time_scale', proto, encoded)
    if os.system("../../src/pnnx time_scale.prototxt fp16=0") != 0:
        return False
    pytorch, native = inference('time_scale', [x, scale], [1, 233])
    if pytorch[0].shape != ref.shape or native[0].shape != ref.shape:
        return False
    if not torch.allclose(pytorch[0], ref, 1e-4, 1e-5) or not torch.allclose(native[0], ref, 1e-4, 1e-5):
        return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
