# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import os

import torch
import torch.nn.functional as F

from common import encode_weights, inference, input_layer, save_caffe, weight_layer

prototxt = """
layer { name: "split" type: "Split" bottom: "data" top: "left" top: "right" }
layer { name: "split_again" type: "Split" bottom: "right" top: "right0" top: "right1" }
layer { name: "embed0" type: "Embed" bottom: "left" top: "out0" embed_param { input_dim: 8 num_output: 5 } }
layer { name: "embed1" type: "Embed" bottom: "right0" top: "out1" embed_param { input_dim: 7 num_output: 5 bias_term: false } }
layer { name: "embed2" type: "Embed" bottom: "right1" top: "out2" embed_param { input_dim: 7 num_output: 5 } }
layer { name: "embed3" type: "Embed" bottom: "data" top: "out3" embed_param { input_dim: 7 num_output: 5 bias_term: false } }
layer { name: "embed4" type: "Embed" bottom: "data" top: "out4" embed_param { input_dim: 7 num_output: 5 } }
"""

consumers = """
layer { name: "embed" type: "Embed" bottom: "data" top: "x" embed_param { input_dim: 3 num_output: 3 bias_term: false } }

layer { name: "relu" type: "ReLU" bottom: "x" top: "relu" }
layer { name: "dropout" type: "Dropout" bottom: "x" top: "dropout" }
layer { name: "split" type: "Split" bottom: "x" top: "split" top: "unused" }
layer { name: "silence" type: "Silence" bottom: "unused" }
layer { name: "tile" type: "Tile" bottom: "x" top: "tile" tile_param { axis: 1 tiles: 2 } }
layer { name: "elu" type: "ELU" bottom: "x" top: "elu" elu_param { alpha: 0.5 } }
layer { name: "sigmoid" type: "Sigmoid" bottom: "x" top: "sigmoid" }
layer { name: "tanh" type: "TanH" bottom: "x" top: "tanh" }
layer { name: "abs" type: "AbsVal" bottom: "x" top: "abs" }
layer { name: "relu6" type: "ReLU6" bottom: "x" top: "relu6" }
layer { name: "power" type: "Power" bottom: "x" top: "power" power_param { power: 0.5 shift: 2 } }
layer { name: "softmax" type: "Softmax" bottom: "x" top: "softmax" softmax_param { axis: 1 } }

layer { name: "sum_x" type: "Reduction" bottom: "x" top: "sum_x" reduction_param { axis: 1 } }
layer { name: "sum_relu" type: "Reduction" bottom: "relu" top: "sum_relu" reduction_param { axis: 1 } }
layer { name: "sum_dropout" type: "Reduction" bottom: "dropout" top: "sum_dropout" reduction_param { axis: 1 } }
layer { name: "sum_split" type: "Reduction" bottom: "split" top: "sum_split" reduction_param { axis: 1 } }
layer { name: "sum_tile" type: "Reduction" bottom: "tile" top: "sum_tile" reduction_param { axis: 1 } }
layer { name: "sum_elu" type: "Reduction" bottom: "elu" top: "sum_elu" reduction_param { axis: 1 } }
layer { name: "sum_sigmoid" type: "Reduction" bottom: "sigmoid" top: "sum_sigmoid" reduction_param { axis: 1 } }
layer { name: "sum_tanh" type: "Reduction" bottom: "tanh" top: "sum_tanh" reduction_param { axis: 1 } }
layer { name: "sum_abs" type: "Reduction" bottom: "abs" top: "sum_abs" reduction_param { axis: 1 } }
layer { name: "sum_relu6" type: "Reduction" bottom: "relu6" top: "sum_relu6" reduction_param { axis: 1 } }
layer { name: "sum_power" type: "Reduction" bottom: "power" top: "sum_power" reduction_param { axis: 1 } }
layer { name: "sum_softmax" type: "Reduction" bottom: "softmax" top: "sum_softmax" reduction_param { axis: 1 } }

layer { name: "prelu" type: "PReLU" bottom: "x" top: "prelu" }
layer { name: "shared" type: "PReLU" bottom: "x" top: "shared" prelu_param { channel_shared: true } }
layer { name: "bn0" type: "BatchNorm" bottom: "x" top: "bn0" batch_norm_param { eps: 0.001 } }
layer { name: "bn1" type: "BatchNorm" bottom: "x" top: "bn1" batch_norm_param { eps: 0.001 } }
layer { name: "mvn0" type: "MVN" bottom: "x" top: "mvn0"
    mvn_param { across_channels: true normalize_variance: false eps: 0.001 } }
layer { name: "mvn1" type: "MVN" bottom: "x" top: "mvn1"
    mvn_param { across_channels: true normalize_variance: true eps: 0.001 } }
layer { name: "norm" type: "Normalize" bottom: "x" top: "norm"
    norm_param { across_spatial: true channel_shared: true eps: 0.001 } }
"""

def test_embed(name, proto, weights, x, a, axes):
    weights = encode_weights(weights)
    for fp16 in (0, 1):
        prefix = "test_caffe_%s_fp%d" % (name, fp16)
        save_caffe(prefix, input_layer(x.shape) + proto, weights)
        if os.system("../../src/pnnx %s.prototxt fp16=%d" % (prefix, fp16)) != 0:
            return False

        b, c = inference(prefix, [x], [0 if x.ndim == 2 else 233], axes)
        if len(a) != len(b) or len(a) != len(c):
            return False
        rtol, atol = (1e-2, 1e-3) if fp16 else (1e-4, 1e-5)
        for a0, b0, c0 in zip(a, b, c):
            if a0.shape != b0.shape or a0.shape != c0.shape:
                return False
            if not torch.allclose(a0, b0, 1e-4, 1e-5) or not torch.allclose(a0, c0, rtol, atol):
                return False
    return True

def test_consumers(x, axis):
    weight = torch.tensor([[-1., .5, 2.], [.25, -2., 1.5], [1., -.25, -1.]])
    y = weight[x.long()]
    channels = y.shape[1]
    slope = torch.linspace(.1, .6, channels)
    mean = torch.linspace(.1, .3, channels)
    var = torch.linspace(.5, 1.5, channels)
    weights = weight_layer("embed", "Embed", weight)
    weights += weight_layer("prelu", "PReLU", slope)
    weights += weight_layer("shared", "PReLU", slope[:1])
    weights += weight_layer("bn0", "BatchNorm", mean, var, torch.zeros(1))
    weights += weight_layer("bn1", "BatchNorm", mean, var, torch.tensor([2.]))
    weights += weight_layer("norm", "Normalize", torch.tensor([2.]))

    # reference inference
    dim = tuple(range(1, y.ndim))
    centered = y - y.mean(dim, keepdim=True)
    a = (
        y.sum(dim),
        y.relu().sum(dim),
        y.sum(dim),
        y.sum(dim),
        y.sum(dim) * 2,
        F.elu(y, .5).sum(dim),
        y.sigmoid().sum(dim),
        y.tanh().sum(dim),
        y.abs().sum(dim),
        F.relu6(y).sum(dim),
        (y + 2).sqrt().sum(dim),
        y.softmax(1).sum(dim),

        F.prelu(y, slope),
        F.prelu(y, slope[:1]),
        F.batch_norm(y, mean * 0, var * 0, eps=.001),
        F.batch_norm(y, mean / 2, var / 2, eps=.001),
        centered,
        centered / (centered.square().mean(dim, keepdim=True).sqrt() + .001),
        y / (y.square().sum(dim, keepdim=True) + .001).sqrt() * 2,
    )
    # reduction removes the batch axis, the other outputs retain it
    axes = [233] * 12 + [axis] * 7
    return test_embed("embed_consumers%d" % x.ndim, consumers, weights, x, a, axes)

def test():
    torch.manual_seed(0)
    weight = torch.rand(7, 5)
    bias = torch.rand(5)
    weights = weight_layer("embed0", "Embed", torch.cat((weight, weight[:1])), bias)
    weights += weight_layer("embed1", "Embed", weight + 1)
    weights += weight_layer("embed2", "Embed", weight + 2, bias)
    weights += weight_layer("embed3", "Embed", weight)
    weights += weight_layer("embed4", "Embed", weight, bias)

    # caffe indices become int32 inputs at the model boundary
    for axis in (233, 0):
        x = torch.tensor([0, 6, 3, 0], dtype=torch.int32)
        indices = torch.tensor([0, 2], dtype=torch.int32)
        if axis == 0:
            x = x.unsqueeze(0)
            indices = indices.unsqueeze(0)
        y = weight[x.long()]
        a = (y + bias, y + 1, y + 2 + bias, y, y + bias)
        if not test_embed("embed%d" % x.ndim, prototxt, weights, x, a, [axis] * len(a)):
            return False
        if not test_consumers(indices, axis):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
