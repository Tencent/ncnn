# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn.functional as F

from common import encode_weights, save_caffe, weight_layer

prototxt = """
input: "data0" input_shape { dim: 1 dim: 4 dim: 7 dim: 8 }
input: "data1" input_shape { dim: 1 dim: 4 }
input: "data2" input_shape { dim: 1 dim: 4 dim: 7 }

layer { name: "signed" type: "Power" bottom: "data0" top: "x" power_param { scale: 2 shift: -1 } }
layer { name: "prelu0" type: "PReLU" bottom: "x" top: "prelu0" prelu_param { channel_shared: false } }
layer { name: "prelu1" type: "PReLU" bottom: "x" top: "prelu1" prelu_param { channel_shared: true } }

layer { name: "affine0" type: "BN" bottom: "data0" top: "affine0" }
layer { name: "affine1" type: "BN" bottom: "data1" top: "affine1" }
layer { name: "affine2" type: "BN" bottom: "data2" top: "affine2" }

layer { name: "norm0" type: "Normalize" bottom: "data0" top: "norm0"
    norm_param { across_spatial: false channel_shared: false eps: 0.001 } }
layer { name: "norm1" type: "Normalize" bottom: "data0" top: "norm1"
    norm_param { across_spatial: false channel_shared: true eps: 0.001 } }
layer { name: "norm2" type: "Normalize" bottom: "data0" top: "norm2"
    norm_param { across_spatial: true channel_shared: false eps: 0.001 } }
layer { name: "norm3" type: "Normalize" bottom: "data0" top: "norm3"
    norm_param { across_spatial: true channel_shared: true eps: 0.001 } }
layer { name: "norm4" type: "Normalize" bottom: "data1" top: "norm4"
    norm_param { across_spatial: true channel_shared: true eps: 0.001 } }
layer { name: "norm5" type: "Normalize" bottom: "data2" top: "norm5"
    norm_param { across_spatial: true channel_shared: true eps: 0.001 } }

layer { name: "mvn0" type: "MVN" bottom: "data0" top: "mvn0"
    mvn_param { across_channels: false normalize_variance: false eps: 0.001 } }
layer { name: "mvn1" type: "MVN" bottom: "data0" top: "mvn1"
    mvn_param { across_channels: false normalize_variance: true eps: 0.001 } }
layer { name: "mvn2" type: "MVN" bottom: "data0" top: "mvn2"
    mvn_param { across_channels: true normalize_variance: false eps: 0.001 } }
layer { name: "mvn3" type: "MVN" bottom: "data0" top: "mvn3"
    mvn_param { across_channels: true normalize_variance: true eps: 0.001 } }
layer { name: "mvn4" type: "MVN" bottom: "data1" top: "mvn4"
    mvn_param { across_channels: true normalize_variance: true eps: 0.001 } }
layer { name: "mvn5" type: "MVN" bottom: "data2" top: "mvn5"
    mvn_param { across_channels: true normalize_variance: true eps: 0.001 } }

layer { name: "bn0" type: "BatchNorm" bottom: "x" top: "bn0" batch_norm_param { eps: 0.001 } }
layer { name: "scale0" type: "Scale" bottom: "bn0" top: "scale0" scale_param { axis: 1 num_axes: 1 bias_term: true } }
layer { name: "bn1" type: "BatchNorm" bottom: "x" top: "bn1" batch_norm_param { eps: 0.001 } }
layer { name: "scale1" type: "Scale" bottom: "bn1" top: "scale1" scale_param { axis: 1 num_axes: 1 bias_term: true } }
layer { name: "conv" type: "Convolution" bottom: "x" top: "conv" convolution_param { num_output: 4 kernel_size: 3 pad: 1 } }
layer { name: "bn2" type: "BatchNorm" bottom: "conv" top: "bn2" batch_norm_param { eps: 0.001 } }
layer { name: "scale2" type: "Scale" bottom: "bn2" top: "scale2" scale_param { axis: 1 num_axes: 1 bias_term: true } }
"""

def normalize(x, dim):
    return x / (x.square().sum(dim, keepdim=True) + .001).sqrt()

def mvn(x, dim):
    return (x - x.mean(dim, keepdim=True)) / (x.var(dim, unbiased=False, keepdim=True).sqrt() + .001)

def test():
    torch.manual_seed(0)
    x = torch.rand(1, 4, 7, 8)
    y = torch.rand(1, 4)
    z = torch.rand(1, 4, 7)

    slope = torch.rand(4)
    shared = torch.rand(1)
    w = torch.tensor([-1.5, 0., .25, 2.])
    bias = torch.tensor([.5, -.75, 1., -.25])
    weights = weight_layer("prelu0", "PReLU", slope)
    weights += weight_layer("prelu1", "PReLU", shared)
    weights += weight_layer("affine0", "BN", w, bias)
    weights += weight_layer("affine1", "BN", w, bias)
    weights += weight_layer("affine2", "BN", w, bias)

    weights += weight_layer("norm0", "Normalize", w)
    weights += weight_layer("norm1", "Normalize", shared)
    weights += weight_layer("norm2", "Normalize", w)
    weights += weight_layer("norm3", "Normalize", shared)
    weights += weight_layer("norm4", "Normalize", torch.tensor([-.75]))
    weights += weight_layer("norm5", "Normalize", torch.tensor([1.25]))

    mean = torch.rand(4)
    var = torch.rand(4) + .5
    scale = torch.rand(4)
    offset = torch.rand(4)
    kernel = torch.rand(4, 4, 3, 3) - .5
    shift = torch.rand(4) - .5
    weights += weight_layer("bn0", "BatchNorm", mean, var, torch.zeros(1))
    weights += weight_layer("scale0", "Scale", scale, offset)
    weights += weight_layer("bn1", "BatchNorm", mean, var, torch.tensor([2.]))
    weights += weight_layer("scale1", "Scale", scale, offset)
    weights += weight_layer("conv", "Convolution", kernel, shift)
    weights += weight_layer("bn2", "BatchNorm", mean, var, torch.tensor([2.]))
    weights += weight_layer("scale2", "Scale", scale, offset)

    # reference inference
    signed = x * 2 - 1
    conv = F.conv2d(signed, kernel, shift, padding=1)
    a = (
        F.prelu(signed, slope),
        F.prelu(signed, shared),
        x * w[:, None, None] + bias[:, None, None],
        y * w + bias,
        z * w[:, None] + bias[:, None],

        normalize(x, 1) * w[:, None, None],
        normalize(x, 1) * shared,
        normalize(x, (1, 2, 3)) * w[:, None, None],
        normalize(x, (1, 2, 3)) * shared,
        normalize(y, 1) * -.75,
        normalize(z, (1, 2)) * 1.25,

        x - x.mean((2, 3), keepdim=True),
        mvn(x, (2, 3)),
        x - x.mean((1, 2, 3), keepdim=True),
        mvn(x, (1, 2, 3)),
        mvn(y, 1),
        mvn(z, (1, 2)),

        F.batch_norm(signed, mean * 0, var * 0, scale, offset, eps=.001),
        F.batch_norm(signed, mean / 2, var / 2, scale, offset, eps=.001),
        F.batch_norm(conv, mean / 2, var / 2, scale, offset, eps=.001),
    )

    # save caffe
    weights = encode_weights(weights)
    save_caffe("test_caffe_normalize_ops", prototxt, weights)

    # caffe to pnnx and ncnn
    import os
    if os.system("../../src/pnnx test_caffe_normalize_ops.prototxt fp16=0") != 0:
        return False

    # pnnx inference
    import test_caffe_normalize_ops_pnnx
    b = test_caffe_normalize_ops_pnnx.test_inference()

    # ncnn inference
    import test_caffe_normalize_ops_ncnn
    c = test_caffe_normalize_ops_ncnn.test_inference()

    if len(a) != len(b) or len(a) != len(c):
        return False
    for a0, b0, c0 in zip(a, b, c):
        if a0.shape != b0.shape or a0.shape != c0.shape:
            return False
        if not torch.allclose(a0, b0, 1e-4, 1e-5) or not torch.allclose(a0, c0, 1e-4, 1e-5):
            return False

    # ncnn fp16 inference
    save_caffe("test_caffe_normalize_ops_fp16", prototxt, weights)
    if os.system("../../src/pnnx test_caffe_normalize_ops_fp16.prototxt fp16=1") != 0:
        return False

    import test_caffe_normalize_ops_fp16_ncnn
    c = test_caffe_normalize_ops_fp16_ncnn.test_inference()
    if len(a) != len(c):
        return False
    for a0, c0 in zip(a, c):
        if a0.shape != c0.shape or not torch.allclose(a0, c0, 1e-2, 1e-3):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
