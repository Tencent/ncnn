# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch

from common import encode_weights, save_caffe, weight_layer

prototxt = """
input: "data0" input_shape { dim: 1 dim: 4 dim: 7 dim: 8 }
input: "data1" input_shape { dim: 1 dim: 4 }
input: "data2" input_shape { dim: 1 dim: 4 dim: 7 }
input: "data3" input_shape { dim: 4 }
input: "data4" input_shape { dim: 7 dim: 8 }

layer { name: "scale0" type: "Scale" bottom: "data0" top: "scale0" scale_param { axis: 0 num_axes: 0 bias_term: false } }
layer { name: "scale1" type: "Scale" bottom: "data0" top: "scale1" scale_param { axis: 2 num_axes: 2 bias_term: false } }
layer { name: "channel0" type: "Scale" bottom: "data0" top: "channel0" }
layer { name: "channel1" type: "Scale" bottom: "data0" top: "channel1" scale_param { bias_term: true } }
layer { name: "channel2" type: "Scale" bottom: "data1" top: "channel2" }
layer { name: "channel3" type: "Scale" bottom: "data1" top: "channel3" scale_param { bias_term: true } }
layer { name: "channel4" type: "Scale" bottom: "data2" top: "channel4" }
layer { name: "channel5" type: "Scale" bottom: "data2" top: "channel5" scale_param { bias_term: true } }

layer { name: "dynamic" type: "Scale" bottom: "data0" bottom: "data3" top: "dynamic" scale_param { axis: 1 bias_term: false } }
layer { name: "spatial0" type: "Scale" bottom: "data0" top: "spatial0"
    scale_param { axis: -2 num_axes: -1 bias_term: false } }
layer { name: "spatial1" type: "Scale" bottom: "data0" top: "spatial1" scale_param { axis: -2 num_axes: -1 bias_term: true } }
layer { name: "spatial2" type: "Scale" bottom: "data0" bottom: "data4" top: "spatial2"
    scale_param { axis: -2 num_axes: -1 bias_term: false } }
layer { name: "spatial3" type: "Scale" bottom: "data0" bottom: "data4" top: "spatial3"
    scale_param { axis: -2 num_axes: -1 bias_term: true } }
"""

def test():
    torch.manual_seed(0)
    x = torch.rand(1, 4, 7, 8)
    y = torch.rand(1, 4)
    z = torch.rand(1, 4, 7)
    channel = torch.rand(4)
    spatial = torch.rand(7, 8)

    w = torch.rand(4)
    bias = torch.rand(4)
    k = torch.rand(7, 8)
    offset = torch.rand(7, 8)
    weights = weight_layer("scale0", "Scale", torch.tensor(.7))
    weights += weight_layer("scale1", "Scale", k)
    weights += weight_layer("channel0", "Scale", w)
    weights += weight_layer("channel1", "Scale", w, bias)
    weights += weight_layer("channel2", "Scale", w)
    weights += weight_layer("channel3", "Scale", w, bias)
    weights += weight_layer("channel4", "Scale", w)
    weights += weight_layer("channel5", "Scale", w, bias)
    weights += weight_layer("spatial0", "Scale", k)
    weights += weight_layer("spatial1", "Scale", k, offset)
    weights += weight_layer("spatial3", "Scale", offset)

    # reference inference
    a = (
        x * .7,
        x * k,
        x * w[:, None, None],
        x * w[:, None, None] + bias[:, None, None],
        y * w,
        y * w + bias,
        z * w[:, None],
        z * w[:, None] + bias[:, None],

        x * channel[:, None, None],
        x * k,
        x * k + offset,
        x * spatial,
        x * spatial + offset,
    )

    # save caffe
    weights = encode_weights(weights)
    save_caffe("test_caffe_scale", prototxt, weights)

    # caffe to pnnx and ncnn
    import os
    if os.system("../../src/pnnx test_caffe_scale.prototxt fp16=0") != 0:
        return False

    # pnnx inference
    import test_caffe_scale_pnnx
    b = test_caffe_scale_pnnx.test_inference()

    # ncnn inference
    import test_caffe_scale_ncnn
    c = test_caffe_scale_ncnn.test_inference()

    if len(a) != len(b) or len(a) != len(c):
        return False
    for a0, b0, c0 in zip(a, b, c):
        if a0.shape != b0.shape or a0.shape != c0.shape:
            return False
        if not torch.allclose(a0, b0, 1e-4, 1e-5) or not torch.allclose(a0, c0, 1e-4, 1e-5):
            return False

    # ncnn fp16 inference
    save_caffe("test_caffe_scale_fp16", prototxt, weights)
    if os.system("../../src/pnnx test_caffe_scale_fp16.prototxt fp16=1") != 0:
        return False

    import test_caffe_scale_fp16_ncnn
    c = test_caffe_scale_fp16_ncnn.test_inference()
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
