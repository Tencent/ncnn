# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch

from common import encode_weights, save_caffe, weight_layer

prototxt = """
input: "x" input_shape { dim: 1 dim: 1 dim: 2 dim: 3 }
input: "w0" input_shape { dim: 2 dim: 3 }
input: "w1" input_shape { dim: 2 dim: 3 }
input: "y" input_shape { dim: 2 dim: 3 dim: 2 dim: 2 dim: 3 }
input: "image0" input_shape { dim: 3 dim: 2 dim: 2 dim: 3 }
input: "image1" input_shape { dim: 3 dim: 2 dim: 2 dim: 3 }
input: "z" input_shape { dim: 4 dim: 1 dim: 2 dim: 3 }
input: "gate" input_shape { dim: 1 dim: 2 dim: 3 }

layer { name: "softmax0" type: "Softmax" bottom: "w0" top: "prob0" softmax_param { axis: 0 } }
layer { name: "scale0" type: "Scale" bottom: "x" bottom: "w0" top: "out0" scale_param { axis: 2 } }
layer { name: "scale1" type: "Scale" bottom: "x" bottom: "w1" top: "out1" scale_param { axis: 2 } }
layer { name: "softmax1" type: "Softmax" bottom: "w1" top: "prob1" softmax_param { axis: 0 } }

layer { name: "conv0" type: "Convolution" bottom: "image0" top: "conv0"
    convolution_param { num_output: 2 kernel_size: 1 bias_term: false } }
layer { name: "scale2" type: "Scale" bottom: "y" bottom: "image0" top: "out2" }
layer { name: "split" type: "Split" bottom: "image1" top: "left" top: "right" }
layer { name: "scale3" type: "Scale" bottom: "y" bottom: "right" top: "out3" }
layer { name: "conv1" type: "Convolution" bottom: "left" top: "conv1"
    convolution_param { num_output: 2 kernel_size: 1 bias_term: false } }

layer { name: "sigmoid" type: "Sigmoid" bottom: "gate" top: "weight" }
layer { name: "scale4" type: "Scale" bottom: "z" bottom: "weight" top: "out4" }
"""

def test():
    torch.manual_seed(0)
    x = torch.rand(1, 1, 2, 3)
    w0 = torch.rand(2, 3)
    w1 = torch.rand(2, 3)
    y = torch.rand(2, 3, 2, 2, 3)
    image0 = torch.rand(3, 2, 2, 3)
    image1 = torch.rand(3, 2, 2, 3)
    z = torch.rand(4, 1, 2, 3)
    gate = torch.rand(1, 2, 3)

    kernel = torch.eye(2).reshape(2, 2, 1, 1)
    weights = weight_layer("conv0", "Convolution", kernel)
    weights += weight_layer("conv1", "Convolution", kernel)

    # reference inference
    a = (
        w0.softmax(0), x * w0,
        x * w1, w1.softmax(0),
        image0, y * image0,
        y * image1, image1,
        z * gate.sigmoid(),
    )

    # save caffe
    weights = encode_weights(weights)
    save_caffe("test_caffe_scale_broadcast", prototxt, weights)

    # caffe to pnnx and ncnn
    import os
    if os.system("../../src/pnnx test_caffe_scale_broadcast.prototxt fp16=0") != 0:
        return False

    # pnnx inference
    import test_caffe_scale_broadcast_pnnx
    b = test_caffe_scale_broadcast_pnnx.test_inference()

    # ncnn inference
    import test_caffe_scale_broadcast_ncnn
    c = test_caffe_scale_broadcast_ncnn.test_inference()

    if len(a) != len(b) or len(a) != len(c):
        return False
    for a0, b0, c0 in zip(a, b, c):
        if a0.shape != b0.shape or a0.shape != c0.shape:
            return False
        if not torch.allclose(a0, b0, 1e-4, 1e-5) or not torch.allclose(a0, c0, 1e-4, 1e-5):
            return False

    # ncnn fp16 inference
    save_caffe("test_caffe_scale_broadcast_fp16", prototxt, weights)
    if os.system("../../src/pnnx test_caffe_scale_broadcast_fp16.prototxt fp16=1") != 0:
        return False

    import test_caffe_scale_broadcast_fp16_ncnn
    c = test_caffe_scale_broadcast_fp16_ncnn.test_inference()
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
