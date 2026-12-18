# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch

from common import encode_weights, save_caffe, weight_layer

prototxt = """
input: "a/b" input_shape { dim: 1 dim: 1 dim: 2 dim: 3 }
input: "a_b" input_shape { dim: 1 dim: 1 dim: 2 dim: 3 }
input: "1 input" input_shape { dim: 1 dim: 1 dim: 2 dim: 3 }

layer { name: "signed" type: "Power" bottom: "1 input" top: "data" power_param { scale: 2 shift: -1 } }
layer { name: "a/b" type: "Convolution" bottom: "data" top: "out0" convolution_param { num_output: 1 kernel_size: 1 } }
layer { name: "a_b" type: "Convolution" bottom: "data" top: "out1" convolution_param { num_output: 1 kernel_size: 1 } }
layer { name: "a.b" type: "Convolution" bottom: "data" top: "out2" convolution_param { num_output: 1 kernel_size: 1 } }
layer { name: "a:b" type: "Convolution" bottom: "data" top: "out3" convolution_param { num_output: 1 kernel_size: 1 } }
layer { name: "forward" type: "Convolution" bottom: "data" top: "out4" convolution_param { num_output: 1 kernel_size: 1 } }
layer { name: "training" type: "Convolution" bottom: "data" top: "out5" convolution_param { num_output: 1 kernel_size: 1 } }
layer { name: "modules" type: "Convolution" bottom: "data" top: "out6" convolution_param { num_output: 1 kernel_size: 1 } }
layer { name: "1conv" type: "Convolution" bottom: "data" top: "out7" convolution_param { num_output: 1 kernel_size: 1 } }
layer { name: "class" type: "Convolution" bottom: "data" top: "out8" convolution_param { num_output: 1 kernel_size: 1 } }
layer { name: "a/b_weight" type: "Convolution" bottom: "data" top: "out9" convolution_param { num_output: 1 kernel_size: 1 } }

layer { name: "add" type: "Eltwise" bottom: "a/b" bottom: "a_b" top: "sum" }
layer { name: "relu-with-space" type: "ReLU" bottom: "data" top: "a-b" }
layer { name: "negate" type: "Power" bottom: "data" top: "a b" power_param { scale: -1 } }
layer { name: "concat" type: "Concat" bottom: "a-b" bottom: "a b" top: "class" }
"""

def test():
    torch.manual_seed(0)
    x = torch.rand(1, 1, 2, 3)
    y = torch.rand(1, 1, 2, 3)
    z = torch.rand(1, 1, 2, 3) * 2 - 1

    # names that collide after sanitizing or shadow python module attributes
    names = ["a/b", "a_b", "a.b", "a:b", "forward", "training", "modules", "1conv", "class", "a/b_weight"]
    weights = ""
    for i, name in enumerate(names):
        w = torch.full((1, 1, 1, 1), float(i + 1))
        bias = torch.tensor([float(i)])
        weights += weight_layer(name, "Convolution", w, bias)

    # reference inference
    a = tuple(z * (i + 1) + i for i in range(len(names)))
    a += (x + y, torch.cat((z.relu(), -z), dim=1))

    # save caffe
    weights = encode_weights(weights)
    save_caffe("test_caffe_names", prototxt, weights)

    # caffe to pnnx and ncnn
    import os
    if os.system("../../src/pnnx test_caffe_names.prototxt fp16=0") != 0:
        return False

    # pnnx inference
    import test_caffe_names_pnnx
    b = test_caffe_names_pnnx.test_inference()

    # ncnn inference
    import test_caffe_names_ncnn
    c = test_caffe_names_ncnn.test_inference()

    if len(a) != len(b) or len(a) != len(c):
        return False
    for a0, b0, c0 in zip(a, b, c):
        if a0.shape != b0.shape or a0.shape != c0.shape:
            return False
        if not torch.allclose(a0, b0, 1e-4, 1e-5) or not torch.allclose(a0, c0, 1e-4, 1e-5):
            return False

    # ncnn fp16 inference
    save_caffe("test_caffe_names_fp16", prototxt, weights)
    if os.system("../../src/pnnx test_caffe_names_fp16.prototxt fp16=1") != 0:
        return False

    import test_caffe_names_fp16_ncnn
    c = test_caffe_names_fp16_ncnn.test_inference()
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
