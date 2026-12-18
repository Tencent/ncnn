# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn.functional as F

from common import encode_weights, save_caffe, weight_layer

prototxt = """
input: "data" input_shape { dim: 1 dim: 4 dim: 7 dim: 8 }

layer { name: "fc0" type: "InnerProduct" bottom: "data" top: "fc0"
    inner_product_param { num_output: 5 axis: 1 transpose: false } }
layer { name: "fc1" type: "InnerProduct" bottom: "data" top: "fc1"
    inner_product_param { num_output: 5 axis: 1 transpose: true } }
layer { name: "fc2" type: "InnerProduct" bottom: "data" top: "fc2"
    inner_product_param { num_output: 5 axis: 2 transpose: false bias_term: false } }
layer { name: "fc3" type: "InnerProduct" bottom: "data" top: "fc3"
    inner_product_param { num_output: 5 axis: 2 transpose: true bias_term: false } }
layer { name: "fc4" type: "InnerProduct" bottom: "data" top: "fc4"
    inner_product_param { num_output: 5 axis: -1 transpose: false bias_term: false } }
layer { name: "fc5" type: "InnerProduct" bottom: "data" top: "fc5"
    inner_product_param { num_output: 5 axis: -1 transpose: true bias_term: false } }
"""

def test():
    torch.manual_seed(0)
    x = torch.rand(1, 4, 7, 8)

    # inner product weights
    w0 = torch.rand(5, 224) - .5
    b0 = torch.rand(5) - .5
    w1 = torch.rand(5, 224) - .5
    b1 = torch.rand(5) - .5
    w2 = torch.rand(5, 56) - .5
    w3 = torch.rand(5, 56) - .5
    w4 = torch.rand(5, 8) - .5
    w5 = torch.rand(5, 8) - .5

    weights = weight_layer("fc0", "InnerProduct", w0, b0)
    weights += weight_layer("fc1", "InnerProduct", w1.t(), b1)
    weights += weight_layer("fc2", "InnerProduct", w2)
    weights += weight_layer("fc3", "InnerProduct", w3.t())
    weights += weight_layer("fc4", "InnerProduct", w4)
    weights += weight_layer("fc5", "InnerProduct", w5.t())

    # reference inference
    a = (
        F.linear(x.flatten(1), w0, b0),
        F.linear(x.flatten(1), w1, b1),
        F.linear(x.flatten(2), w2),
        F.linear(x.flatten(2), w3),
        F.linear(x, w4),
        F.linear(x, w5),
    )

    # save caffe
    weights = encode_weights(weights)
    save_caffe("test_caffe_dense_ops", prototxt, weights)

    # caffe to pnnx and ncnn
    import os
    if os.system("../../src/pnnx test_caffe_dense_ops.prototxt fp16=0") != 0:
        return False

    # pnnx inference
    import test_caffe_dense_ops_pnnx
    b = test_caffe_dense_ops_pnnx.test_inference()

    # ncnn inference
    import test_caffe_dense_ops_ncnn
    c = test_caffe_dense_ops_ncnn.test_inference()

    if len(a) != len(b) or len(a) != len(c):
        return False
    for a0, b0, c0 in zip(a, b, c):
        if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-5):
            return False
        # ncnn InnerProduct may store weights in fp16 even for an fp32 model
        if a0.shape != c0.shape or not torch.allclose(a0, c0, 1e-3, 1e-3):
            return False

    # ncnn fp16 inference
    save_caffe("test_caffe_dense_ops_fp16", prototxt, weights)
    if os.system("../../src/pnnx test_caffe_dense_ops_fp16.prototxt fp16=1") != 0:
        return False

    import test_caffe_dense_ops_fp16_ncnn
    c = test_caffe_dense_ops_fp16_ncnn.test_inference()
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
