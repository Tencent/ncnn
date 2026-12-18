# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn.functional as F

from common import encode_weights, save_caffe, weight_layer

prototxt = """
input: "x" input_shape { dim: 1 dim: 4 }
input: "y" input_shape { dim: 1 dim: 3 dim: 4 }

layer { name: "fc0" type: "InnerProduct" bottom: "x" top: "fc0" inner_product_param { num_output: 5 axis: -1 } }
layer { name: "bn0" type: "BatchNorm" bottom: "fc0" top: "bn0" }
layer { name: "fc1" type: "InnerProduct" bottom: "y" top: "fc1" inner_product_param { num_output: 5 axis: -1 } }
layer { name: "bn1" type: "BatchNorm" bottom: "fc1" top: "bn1" }
layer { name: "fc2" type: "InnerProduct" bottom: "y" top: "fc2" inner_product_param { num_output: 3 axis: -1 } }
layer { name: "bn2" type: "BatchNorm" bottom: "fc2" top: "bn2" }
"""

def test():
    torch.manual_seed(0)
    x = torch.rand(1, 4)
    y = torch.rand(1, 3, 4)

    # use weights that remain exact with fp16 storage
    w = torch.arange(20).reshape(5, 4) / 16 - .5
    bias = torch.rand(5) - .5
    mean = torch.rand(5)
    var = torch.rand(5) + .5
    weights = weight_layer("fc0", "InnerProduct", w, bias)
    weights += weight_layer("bn0", "BatchNorm", mean, var, torch.ones(1))
    weights += weight_layer("fc1", "InnerProduct", w, bias)
    weights += weight_layer("bn1", "BatchNorm", mean[:3], var[:3], torch.ones(1))
    weights += weight_layer("fc2", "InnerProduct", w[:3], bias[:3])
    weights += weight_layer("bn2", "BatchNorm", mean[:3], var[:3], torch.ones(1))

    # reference inference
    # for rank 3, inner product and batch norm operate on different axes
    a = (
        F.batch_norm(F.linear(x, w, bias), mean, var),
        F.batch_norm(F.linear(y, w, bias), mean[:3], var[:3]),
        F.batch_norm(F.linear(y, w[:3], bias[:3]), mean[:3], var[:3]),
    )

    # save caffe
    weights = encode_weights(weights)
    save_caffe("test_caffe_innerproduct_batchnorm", prototxt, weights)

    # caffe to pnnx and ncnn
    import os
    if os.system("../../src/pnnx test_caffe_innerproduct_batchnorm.prototxt fp16=0") != 0:
        return False

    # pnnx inference
    import test_caffe_innerproduct_batchnorm_pnnx
    b = test_caffe_innerproduct_batchnorm_pnnx.test_inference()

    # ncnn inference
    import test_caffe_innerproduct_batchnorm_ncnn
    c = test_caffe_innerproduct_batchnorm_ncnn.test_inference()

    if len(a) != len(b) or len(a) != len(c):
        return False
    for a0, b0, c0 in zip(a, b, c):
        if a0.shape != b0.shape or a0.shape != c0.shape:
            return False
        if not torch.allclose(a0, b0, 1e-4, 1e-5) or not torch.allclose(a0, c0, 1e-4, 1e-5):
            return False

    # ncnn fp16 inference
    save_caffe("test_caffe_innerproduct_batchnorm_fp16", prototxt, weights)
    if os.system("../../src/pnnx test_caffe_innerproduct_batchnorm_fp16.prototxt fp16=1") != 0:
        return False

    import test_caffe_innerproduct_batchnorm_fp16_ncnn
    c = test_caffe_innerproduct_batchnorm_fp16_ncnn.test_inference()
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
