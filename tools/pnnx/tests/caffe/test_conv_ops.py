# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn.functional as F

from common import encode_weights, save_caffe, weight_layer

prototxt = """
input: "data" input_shape { dim: 1 dim: 4 dim: 7 dim: 8 }

layer { name: "conv0" type: "Convolution" bottom: "data" top: "conv0"
    convolution_param { num_output: 4 kernel_size: 3 pad: 1 group: 1 } }
layer { name: "relu0" type: "ReLU" bottom: "conv0" top: "conv0" }
layer { name: "cat0" type: "Concat" bottom: "conv0" bottom: "data" top: "cat0" concat_param { axis: 1 } }
layer { name: "conv1" type: "Convolution" bottom: "data" top: "conv1"
    convolution_param { num_output: 4 kernel_size: 3 pad: 1 group: 2 } }
layer { name: "relu1" type: "ReLU" bottom: "conv1" top: "conv1" }
layer { name: "cat1" type: "Concat" bottom: "conv1" bottom: "data" top: "cat1" concat_param { axis: 1 } }
layer { name: "conv2" type: "ConvolutionDepthwise" bottom: "data" top: "conv2"
    convolution_param { num_output: 4 kernel_size: 3 pad: 1 group: 4 } }
layer { name: "relu2" type: "ReLU" bottom: "conv2" top: "conv2" }
layer { name: "cat2" type: "Concat" bottom: "conv2" bottom: "data" top: "cat2" concat_param { axis: 1 } }
layer { name: "conv3" type: "DepthwiseConvolution" bottom: "data" top: "conv3"
    convolution_param { num_output: 4 kernel_size: 3 pad: 1 group: 4 } }
layer { name: "relu3" type: "ReLU" bottom: "conv3" top: "conv3" }
layer { name: "cat3" type: "Concat" bottom: "conv3" bottom: "data" top: "cat3" concat_param { axis: 1 } }
layer { name: "conv4" type: "ConvolutionDepthwise" bottom: "data" top: "conv4"
    convolution_param { num_output: 4 kernel_size: 3 pad: 1 group: 4 } }
layer { name: "relu4" type: "ReLU" bottom: "conv4" top: "conv4" }
layer { name: "cat4" type: "Concat" bottom: "conv4" bottom: "data" top: "cat4" concat_param { axis: 1 } }

layer { name: "rect" type: "Convolution" bottom: "data" top: "rect"
    convolution_param { num_output: 6 kernel_h: 2 kernel_w: 3 stride_h: 2 stride_w: 1 pad_h: 1 pad_w: 2 dilation: 2 bias_term: false } }

layer { name: "deconv0" type: "Deconvolution" bottom: "data" top: "deconv0"
    convolution_param { num_output: 6 kernel_size: 3 group: 1 } }
layer { name: "deconv1" type: "Deconvolution" bottom: "data" top: "deconv1"
    convolution_param { num_output: 6 kernel_size: 3 group: 1 stride: 2 pad: 1 } }
layer { name: "deconv2" type: "Deconvolution" bottom: "data" top: "deconv2"
    convolution_param { num_output: 6 kernel_size: 3 group: 2 stride: 2 pad: 1 } }
layer { name: "deconv3" type: "Deconvolution" bottom: "data" top: "deconv3"
    convolution_param { num_output: 4 kernel_size: 3 group: 4 } }

layer { name: "deconv4" type: "Deconvolution" bottom: "data" top: "deconv4"
    convolution_param { num_output: 6 kernel_h: 2 kernel_w: 3 stride_h: 2 stride_w: 1 pad_h: 1 pad_w: 1 bias_term: false group: 1 dilation: 1 } }
layer { name: "deconv5" type: "Deconvolution" bottom: "data" top: "deconv5"
    convolution_param { num_output: 6 kernel_h: 2 kernel_w: 3 stride_h: 1 stride_w: 1 pad_h: 0 pad_w: 1 bias_term: false group: 1 dilation: 1 } }
layer { name: "deconv6" type: "Deconvolution" bottom: "data" top: "deconv6"
    convolution_param { num_output: 6 kernel_h: 2 kernel_w: 3 stride_h: 2 stride_w: 1 pad_h: 1 pad_w: 1 bias_term: false group: 2 dilation: 2 } }
"""

def test():
    torch.manual_seed(0)
    x = torch.rand(1, 4, 7, 8)

    # convolution weights
    w0 = torch.rand(4, 4, 3, 3) - .5
    w1 = torch.rand(4, 2, 3, 3) - .5
    w2 = torch.rand(4, 1, 3, 3) - .5
    w3 = torch.rand(6, 4, 2, 3) - .5
    bias = torch.rand(4) - .5

    # snapshots may contain two data layers with the same name
    weights = 'layer { name: "data" type: "Data" }' * 2
    weights += weight_layer("conv0", "Convolution", w0, bias)
    weights += weight_layer("conv1", "Convolution", w1, bias)
    weights += weight_layer("conv2", "ConvolutionDepthwise", w2, bias)
    weights += weight_layer("conv3", "DepthwiseConvolution", w2, bias)
    weights += weight_layer("conv4", "Convolution", w2, bias)
    weights += weight_layer("rect", "Convolution", w3)

    # deconvolution weights
    d0 = torch.rand(4, 6, 3, 3) - .5
    d1 = torch.rand(4, 3, 3, 3) - .5
    d2 = torch.rand(4, 6, 2, 3) - .5
    d3 = torch.rand(4, 3, 2, 3) - .5
    b = torch.rand(6) - .5
    weights += weight_layer("deconv0", "Deconvolution", d0, b)
    weights += weight_layer("deconv1", "Deconvolution", d0, b)
    weights += weight_layer("deconv2", "Deconvolution", d1, b)
    weights += weight_layer("deconv3", "Deconvolution", w2, bias)
    weights += weight_layer("deconv4", "Deconvolution", d2)
    weights += weight_layer("deconv5", "Deconvolution", d2)
    weights += weight_layer("deconv6", "Deconvolution", d3)

    # reference inference
    y = F.conv2d(x, w0, bias, padding=1)
    z = F.conv2d(x, w1, bias, padding=1, groups=2)
    dw = F.conv2d(x, w2, bias, padding=1, groups=4)
    a = (
        torch.cat((y.relu(), x), 1),
        torch.cat((z.relu(), x), 1),
        torch.cat((dw.relu(), x), 1),
        torch.cat((dw.relu(), x), 1),
        torch.cat((dw.relu(), x), 1),
        F.conv2d(x, w3, stride=(2, 1), padding=(1, 2), dilation=2),

        F.conv_transpose2d(x, d0, b),
        F.conv_transpose2d(x, d0, b, stride=2, padding=1),
        F.conv_transpose2d(x, d1, b, stride=2, padding=1, groups=2),
        F.conv_transpose2d(x, w2, bias, groups=4),
        F.conv_transpose2d(x, d2, stride=(2, 1), padding=1),
        F.conv_transpose2d(x, d2, padding=(0, 1)),
        F.conv_transpose2d(x, d3, stride=(2, 1), padding=1, groups=2, dilation=2),
    )

    # save caffe
    weights = encode_weights(weights)
    save_caffe("test_caffe_conv_ops", prototxt, weights)

    # caffe to pnnx and ncnn
    import os
    if os.system("../../src/pnnx test_caffe_conv_ops.prototxt fp16=0") != 0:
        return False

    # pnnx inference
    import test_caffe_conv_ops_pnnx
    b = test_caffe_conv_ops_pnnx.test_inference()

    # ncnn inference
    import test_caffe_conv_ops_ncnn
    c = test_caffe_conv_ops_ncnn.test_inference()

    if len(a) != len(b) or len(a) != len(c):
        return False
    for a0, b0, c0 in zip(a, b, c):
        if a0.shape != b0.shape or a0.shape != c0.shape:
            return False
        if not torch.allclose(a0, b0, 1e-4, 1e-5) or not torch.allclose(a0, c0, 1e-4, 1e-5):
            return False

    # ncnn fp16 inference
    save_caffe("test_caffe_conv_ops_fp16", prototxt, weights)
    if os.system("../../src/pnnx test_caffe_conv_ops_fp16.prototxt fp16=1") != 0:
        return False

    import test_caffe_conv_ops_fp16_ncnn
    c = test_caffe_conv_ops_fp16_ncnn.test_inference()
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
