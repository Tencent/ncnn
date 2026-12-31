# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn.functional as F

from common import save_caffe

prototxt = """
input: "data" input_shape { dim: 1 dim: 4 dim: 7 dim: 8 }
layer { name: "signed" type: "Power" bottom: "data" top: "x" power_param { scale: 16 shift: -8 } }

layer { name: "relu_default" type: "ReLU" bottom: "x" top: "relu_default" }
layer { name: "relu_zero_slope" type: "ReLU" bottom: "x" top: "relu_zero_slope" relu_param { negative_slope: 0 engine: CAFFE } }
layer { name: "relu_leaky" type: "ReLU" bottom: "x" top: "relu_leaky" relu_param { negative_slope: 0.2 engine: CAFFE } }
layer { name: "elu_default" type: "ELU" bottom: "x" top: "elu_default" }
layer { name: "elu" type: "ELU" bottom: "x" top: "elu" elu_param { alpha: 0.3 } }
layer { name: "relu6" type: "ReLU6" bottom: "x" top: "relu6" }
layer { name: "abs" type: "AbsVal" bottom: "x" top: "abs" }
layer { name: "sigmoid" type: "Sigmoid" bottom: "x" top: "sigmoid" }
layer { name: "tanh" type: "TanH" bottom: "x" top: "tanh" }
layer { name: "sigmoid_engine" type: "Sigmoid" bottom: "x" top: "sigmoid_engine" sigmoid_param { engine: CAFFE } }
layer { name: "tanh_engine" type: "TanH" bottom: "x" top: "tanh_engine" tanh_param { engine: CAFFE } }

layer { name: "softmax_default" type: "Softmax" bottom: "x" top: "softmax_default" }
layer { name: "softmax_engine" type: "Softmax" bottom: "x" top: "softmax_engine" softmax_param { axis: 2 engine: CAFFE } }
layer { name: "softmax_parameter_scope" type: "Softmax" bottom: "x" top: "softmax_parameter_scope"
    softmax_param { axis: 2 }
    concat_param { axis: 1 }
    slice_param { slice_dim: 3 } }
layer { name: "softmax_negative_axis" type: "Softmax" bottom: "x" top: "softmax_negative_axis" softmax_param { axis: -1 } }

layer { name: "bnll" type: "BNLL" bottom: "x" top: "bnll" }
layer { name: "large" type: "Power" bottom: "x" top: "large" power_param { scale: 12.5 } }
layer { name: "bnll_large" type: "BNLL" bottom: "large" top: "bnll_large" }
layer { name: "threshold" type: "Threshold" bottom: "x" top: "threshold" threshold_param { threshold: 0.2 } }
layer { name: "clip0" type: "ReLU" bottom: "x" top: "clip0" }
layer { name: "shift0" type: "Power" bottom: "clip0" top: "shift0" power_param { shift: 0.0 } }
layer { name: "boundary0" type: "Threshold" bottom: "shift0" top: "boundary0" threshold_param { threshold: 0.0 } }
layer { name: "clip1" type: "ReLU" bottom: "x" top: "clip1" }
layer { name: "shift1" type: "Power" bottom: "clip1" top: "shift1" power_param { shift: 0.25 } }
layer { name: "boundary1" type: "Threshold" bottom: "shift1" top: "boundary1" threshold_param { threshold: 0.25 } }

layer { name: "softplus_first" type: "BNLL" bottom: "x" top: "soft" }
layer { name: "softplus_second" type: "BNLL" bottom: "soft" top: "soft" }
layer { name: "threshold_first" type: "Threshold" bottom: "soft" top: "mask" threshold_param { threshold: 1 } }
layer { name: "threshold_second" type: "Threshold" bottom: "mask" top: "mask" threshold_param { threshold: 0.5 } }
layer { name: "multiply" type: "Eltwise" bottom: "soft" bottom: "mask" top: "masked" eltwise_param { operation: PROD } }
layer { name: "flatten" type: "Flatten" bottom: "masked" top: "out" flatten_param { axis: 1 } }
"""

def test():
    torch.manual_seed(0)
    x = torch.rand(1, 4, 7, 8) * 16 - 8

    # reference inference
    soft = F.softplus(F.softplus(x))
    mask = ((soft > 1.).float() > .5).float()
    a = (
        F.relu(x),
        F.relu(x),
        F.leaky_relu(x, .2),
        F.elu(x),
        F.elu(x, .3),
        F.relu6(x),
        x.abs(),
        x.sigmoid(),
        x.tanh(),
        x.sigmoid(),
        x.tanh(),

        F.softmax(x, dim=1),
        F.softmax(x, dim=2),
        F.softmax(x, dim=2),
        F.softmax(x, dim=-1),

        F.softplus(x),
        F.softplus(x * 12.5),
        (x > .2).float(),
        (x > 0).float(),
        (x > 0).float(),
        (soft * mask).flatten(1),
    )

    # save caffe
    save_caffe("test_caffe_activation_ops", prototxt)

    # caffe to pnnx and ncnn
    import os
    if os.system("../../src/pnnx test_caffe_activation_ops.prototxt fp16=0") != 0:
        return False

    # pnnx inference
    import test_caffe_activation_ops_pnnx
    b = test_caffe_activation_ops_pnnx.test_inference()

    # ncnn inference
    import test_caffe_activation_ops_ncnn
    c = test_caffe_activation_ops_ncnn.test_inference()

    if len(a) != len(b) or len(a) != len(c):
        return False
    for a0, b0, c0 in zip(a, b, c):
        if a0.shape != b0.shape or a0.shape != c0.shape:
            return False
        if not torch.allclose(a0, b0, 1e-4, 1e-5) or not torch.allclose(a0, c0, 1e-4, 1e-5):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
