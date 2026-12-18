# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn.functional as F

from common import save_caffe

prototxt = """
input: "data0" input_shape { dim: 1 dim: 3 dim: 4 dim: 5 }
input: "data1" input_shape { dim: 7 }

layer { name: "signed" type: "Power" bottom: "data0" top: "x" power_param { scale: 2 shift: -1 } }
layer { name: "vector" type: "Power" bottom: "data1" top: "y" power_param { scale: 2 shift: -1 } }

layer { name: "default" type: "Reduction" bottom: "x" top: "default" }
layer { name: "sum0" type: "Reduction" bottom: "x" top: "sum0" reduction_param { operation: SUM axis: 1 coeff: -0.25 } }
layer { name: "sum1" type: "Reduction" bottom: "x" top: "sum1" reduction_param { operation: SUM axis: -1 coeff: 1.0 } }
layer { name: "sum_vector" type: "Reduction" bottom: "y" top: "sum_vector"
    reduction_param { operation: SUM axis: -1 coeff: 0.5 } }
layer { name: "asum0" type: "Reduction" bottom: "x" top: "asum0" reduction_param { operation: ASUM axis: 0 coeff: 1.0 } }
layer { name: "asum1" type: "Reduction" bottom: "x" top: "asum1" reduction_param { operation: ASUM axis: 2 coeff: -0.25 } }
layer { name: "asum_vector" type: "Reduction" bottom: "y" top: "asum_vector"
    reduction_param { operation: ASUM axis: -1 coeff: 0.5 } }
layer { name: "sumsq0" type: "Reduction" bottom: "x" top: "sumsq0" reduction_param { operation: SUMSQ axis: 1 coeff: -0.25 } }
layer { name: "sumsq1" type: "Reduction" bottom: "x" top: "sumsq1" reduction_param { operation: SUMSQ axis: -1 coeff: 1.0 } }
layer { name: "sumsq_vector" type: "Reduction" bottom: "y" top: "sumsq_vector"
    reduction_param { operation: SUMSQ axis: -1 coeff: 0.5 } }
layer { name: "mean0" type: "Reduction" bottom: "x" top: "mean0" reduction_param { operation: MEAN axis: 0 coeff: -0.25 } }
layer { name: "mean1" type: "Reduction" bottom: "x" top: "mean1" reduction_param { operation: MEAN axis: 2 coeff: 1.0 } }
layer { name: "mean_vector" type: "Reduction" bottom: "y" top: "mean_vector"
    reduction_param { operation: MEAN axis: -1 coeff: 0.5 } }

layer { name: "reduced0" type: "Reduction" bottom: "data0" top: "reduced0" reduction_param { coeff: -0.01 } }
layer { name: "relu0" type: "ReLU" bottom: "reduced0" top: "relu0" }
layer { name: "sigmoid" type: "Sigmoid" bottom: "reduced0" top: "sigmoid" }
layer { name: "tanh" type: "TanH" bottom: "reduced0" top: "tanh" }
layer { name: "abs" type: "AbsVal" bottom: "reduced0" top: "abs" }
layer { name: "elu" type: "ELU" bottom: "reduced0" top: "elu" }
layer { name: "relu6" type: "ReLU6" bottom: "reduced0" top: "relu6" }
layer { name: "square" type: "Power" bottom: "reduced0" top: "square" power_param { power: 2 scale: 0.5 shift: 1 } }
layer { name: "sqrt" type: "Power" bottom: "reduced0" top: "sqrt" power_param { power: 0.5 scale: 0.5 shift: 1 } }
layer { name: "exp" type: "Exp" bottom: "reduced0" top: "exp" }
layer { name: "log" type: "Log" bottom: "reduced0" top: "log" log_param { shift: 1 } }
layer { name: "bnll" type: "BNLL" bottom: "reduced0" top: "bnll" }
layer { name: "threshold0" type: "Threshold" bottom: "reduced0" top: "threshold0" threshold_param { threshold: 0 } }
layer { name: "drop" type: "Dropout" bottom: "reduced0" top: "drop" }

layer { name: "reduced1" type: "Reduction" bottom: "data0" top: "reduced1" reduction_param { coeff: 0.01 } }
layer { name: "relu1" type: "ReLU" bottom: "reduced1" top: "relu1" }
layer { name: "threshold1" type: "Threshold" bottom: "reduced1" top: "threshold1" threshold_param { threshold: 0 } }

layer { name: "sum" type: "Reduction" bottom: "x" top: "sum" }
layer { name: "relu" type: "ReLU" bottom: "sum" top: "positive" }
layer { name: "split" type: "Split" bottom: "positive" top: "a" top: "b" }
layer { name: "dropout" type: "Dropout" bottom: "a" top: "c" }
layer { name: "add" type: "Eltwise" bottom: "b" bottom: "c" top: "out" }
"""

def test():
    torch.manual_seed(0)
    data = torch.rand(1, 3, 4, 5)
    x = data * 2 - 1
    y = torch.rand(7) * 2 - 1

    # reference inference
    # a scalar has a known rank even when its shape is empty
    s = data.sum() * -.01
    t = data.sum() * .01
    a = (
        x.sum(),
        x.sum((1, 2, 3)) * -.25,
        x.sum(-1),
        y.sum() * .5,
        x.abs().sum(),
        x.abs().sum((2, 3)) * -.25,
        y.abs().sum() * .5,
        x.square().sum((1, 2, 3)) * -.25,
        x.square().sum(-1),
        y.square().sum() * .5,
        x.mean() * -.25,
        x.mean((2, 3)),
        y.mean() * .5,

        s.relu(),
        s.sigmoid(),
        s.tanh(),
        s.abs(),
        F.elu(s),
        F.relu6(s),
        (s * .5 + 1).square(),
        (s * .5 + 1).sqrt(),
        s.exp(),
        (s + 1).log(),
        F.softplus(s),
        (s > 0).float(),
        s,

        t.relu(),
        (t > 0).float(),
        x.sum().relu() * 2,
    )

    # save caffe
    save_caffe("test_caffe_reduction", prototxt)

    # caffe to pnnx and ncnn
    import os
    if os.system("../../src/pnnx test_caffe_reduction.prototxt fp16=0") != 0:
        return False

    # pnnx inference
    import test_caffe_reduction_pnnx
    b = test_caffe_reduction_pnnx.test_inference()

    # ncnn inference
    import test_caffe_reduction_ncnn
    c = test_caffe_reduction_ncnn.test_inference()

    if len(a) != len(b) or len(a) != len(c):
        return False
    for a0, b0, c0 in zip(a, b, c):
        if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-5):
            return False
        # ncnn stores a scalar in a one-element mat and may restore a batch axis
        if a0.ndim <= 1 and c0.shape in ((1,), (1, 1)):
            c0 = c0.reshape_as(a0)
        if a0.shape != c0.shape or not torch.allclose(a0, c0, 1e-4, 1e-5):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
