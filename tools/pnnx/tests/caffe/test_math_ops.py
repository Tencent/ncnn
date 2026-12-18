# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn.functional as F

from common import save_caffe

prototxt = """
input: "data0" input_shape { dim: 1 dim: 4 dim: 6 dim: 8 }
input: "data1" input_shape { dim: 1 dim: 4 dim: 6 dim: 8 }

layer { name: "signed" type: "Power" bottom: "data0" top: "x" power_param { scale: 2 shift: -1 } }
layer { name: "positive" type: "Power" bottom: "data1" top: "positive" power_param { shift: 0.25 } }

layer { name: "exp0" type: "Exp" bottom: "x" top: "exp0" exp_param { base: -1.0 scale: 1.0 shift: 0.0 } }
layer { name: "exp1" type: "Exp" bottom: "x" top: "exp1" exp_param { base: 0.5 scale: 0.5 shift: 0.75 } }
layer { name: "exp2" type: "Exp" bottom: "x" top: "exp2" exp_param { base: 2.0 scale: 1.0 shift: 0.0 } }
layer { name: "log0" type: "Log" bottom: "positive" top: "log0" log_param { base: -1.0 scale: 1.0 shift: 0.0 } }
layer { name: "log1" type: "Log" bottom: "positive" top: "log1" log_param { base: 0.5 scale: 0.5 shift: 0.75 } }
layer { name: "log2" type: "Log" bottom: "positive" top: "log2" log_param { base: 2.0 scale: 1.0 shift: 0.0 } }

layer { name: "pow0" type: "Power" bottom: "x" top: "pow0" power_param { power: 0 scale: 1.0 shift: 0.0 } }
layer { name: "pow1" type: "Power" bottom: "x" top: "pow1" power_param { power: 1 scale: 1.0 shift: 0.0 } }
layer { name: "pow2" type: "Power" bottom: "x" top: "pow2" power_param { power: 1 scale: -0.5 shift: 0.25 } }
layer { name: "pow3" type: "Power" bottom: "x" top: "pow3" power_param { power: 2 scale: 1.0 shift: 0.0 } }
layer { name: "pow4" type: "Power" bottom: "x" top: "pow4" power_param { power: 3 scale: 0.5 shift: 1.0 } }
layer { name: "pow5" type: "Power" bottom: "x" top: "pow5" power_param { power: 4 scale: -0.5 shift: 0.25 } }
layer { name: "pow6" type: "Power" bottom: "x" top: "pow6" power_param { power: 5 scale: 0.0 shift: -2.0 } }
layer { name: "pow7" type: "Power" bottom: "x" top: "pow7" power_param { power: -1 scale: 1.0 shift: 0.0 } }
layer { name: "pow8" type: "Power" bottom: "x" top: "pow8" power_param { power: -2 scale: 0.5 shift: 1.0 } }
layer { name: "pow9" type: "Power" bottom: "x" top: "pow9" power_param { power: -3 scale: 0.5 shift: 1.0 } }
layer { name: "pow10" type: "Power" bottom: "positive" top: "pow10" power_param { power: 0.5 scale: 1.0 shift: 0.0 } }
layer { name: "pow11" type: "Power" bottom: "positive" top: "pow11" power_param { power: 1.5 scale: 0.5 shift: 1.0 } }
layer { name: "pow12" type: "Power" bottom: "positive" top: "pow12" power_param { power: -0.5 scale: 1.0 shift: 0.0 } }

layer { name: "relu" type: "ReLU" bottom: "x" top: "relu" }
layer { name: "negative" type: "Power" bottom: "x" top: "negative" power_param { scale: -1 } }
layer { name: "sum0" type: "Eltwise" bottom: "x" top: "sum0" eltwise_param { operation: SUM coeff: -0.5 } }
layer { name: "prod0" type: "Eltwise" bottom: "x" top: "prod0" eltwise_param { operation: PROD } }
layer { name: "max0" type: "Eltwise" bottom: "x" top: "max0" eltwise_param { operation: MAX } }
layer { name: "sum1" type: "Eltwise" bottom: "x" bottom: "relu" top: "sum1"
    eltwise_param { operation: SUM coeff: 0.25 coeff: 1.5 } }
layer { name: "prod1" type: "Eltwise" bottom: "x" bottom: "relu" top: "prod1" eltwise_param { operation: PROD } }
layer { name: "max1" type: "Eltwise" bottom: "x" bottom: "relu" top: "max1" eltwise_param { operation: MAX } }
layer { name: "sum2" type: "Eltwise" bottom: "x" bottom: "relu" bottom: "negative" top: "sum2"
    eltwise_param { operation: SUM coeff: 0.25 coeff: -0.5 coeff: 1.5 } }
layer { name: "prod2" type: "Eltwise" bottom: "x" bottom: "relu" bottom: "negative" top: "prod2"
    eltwise_param { operation: PROD } }
layer { name: "max2" type: "Eltwise" bottom: "x" bottom: "relu" bottom: "negative" top: "max2" eltwise_param { operation: MAX } }

layer { name: "weighted" type: "Eltwise" bottom: "data0" bottom: "data1" top: "weighted"
    eltwise_param { operation: SUM coeff: 0.25 coeff: 0.75 } }
layer { name: "exp" type: "Exp" bottom: "weighted" top: "exponential" exp_param { base: 2 scale: 0.5 shift: 0.25 } }
layer { name: "log" type: "Log" bottom: "exponential" top: "logarithm" log_param { base: 2 scale: 0.5 shift: 1 } }
layer { name: "pool" type: "Pooling" bottom: "logarithm" top: "pooled" pooling_param { pool: AVE kernel_size: 2 stride: 2 } }
layer { name: "flatten" type: "Flatten" bottom: "pooled" top: "flat" flatten_param { axis: 1 } }

layer { name: "exp_first" type: "Exp" bottom: "data0" top: "stage" exp_param { base: 2 scale: 0.5 } }
layer { name: "exp_second" type: "Exp" bottom: "stage" top: "stage" exp_param { base: 0.5 scale: 0.25 shift: 0.1 } }
layer { name: "log_first" type: "Log" bottom: "stage" top: "logged" log_param { scale: 0.5 shift: 1 } }
layer { name: "log_second" type: "Log" bottom: "logged" top: "logged" log_param { base: 2 shift: 1 } }
layer { name: "square" type: "Power" bottom: "logged" top: "powered" power_param { power: 2 scale: 0.5 shift: 1 } }
layer { name: "cube" type: "Power" bottom: "powered" top: "powered" power_param { power: 3 scale: 0.25 shift: 0.5 } }
layer { name: "merge" type: "Eltwise" bottom: "powered" bottom: "stage" top: "out"
    eltwise_param { operation: SUM coeff: 0.25 coeff: 0.75 } }
"""

def test():
    torch.manual_seed(0)
    first = torch.rand(1, 4, 6, 8)
    second = torch.rand(1, 4, 6, 8)

    # reference inference
    x = first * 2 - 1
    y = second + .25
    weighted = first * .25 + second * .75
    exponential = torch.pow(2., weighted * .5 + .25)
    logarithm = torch.log2(exponential * .5 + 1.)

    stage = torch.pow(.5, torch.pow(2., first * .5) * .25 + .1)
    logged = torch.log2(torch.log(stage * .5 + 1.) + 1.)
    powered = ((logged * .5 + 1.).square() * .25 + .5).pow(3)
    a = (
        x.exp(),
        .5 ** (x * .5 + .75),
        2. ** x,
        y.log(),
        -(y * .5 + .75).log2(),
        y.log2(),

        torch.ones_like(x),
        x,
        x * -.5 + .25,
        x.square(),
        (x * .5 + 1).pow(3),
        (x * -.5 + .25).pow(4),
        torch.full_like(x, -32.),
        x.reciprocal(),
        (x * .5 + 1).pow(-2),
        (x * .5 + 1).pow(-3),
        y.sqrt(),
        (y * .5 + 1).pow(1.5),
        y.rsqrt(),

        x * -.5, x, x,
        x * .25 + x.relu() * 1.5, x * x.relu(), torch.maximum(x, x.relu()),
        x * .25 - x.relu() * .5 - x * 1.5, x * x.relu() * (-x), x.abs(),

        F.avg_pool2d(logarithm, 2, 2).flatten(1),
        powered * .25 + stage * .75,
    )

    # save caffe
    save_caffe("test_caffe_math_ops", prototxt)

    # caffe to pnnx and ncnn
    import os
    if os.system("../../src/pnnx test_caffe_math_ops.prototxt fp16=0") != 0:
        return False

    # pnnx inference
    import test_caffe_math_ops_pnnx
    b = test_caffe_math_ops_pnnx.test_inference()

    # ncnn inference
    import test_caffe_math_ops_ncnn
    c = test_caffe_math_ops_ncnn.test_inference()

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
