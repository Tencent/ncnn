# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn.functional as F

from common import save_caffe

prototxt = """
input: "data0" input_shape { dim: 1 dim: 3 dim: 2 dim: 4 }
input: "data1" input_shape { dim: 1 dim: 1 dim: 1 dim: 1 }

layer { name: "signed0" type: "Power" bottom: "data0" top: "x0" power_param { scale: 3 shift: -1.2 } }
layer { name: "signed1" type: "Power" bottom: "data1" top: "x1" power_param { scale: 3 shift: -1.2 } }

layer { name: "default" type: "LRN" bottom: "x0" top: "default" lrn_param { local_size: 3 alpha: 0.2 beta: 0.75 } }
layer { name: "lrn0" type: "LRN" bottom: "x0" top: "lrn0"
    lrn_param { norm_region: ACROSS_CHANNELS local_size: 1 alpha: 0.3 beta: 0.75 k: 1.0 } }
layer { name: "lrn1" type: "LRN" bottom: "x0" top: "lrn1"
    lrn_param { norm_region: ACROSS_CHANNELS local_size: 3 alpha: 1.0 beta: 0.5 k: 2.5 } }
layer { name: "lrn2" type: "LRN" bottom: "x1" top: "lrn2"
    lrn_param { norm_region: ACROSS_CHANNELS local_size: 5 alpha: 0.0 beta: 1.2 k: 3.0 } }
layer { name: "lrn3" type: "LRN" bottom: "x0" top: "lrn3"
    lrn_param { norm_region: WITHIN_CHANNEL local_size: 1 alpha: 0.3 beta: 0.75 k: 1.0 } }
layer { name: "lrn4" type: "LRN" bottom: "x0" top: "lrn4"
    lrn_param { norm_region: WITHIN_CHANNEL local_size: 3 alpha: 1.0 beta: 0.5 k: 2.5 } }
layer { name: "lrn5" type: "LRN" bottom: "x1" top: "lrn5"
    lrn_param { norm_region: WITHIN_CHANNEL local_size: 5 alpha: 0.3 beta: 0.75 k: 1.0 } }
layer { name: "lrn6" type: "LRN" bottom: "x0" top: "lrn6"
    lrn_param { norm_region: WITHIN_CHANNEL local_size: 5 alpha: 0.0 beta: 1.2 k: 3.0 } }
"""

def within_channel(x, size, alpha, beta):
    # only across-channel normalization uses k
    mean = F.avg_pool2d(x.square(), size, 1, size // 2)
    return x * (1. + alpha * mean).pow(-beta)

def test():
    torch.manual_seed(0)
    x = torch.rand(1, 3, 2, 4) * 3 - 1.2
    y = torch.rand(1, 1, 1, 1) * 3 - 1.2

    # reference inference
    a = (
        F.local_response_norm(x, 3, alpha=.2),
        F.local_response_norm(x, 1, alpha=.3),
        F.local_response_norm(x, 3, alpha=1., beta=.5, k=2.5),
        F.local_response_norm(y, 5, alpha=0., beta=1.2, k=3.),
        within_channel(x, 1, .3, .75),
        within_channel(x, 3, 1., .5),
        within_channel(y, 5, .3, .75),
        x,
    )

    # save caffe
    save_caffe("test_caffe_lrn", prototxt)

    # caffe to pnnx and ncnn
    import os
    if os.system("../../src/pnnx test_caffe_lrn.prototxt fp16=0") != 0:
        return False

    # pnnx inference
    import test_caffe_lrn_pnnx
    b = test_caffe_lrn_pnnx.test_inference()

    # ncnn inference
    import test_caffe_lrn_ncnn
    c = test_caffe_lrn_ncnn.test_inference()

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
