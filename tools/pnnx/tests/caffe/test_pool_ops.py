# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import math

import torch
import torch.nn.functional as F

from common import save_caffe

prototxt = """
input: "data0" input_shape { dim: 1 dim: 4 dim: 7 dim: 8 }
input: "data1" input_shape { dim: 1 dim: 4 dim: 8 dim: 7 }
input: "data2" input_shape { dim: 1 dim: 4 dim: 5 dim: 6 }
input: "data3" input_shape { dim: 1 dim: 4 dim: 8 dim: 8 }
input: "data4" input_shape { dim: 1 dim: 1 dim: 4 dim: 4 }
input: "data5" input_shape { dim: 1 dim: 2 dim: 4 dim: 5 }
input: "data6" input_shape { dim: 1 dim: 2 dim: 5 dim: 4 }

layer { name: "signed0" type: "Power" bottom: "data0" top: "x0" power_param { scale: 2 shift: -1 } }
layer { name: "signed1" type: "Power" bottom: "data1" top: "x1" power_param { scale: 2 shift: -1 } }
layer { name: "signed2" type: "Power" bottom: "data2" top: "x2" power_param { scale: 2 shift: -1 } }
layer { name: "signed3" type: "Power" bottom: "data3" top: "x3" power_param { scale: 2 shift: -1 } }
layer { name: "signed4" type: "Power" bottom: "data4" top: "x4" power_param { scale: 2 shift: -1 } }
layer { name: "signed5" type: "Power" bottom: "data5" top: "x5" power_param { scale: 2 shift: -1 } }
layer { name: "signed6" type: "Power" bottom: "data6" top: "x6" power_param { scale: 2 shift: -1 } }

layer { name: "max_ceil" type: "Pooling" bottom: "x0" top: "max_ceil"
    pooling_param { pool: MAX kernel_size: 3 stride: 2 round_mode: CEIL } }
layer { name: "max_floor" type: "Pooling" bottom: "x0" top: "max_floor"
    pooling_param { pool: MAX kernel_size: 3 stride: 2 round_mode: FLOOR } }
layer { name: "global_max" type: "Pooling" bottom: "x0" top: "global_max" pooling_param { pool: MAX global_pooling: true } }
layer { name: "pad_max0" type: "Pooling" bottom: "x0" top: "pad_max0" pooling_param { pool: MAX kernel_size: 3 stride: 2 pad: 1 } }
layer { name: "pad_max1" type: "Pooling" bottom: "x1" top: "pad_max1" pooling_param { pool: MAX kernel_size: 3 stride: 2 pad: 1 } }
layer { name: "rect_max0" type: "Pooling" bottom: "x0" top: "rect_max0"
    pooling_param { pool: MAX kernel_h: 2 kernel_w: 3 stride_h: 2 stride_w: 3 pad_h: 0 pad_w: 1 } }
layer { name: "rect_max1" type: "Pooling" bottom: "x3" top: "rect_max1"
    pooling_param { pool: MAX kernel_h: 2 kernel_w: 3 stride_h: 5 stride_w: 3 pad_h: 0 pad_w: 1 } }

layer { name: "avg_ceil" type: "Pooling" bottom: "x0" top: "avg_ceil"
    pooling_param { pool: AVE kernel_size: 3 stride: 2 round_mode: CEIL } }
layer { name: "avg_floor" type: "Pooling" bottom: "x0" top: "avg_floor"
    pooling_param { pool: AVE kernel_size: 3 stride: 2 round_mode: FLOOR } }
layer { name: "global_avg" type: "Pooling" bottom: "x0" top: "global_avg" pooling_param { pool: AVE global_pooling: true } }
layer { name: "pad_avg0" type: "Pooling" bottom: "x0" top: "pad_avg0" pooling_param { pool: AVE kernel_size: 3 stride: 2 pad: 1 } }
layer { name: "pad_avg1" type: "Pooling" bottom: "x1" top: "pad_avg1" pooling_param { pool: AVE kernel_size: 3 stride: 2 pad: 1 } }
layer { name: "rect_avg0" type: "Pooling" bottom: "x0" top: "rect_avg0"
    pooling_param { pool: AVE kernel_h: 2 kernel_w: 3 stride_h: 2 stride_w: 3 pad_h: 0 pad_w: 1 } }
layer { name: "rect_avg1" type: "Pooling" bottom: "x3" top: "rect_avg1"
    pooling_param { pool: AVE kernel_h: 2 kernel_w: 3 stride_h: 5 stride_w: 3 pad_h: 0 pad_w: 1 } }

layer { name: "pad" type: "Pooling" bottom: "x2" top: "pad" pooling_param { pool: MAX kernel_size: 3 stride: 2 pad: 2 } }
layer { name: "tail4_0" type: "Pooling" bottom: "x4" top: "tail4_0" pooling_param { pool: MAX kernel_size: 1 stride: 2 } }
layer { name: "tail4_1" type: "Pooling" bottom: "x4" top: "tail4_1" pooling_param { pool: MAX kernel_size: 1 stride: 2 } }
layer { name: "flat4" type: "Flatten" bottom: "tail4_1" top: "flat4" }
layer { name: "tail5_0" type: "Pooling" bottom: "x5" top: "tail5_0" pooling_param { pool: MAX kernel_size: 1 stride: 2 } }
layer { name: "tail5_1" type: "Pooling" bottom: "x5" top: "tail5_1" pooling_param { pool: MAX kernel_size: 1 stride: 2 } }
layer { name: "flat5" type: "Flatten" bottom: "tail5_1" top: "flat5" }
layer { name: "tail6_0" type: "Pooling" bottom: "x6" top: "tail6_0" pooling_param { pool: MAX kernel_size: 1 stride: 2 } }
layer { name: "tail6_1" type: "Pooling" bottom: "x6" top: "tail6_1" pooling_param { pool: MAX kernel_size: 1 stride: 2 } }
layer { name: "flat6" type: "Flatten" bottom: "tail6_1" top: "flat6" }
"""

def caffe_pool(x, average, kernel=3, stride=2, pad=1):
    # only declared padding contributes to the average divisor
    height, width = x.shape[-2:]
    kh, kw = (kernel, kernel) if isinstance(kernel, int) else kernel
    sh, sw = (stride, stride) if isinstance(stride, int) else stride
    ph, pw = (pad, pad) if isinstance(pad, int) else pad
    oh = math.ceil((height + 2 * ph - kh) / sh) + 1
    ow = math.ceil((width + 2 * pw - kw) / sw) + 1
    if (ph or pw) and (oh - 1) * sh >= height + ph:
        oh -= 1
    if (ph or pw) and (ow - 1) * sw >= width + pw:
        ow -= 1
    result = torch.empty(*x.shape[:2], oh, ow)
    for h in range(oh):
        for w in range(ow):
            hs, ws = h * sh - ph, w * sw - pw
            he, we = min(hs + kh, height + ph), min(ws + kw, width + pw)
            divisor = (he - hs) * (we - ws)
            window = x[..., max(hs, 0):min(he, height), max(ws, 0):min(we, width)]
            if not average and window.numel() == 0:
                result[..., h, w] = -torch.finfo(x.dtype).max
            else:
                result[..., h, w] = window.sum((-2, -1)) / divisor if average else window.amax((-2, -1))
    return result

def test():
    torch.manual_seed(0)
    x0 = torch.rand(1, 4, 7, 8) * 2 - 1
    x1 = torch.rand(1, 4, 8, 7) * 2 - 1
    x2 = torch.rand(1, 4, 5, 6) * 2 - 1
    x3 = torch.rand(1, 4, 8, 8) * 2 - 1
    x4 = torch.rand(1, 1, 4, 4) * 2 - 1
    x5 = torch.rand(1, 2, 4, 5) * 2 - 1
    x6 = torch.rand(1, 2, 5, 4) * 2 - 1

    # reference inference
    # caffe keeps empty trailing windows when stride exceeds kernel size
    y4 = caffe_pool(x4, False, 1, 2, 0)
    y5 = caffe_pool(x5, False, 1, 2, 0)
    y6 = caffe_pool(x6, False, 1, 2, 0)
    a = (
        F.max_pool2d(x0, 3, 2, ceil_mode=True),
        F.max_pool2d(x0, 3, 2),
        F.max_pool2d(x0, (7, 8)),
        caffe_pool(x0, False),
        caffe_pool(x1, False),
        caffe_pool(x0, False, (2, 3), (2, 3), (0, 1)),
        caffe_pool(x3, False, (2, 3), (5, 3), (0, 1)),

        F.avg_pool2d(x0, 3, 2, ceil_mode=True),
        F.avg_pool2d(x0, 3, 2),
        F.avg_pool2d(x0, (7, 8)),
        caffe_pool(x0, True),
        caffe_pool(x1, True),
        caffe_pool(x0, True, (2, 3), (2, 3), (0, 1)),
        caffe_pool(x3, True, (2, 3), (5, 3), (0, 1)),

        caffe_pool(x2, False, pad=2),
        y4, y4.flatten(1),
        y5, y5.flatten(1),
        y6, y6.flatten(1),
    )

    # save caffe
    save_caffe("test_caffe_pool_ops", prototxt)

    # caffe to pnnx and ncnn
    import os
    if os.system("../../src/pnnx test_caffe_pool_ops.prototxt fp16=0") != 0:
        return False

    # pnnx inference
    import test_caffe_pool_ops_pnnx
    b = test_caffe_pool_ops_pnnx.test_inference()

    # ncnn inference
    import test_caffe_pool_ops_ncnn
    c = test_caffe_pool_ops_ncnn.test_inference()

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
