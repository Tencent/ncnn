# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch

from common import save_caffe

prototxt = """
input: "data" input_shape { dim: 1 dim: 4 dim: 3 dim: 2 }
input: "shared" input_shape { dim: 1 dim: 3 dim: 4 dim: 5 }
input: "identity" input_shape { dim: 1 dim: 3 dim: 4 dim: 5 }

layer { name: "signed" type: "Power" bottom: "data" top: "x" power_param { scale: 2 shift: -1 } }
layer { name: "split" type: "Split" bottom: "x" top: "left" top: "right" }
layer { name: "abs" type: "AbsVal" bottom: "left" top: "abs" }
layer { name: "power" type: "Power" bottom: "right" top: "power" power_param { power: 2 shift: 1 } }
layer { name: "log" type: "Log" bottom: "abs" top: "log" log_param { base: 2 shift: 1 } }
layer { name: "cat" type: "Concat" bottom: "log" bottom: "power" top: "cat" }
layer { name: "slice" type: "Slice" bottom: "cat" top: "a" top: "b" }
layer { name: "drop" type: "Dropout" bottom: "a" top: "a" }
layer { name: "cat_one" type: "Concat" bottom: "b" top: "out" }
layer { name: "slice_one" type: "Slice" bottom: "out" top: "out2" }

layer { name: "shared_input" type: "Split" bottom: "shared" top: "direct" top: "branch" }
layer { name: "shift" type: "Power" bottom: "branch" top: "shift" power_param { shift: -0.5 } }
layer { name: "relu" type: "ReLU" bottom: "shift" top: "y" }
layer { name: "shared_output" type: "Split" bottom: "y" top: "first" top: "second" }
layer { name: "identity" type: "Dropout" bottom: "identity" top: "output" }
"""

def test():
    torch.manual_seed(0)
    x = torch.rand(1, 4, 3, 2) * 2 - 1
    y = torch.rand(1, 3, 4, 5)
    z = torch.rand(1, 3, 4, 5)

    # reference inference
    a = (
        (x.abs() + 1).log2(),
        (x + 1).square(),
        y,
        (y - .5).relu(),
        (y - .5).relu(),
        z,
    )

    # save caffe
    save_caffe("test_caffe_graph", prototxt)

    # caffe to pnnx and ncnn
    import os
    if os.system("../../src/pnnx test_caffe_graph.prototxt fp16=0") != 0:
        return False

    # pnnx inference
    import test_caffe_graph_pnnx
    b = test_caffe_graph_pnnx.test_inference()

    # ncnn inference
    import test_caffe_graph_ncnn
    c = test_caffe_graph_ncnn.test_inference()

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
