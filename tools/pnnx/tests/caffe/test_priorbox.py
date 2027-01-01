# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import math

import torch

from common import save_caffe

prototxt = """
input: "x" input_shape { dim: 1 dim: 1 dim: 1 dim: 1 }
input: "image" input_shape { dim: 1 dim: 3 dim: 10 dim: 10 }
input: "grid" input_shape { dim: 1 dim: 1 dim: 2 dim: 3 }
input: "rect" input_shape { dim: 1 dim: 3 dim: 6 dim: 12 }

layer { name: "prior0" type: "PriorBox" bottom: "x" bottom: "image" top: "prior0"
    prior_box_param { min_size: 2 variance: 0.1 } }
layer { name: "prior1" type: "PriorBox" bottom: "grid" bottom: "rect" top: "prior1"
    prior_box_param { min_size: 2 min_size: 4 max_size: 3 max_size: 5 } }
layer { name: "prior2" type: "PriorBox" bottom: "grid" bottom: "rect" top: "prior2"
    prior_box_param { min_size: 2 aspect_ratio: 2 flip: false } }
layer { name: "prior3" type: "PriorBox" bottom: "grid" bottom: "rect" top: "prior3"
    prior_box_param { min_size: 2 aspect_ratio: 2 flip: true } }
layer { name: "prior4" type: "PriorBox" bottom: "grid" bottom: "rect" top: "prior4"
    prior_box_param { min_size: 2 aspect_ratio: 1 aspect_ratio: 2 aspect_ratio: 2 aspect_ratio: 0.5 } }
layer { name: "prior5" type: "PriorBox" bottom: "grid" bottom: "rect" top: "prior5"
    prior_box_param { min_size: 20 img_size: 10 step: 4 offset: 0 clip: true variance: 0.2 } }
layer { name: "prior6" type: "PriorBox" bottom: "grid" bottom: "rect" top: "prior6"
    prior_box_param { min_size: 2 img_h: 8 img_w: 20 step_h: 2 step_w: 3 offset: 0.25
        variance: 0.1 variance: 0.2 variance: 0.3 variance: 0.4 } }
"""

def priorbox(sizes, image=(6, 12), step=(3, 4), offset=.5, variance=(.1,) * 4):
    boxes = []
    for row in range(2):
        for col in range(3):
            cx = (col + offset) * step[1]
            cy = (row + offset) * step[0]
            for w, h in sizes:
                boxes.extend([(cx - w / 2) / image[1], (cy - h / 2) / image[0],
                              (cx + w / 2) / image[1], (cy + h / 2) / image[0]])
    return torch.tensor([[boxes, variance * (len(boxes) // 4)]])

def test():
    torch.manual_seed(0)

    # reference inference
    square = (2., 2.)
    wide = (2 * math.sqrt(2), math.sqrt(2))
    tall = (math.sqrt(2), 2 * math.sqrt(2))
    flipped = priorbox([square, wide, tall])
    a = (
        torch.tensor([[[.4, .4, .6, .6], [.1, .1, .1, .1]]]),
        priorbox([square, (math.sqrt(6), math.sqrt(6)), (4., 4.), (math.sqrt(20), math.sqrt(20))]),
        priorbox([square, wide]),
        flipped,
        flipped,
        priorbox([(20., 20.)], (10, 10), (4, 4), 0., [.2] * 4).clamp(0, 1),
        priorbox([square], (8, 20), (2, 3), .25, [.1, .2, .3, .4]),
    )

    # save caffe
    save_caffe("test_caffe_priorbox", prototxt)

    # caffe to pnnx and ncnn
    import os
    if os.system("../../src/pnnx test_caffe_priorbox.prototxt fp16=0") != 0:
        return False

    # pnnx inference
    import test_caffe_priorbox_pnnx
    b = test_caffe_priorbox_pnnx.test_inference()

    # ncnn inference
    import test_caffe_priorbox_ncnn
    c = test_caffe_priorbox_ncnn.test_inference()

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
