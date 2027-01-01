# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import math
from unittest import mock

import torch

from common import save_caffe

prototxt = """
input: "x" input_shape { dim: 1 dim: 7 dim: 1 dim: 1 }
input: "y" input_shape { dim: 1 dim: 7 dim: 1 dim: 1 }

layer { name: "yolo0" type: "YoloDetectionOutput" bottom: "x" top: "out0"
    yolo_detection_output_param { num_classes: 2 num_box: 1 confidence_threshold: 0.1 nms_threshold: 0.3
        biases: 0.4 biases: 0.2 } }
layer { name: "yolo1" type: "YoloDetectionOutput" bottom: "x" bottom: "y" top: "out1"
    yolo_detection_output_param { num_classes: 2 num_box: 1 confidence_threshold: 0.1 nms_threshold: 0.3
        biases: 0.4 biases: 0.2 } }
layer { name: "yolo2" type: "Yolov3DetectionOutput" bottom: "x" top: "out2"
    yolov3_detection_output_param { num_classes: 2 num_box: 1 confidence_threshold: 0.1 nms_threshold: 0.3
        biases: 4 biases: 2 mask: 0 anchors_scale: 10 } }
layer { name: "yolo3" type: "Yolov3DetectionOutput" bottom: "x" bottom: "y" top: "out3"
    yolov3_detection_output_param { num_classes: 2 num_box: 1 confidence_threshold: 0.1 nms_threshold: 0.3
        biases: 4 biases: 2 mask: 0 anchors_scale: 10 mask: 0 anchors_scale: 10 } }
"""

def test():
    x = torch.zeros(1, 7, 1, 1)
    y = torch.zeros_like(x)
    y[0, 4, 0, 0] = 2.
    y[0, 6, 0, 0] = 2.

    # reference inference
    # the second head predicts the same box with a higher score for another class
    score = 1 / (1 + math.exp(-2)) ** 2
    score_v3 = 1 / (1 + math.exp(-2) * (1 + math.exp(-2)))
    a = (
        torch.tensor([[1., .25, .3, .4, .7, .6]]),
        torch.tensor([[2., score, .3, .4, .7, .6]]),
        torch.tensor([[1., 1. / 3, .3, .4, .7, .6]]),
        torch.tensor([[2., score_v3, .3, .4, .7, .6]]),
    )

    # save caffe
    save_caffe("test_caffe_yolo", prototxt)

    # caffe to pnnx and ncnn
    import os
    if os.system("../../src/pnnx test_caffe_yolo.prototxt fp16=0") != 0:
        return False

    # pnnx inference
    import test_caffe_yolo_pnnx
    with torch.no_grad():
        b = test_caffe_yolo_pnnx.Model().eval()(x, y)

    # ncnn inference
    import test_caffe_yolo_ncnn
    with mock.patch.object(torch, "rand", side_effect=[x, y]):
        c = test_caffe_yolo_ncnn.test_inference()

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
