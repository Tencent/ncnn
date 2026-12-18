# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import math
import subprocess

import torch

from common import inference, inputs, layer, pnnx, save_caffe

def test():
    torch.set_num_threads(1)
    for v3 in (False, True):
        kind = 'Yolov3DetectionOutput' if v3 else 'YoloDetectionOutput'
        parameter = 'yolov3_detection_output_param' if v3 else 'yolo_detection_output_param'
        for heads in (1, 2):
            values = [torch.zeros(1, 7, 1, 1) for i in range(heads)]
            score = 1. / 3 if v3 else .25
            label = 1.
            if heads == 2:
                # the second head predicts the same box but a different class
                # with higher confidence. Legacy YOLO uses class-agnostic NMS
                values[1][0, 4, 0, 0] = 2.
                values[1][0, 6, 0, 0] = 2.
                label = 2.
                score = 1 / (1 + math.exp(-2) * (1 + math.exp(-2))) if v3 else 1 / (1 + math.exp(-2)) ** 2
            params = 'num_classes: 2 num_box: 1 confidence_threshold: 0.1 nms_threshold: 0.3 '
            if v3:
                params += 'biases: 4 biases: 2 ' + 'mask: 0 anchors_scale: 10 ' * heads
            else:
                params += 'biases: 0.4 biases: 0.2 '
            proto = inputs([v.shape for v in values]) + layer('yolo', kind,
                ['data%d' % i for i in range(heads)], ['out'], '%s { %s }' % (parameter, params))
            name = kind + '_heads%d' % heads
            save_caffe(name, proto)
            ref = torch.tensor([[label, score, .3, .4, .7, .6]])
            warning = subprocess.run([pnnx, name + '.prototxt', 'fp16=0'], check=True, capture_output=True, text=True)
            pytorch, actual = inference(name, values)
            if len(pytorch) != 1 or len(actual) != 1:
                return False
            assert torch.equal(pytorch[0][:, 0], ref[:, 0])
            assert torch.equal(actual[0][:, 0], ref[:, 0])
            if pytorch[0].shape != ref.shape or actual[0].shape != ref.shape:
                return False
            if not torch.allclose(pytorch[0], ref, 1e-4, 1e-5) or not torch.allclose(actual[0], ref, 1e-4, 1e-5):
                return False
            assert 'warning:' in warning.stderr and kind in warning.stderr, warning.stderr
            assert 'empty' in warning.stderr.lower(), warning.stderr

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
