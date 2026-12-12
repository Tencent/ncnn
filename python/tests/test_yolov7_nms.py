# SPDX-License-Identifier: BSD-3-Clause

from ncnn.model_zoo.yolov7 import NMS
from ncnn.utils.objects import Detect_Object


def test_suppressed_yolov7_box_cannot_suppress_another_detection():
    # Adjacent boxes overlap above 0.45 IoU, but the first and last do not.
    left = Detect_Object("dog", 0.6, 0, 0, 10, 10)
    middle = Detect_Object("dog", 0.7, 3, 0, 10, 10)
    right = Detect_Object("dog", 0.8, 6, 0, 10, 10)
    other_class = Detect_Object("cat", 0.9, 6, 0, 10, 10)

    assert NMS([left, middle, right, other_class]) == [left, right, other_class]
