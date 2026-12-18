# SPDX-License-Identifier: BSD-3-Clause

import numpy as np

from ncnn.model_zoo.yolov5 import YoloV5s
from ncnn.model_zoo.yolov8 import YoloV8s
from ncnn.utils.functional import make_grid


class FakeExtractor:
    strides = {"output": 8, "781": 16, "801": 32}

    def input(self, name, image):
        self.width, self.height = image.w, image.h

    def extract(self, name):
        stride = self.strides[name]
        cells = (self.width // stride) * (self.height // stride)
        return 0, np.zeros((3, cells, 7), dtype=np.float32)


def make_detector():
    detector = YoloV5s.__new__(YoloV5s)
    detector.target_size = 64
    detector.mean_vals = [0, 0, 0]
    detector.norm_vals = [1, 1, 1]
    detector.stride = [32, 16, 8]
    detector.grid = [make_grid(2, 2), make_grid(4, 4), make_grid(8, 8)]
    detector.anchor_grid = [np.ones((3, 1, 1, 2), dtype=np.float32)] * 3
    detector.prob_threshold = 0.25
    detector.nms_threshold = 0.45
    detector.net = type("FakeNet", (), {"create_extractor": lambda self: FakeExtractor()})()
    return detector


def test_yolov5_box_uses_integer_top_padding():
    detector = make_detector()
    detector.non_max_suppression = lambda *args: [
        np.array([[4, 0, 14, 10, 0.9, 0]], dtype=np.float32)
    ]

    detection, = detector(np.zeros((31, 64, 3), dtype=np.uint8))

    assert detection.rect.y == 0
    assert detection.rect.h == 10


def test_yolov8_box_uses_integer_left_padding():
    class YoloV8Extractor(FakeExtractor):
        strides = {"out0": 8, "out1": 16, "out2": 32}

        def extract(self, name):
            stride = self.strides[name]
            return 0, np.zeros((9, self.height // stride, self.width // stride), dtype=np.float32)

    detector = YoloV8s.__new__(YoloV8s)
    detector.__dict__.update(make_detector().__dict__)
    detector.reg_max = 2
    detector.class_names = ["object"]
    detector.net = type("FakeNet", (), {"create_extractor": lambda self: YoloV8Extractor()})()
    detector.non_max_suppression = lambda *args: [
        np.array([[0, 4, 10, 14, 0.9, 0]], dtype=np.float32)
    ]

    detection, = detector(np.zeros((64, 31, 3), dtype=np.uint8))

    assert detection.rect.x == 0
    assert detection.rect.w == 10
