# SPDX-License-Identifier: BSD-3-Clause

import numpy as np

from ncnn.model_zoo.yolov5 import YoloV5s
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


def test_yolov5_rebuilds_grid_when_only_width_changes():
    detector = make_detector()
    detector.non_max_suppression = lambda *args: [np.empty((0, 6))]

    assert detector(np.zeros((64, 64, 3), dtype=np.uint8)) == []
    assert detector(np.zeros((64, 16, 3), dtype=np.uint8)) == []
    assert detector.grid[0].shape == (1, 2, 1, 2)
