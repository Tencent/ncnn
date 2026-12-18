# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest

from ncnn.model_zoo.yolov5 import YoloV5s
from ncnn.model_zoo.yolov8 import YoloV8s


@pytest.mark.parametrize("detector_class", [YoloV5s, YoloV8s])
def test_merge_nms_averages_coordinates_by_confidence(detector_class):
    detector = detector_class.__new__(detector_class)
    predictions = np.array(
        [[[10, 10, 10, 10, 1, 0.9, 0.01], [12, 10, 10, 10, 1, 0.6, 0.01]]],
        dtype=np.float32,
    )

    if detector_class is YoloV8s:
        predictions[0, :, :4] = [[5, 5, 15, 15], [7, 5, 17, 15]]

    detections, = detector.non_max_suppression(predictions, merge=True)

    assert detections.shape == (1, 6)
    np.testing.assert_allclose(detections[0, :4], [5.8, 5, 15.8, 15])
