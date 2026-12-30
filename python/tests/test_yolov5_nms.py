# SPDX-License-Identifier: BSD-3-Clause

import numpy as np

from ncnn.model_zoo.yolov5 import YoloV5s


def test_yolov5_nms_returns_empty_array_for_image_without_detections():
    predictions = np.array(
        [
            [[20, 20, 10, 10, 0.01, 0.9, 0.05]],
            [[20, 20, 10, 10, 0.95, 0.9, 0.05]],
        ],
        dtype=np.float32,
    )
    detector = YoloV5s.__new__(YoloV5s)

    empty, detected = detector.non_max_suppression(predictions)

    assert empty.shape == (0, 6)
    assert empty.dtype == predictions.dtype
    assert detected.shape == (1, 6)
    np.testing.assert_allclose(detected[0, :4], [15, 15, 25, 25])
