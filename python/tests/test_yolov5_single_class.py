# SPDX-License-Identifier: BSD-3-Clause

import numpy as np

from ncnn.model_zoo.yolov5 import YoloV5s


def test_single_class_predictions_use_numpy_and_preserve_class_zero():
    predictions = np.array(
        [[[20, 20, 10, 10, 0.9, 0.8], [70, 70, 10, 10, 0.9, 0.1]]],
        dtype=np.float32,
    )
    detector = YoloV5s.__new__(YoloV5s)

    detections, = detector.non_max_suppression(predictions, conf_thres=0.25)

    np.testing.assert_allclose(detections, [[15, 15, 25, 25, 0.72, 0]])
