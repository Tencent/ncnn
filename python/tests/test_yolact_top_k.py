# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest

from ncnn.model_zoo.yolact import Yolact


@pytest.mark.parametrize("limit", [2, 3, -1])
def test_yolact_keeps_aligned_detections_across_classes(limit):
    model = Yolact.__new__(Yolact)
    model.confidence_threshold = 0.2
    model.nms_threshold = 0.5
    model.keep_top_k = limit
    scores = np.array([[0, 0.4, 0, 0], [0, 0, 0.9, 0], [0, 0, 0, 0.7]])
    priors = np.array([[0.2, 0.5, 0.1, 0.1], [0.5, 0.5, 0.1, 0.1], [0.8, 0.5, 0.1, 0.1]])
    masks = np.array([[10], [20], [30]])

    boxes, kept_masks, classes, kept_scores = model.detect(
        scores, np.zeros_like(priors), priors, masks, 100, 100
    )

    indices = [1, 2] if limit == 2 else [0, 1, 2]
    np.testing.assert_allclose(boxes[:, 0], np.array([15, 45, 75])[indices])
    np.testing.assert_array_equal(kept_masks, masks[indices])
    np.testing.assert_array_equal(classes, np.array(indices) + 1)
    np.testing.assert_allclose(kept_scores, scores.max(axis=1)[indices])
