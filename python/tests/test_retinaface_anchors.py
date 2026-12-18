# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import ncnn
import numpy as np
import pytest

from ncnn.model_zoo.retinaface import RetinaFace


@pytest.mark.parametrize(
    "ratios, scales, expected",
    [
        ([1], [1], [[0, 0, 16, 16]]),
        ([1], [32, 16], [[-248, -248, 264, 264], [-120, -120, 136, 136]]),
        (
            [1, 4],
            [1, 2],
            [[0, 0, 16, 16], [-8, -8, 24, 24], [4, -8, 12, 24], [0, -24, 16, 40]],
        ),
    ],
)
def test_retinaface_anchor_order(ratios, scales, expected):
    ratio_mat = ncnn.Mat(len(ratios))
    scale_mat = ncnn.Mat(len(scales))
    for i, ratio in enumerate(ratios):
        ratio_mat[i] = ratio
    for i, scale in enumerate(scales):
        scale_mat[i] = scale
    anchors = RetinaFace.generate_anchors(None, 16, ratio_mat, scale_mat)
    np.testing.assert_array_equal(np.asarray(anchors), expected)
