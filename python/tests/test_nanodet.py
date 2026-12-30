# SPDX-License-Identifier: BSD-3-Clause

from unittest.mock import patch

import numpy as np

from ncnn.model_zoo.nanodet import NanoDet


def test_nanodet_clips_boxes_after_removing_padding():
    # A 64x17 image is padded by 7 rows above and 8 rows below.
    with patch("ncnn.model_zoo.nanodet.get_model_file"), patch(
        "ncnn.model_zoo.nanodet.ncnn.Net"
    ):
        detector = NanoDet(target_size=64)

    outputs = {}
    for stride, scores_name, boxes_name in zip(
        detector.strides, ("792", "814", "836"), ("795", "817", "839")
    ):
        anchors = (64 // stride) * (32 // stride)
        outputs[scores_name] = np.zeros((anchors, 80), dtype=np.float32)
        outputs[boxes_name] = np.zeros((anchors, 32), dtype=np.float32)

    # At (4, 4), uniform distance logits cross the left, top and bottom edges.
    outputs["792"][0, 0] = 0.9
    # At (20, 12), distances [8, 0, 8, 8] should yield an entirely interior box.
    outputs["792"][10, 1] = 0.8
    distances = outputs["795"][10].reshape(4, 8)
    distances[:] = -100
    distances[np.arange(4), [1, 0, 1, 1]] = 0
    extractor = detector.net.create_extractor.return_value
    extractor.extract.side_effect = lambda name: (0, outputs[name])

    objects = detector(np.zeros((17, 64, 3), dtype=np.uint8))
    assert [obj.label for obj in objects] == [0, 1]
    np.testing.assert_allclose(
        [[obj.rect.x, obj.rect.y, obj.rect.w, obj.rect.h] for obj in objects],
        [[0, 0, 32, 16], [12, 5, 16, 8]],
    )
