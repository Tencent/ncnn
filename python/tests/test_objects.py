# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from ncnn.utils.objects import Rect


@pytest.mark.parametrize(
    "other, expected",
    [
        (Rect(20, 0, 10, 10), 0),
        (Rect(0, 20, 10, 10), 0),
        (Rect(20, 20, 10, 10), 0),
        (Rect(10, 0, 10, 10), 0),
        (Rect(6, 3, 10, 10), 28),
        (Rect(2, 3, 4, 5), 20),
    ],
)
def test_rect_intersection_area(other, expected):
    rect = Rect(0, 0, 10, 10)
    assert rect.intersection_area(other) == expected
    assert other.intersection_area(rect) == expected
