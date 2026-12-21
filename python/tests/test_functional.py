# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest

from ncnn.utils.functional import softmax


@pytest.mark.parametrize("shape", [(3,), (2, 3), (2, 4, 3)])
def test_softmax_normalizes_last_axis(shape):
    # Different offsets per slice must not change the probabilities.
    offsets = np.arange(np.prod(shape[:-1]), dtype=np.float32).reshape(shape[:-1] + (1,))
    logits = 1000 * offsets + np.array([0, 1, 2], dtype=np.float32)
    logits.setflags(write=False)

    result = softmax(logits)

    expected = np.broadcast_to([0.09003057, 0.24472847, 0.66524096], shape)
    assert result.shape == shape
    assert result.dtype == logits.dtype
    np.testing.assert_allclose(result, expected, rtol=1e-6)
