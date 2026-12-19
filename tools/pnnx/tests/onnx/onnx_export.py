# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

from onnxscript import opset18 as op

# the onnx exporter lacks aten::_adaptive_avg_pool3d for static divisible sizes
def adaptive_avg_pool3d(self, output_size: list[int]):
    shape = self.shape[-3:]
    assert all(i % o == 0 for i, o in zip(shape, output_size))
    kernel_size = [i // o for i, o in zip(shape, output_size)]
    return op.AveragePool(self, kernel_shape=kernel_size, strides=kernel_size)
