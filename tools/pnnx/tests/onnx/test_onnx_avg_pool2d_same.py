# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import sys
if sys.version_info < (3, 9):
    sys.exit(0)

import os

import numpy as np
import onnx
from onnx import helper as h
import onnxruntime as ort
import torch


def test():
    # Regression test for https://github.com/Tencent/ncnn/issues/7525
    # Exercise even, odd, and mixed-parity kernels, including an omitted
    # count_include_pad attribute, whose ONNX default is zero.
    shape = [1, 2, "H", "W"]
    nodes = []
    outputs = []
    idx = 0
    for auto_pad in ('SAME_UPPER', 'SAME_LOWER'):
        for kernel in [(2, 2), (2, 3), (3, 2), (3, 3), (1, 1)]:
            for include_pad in (None, 0, 1):
                attrs = {
                    'kernel_shape': list(kernel),
                    'strides': [1, 1],
                    'auto_pad': auto_pad,
                    'ceil_mode': 0,
                }
                if include_pad is not None:
                    attrs['count_include_pad'] = include_pad
                nodes.append(h.make_node('AveragePool', ['X'], ['Y{}'.format(idx)], **attrs))
                outputs.append(h.make_tensor_value_info('Y{}'.format(idx), 1, shape))
                idx += 1

    graph = h.make_graph(
        nodes, 'test_onnx_avg_pool2d_same',
        [h.make_tensor_value_info('X', 1, shape)], outputs)
    model = h.make_model(graph, opset_imports=[h.make_opsetid('', 13)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, 'test_onnx_avg_pool2d_same.onnx')

    x = torch.from_numpy((np.arange(2 * 4 * 5).reshape(1, 2, 4, 5).astype(np.float32) - 7) / 7)
    a = [torch.from_numpy(v.copy()) for v in ort.InferenceSession(
        'test_onnx_avg_pool2d_same.onnx', providers=['CPUExecutionProvider']).run(None, {'X': x.numpy()})]

    import subprocess
    subprocess.run(['../../src/pnnx', 'test_onnx_avg_pool2d_same.onnx',
                    'inputshape=[1,2,"H","W"]', 'inputshape2=[1,2,4,5]'], check=True)

    import test_onnx_avg_pool2d_same_pnnx
    pnnx_model = test_onnx_avg_pool2d_same_pnnx.Model().float().eval()
    b = pnnx_model(x)

    import ncnn
    c = []
    with ncnn.Net() as net:
        net.opt.use_vulkan_compute = False
        assert net.load_param('test_onnx_avg_pool2d_same.ncnn.param') == 0
        assert net.load_model('test_onnx_avg_pool2d_same.ncnn.bin') == 0
        with net.create_extractor() as ex:
            assert ex.input('in0', ncnn.Mat(x.numpy(), batch_index=0).clone()) == 0
            for i in range(len(a)):
                ret, out = ex.extract('out{}'.format(i))
                assert ret == 0
                c.append(torch.from_numpy(out.numpy(batch_index=0).copy()))

    for a0, b0, c0 in zip(a, b, c):
        if a0.shape != b0.shape or a0.shape != c0.shape:
            return False
        if not torch.allclose(a0, b0, 1e-5, 1e-6) or not torch.allclose(a0, c0, 1e-5, 1e-6):
            return False
    return True


if __name__ == '__main__':
    exit(0 if test() else 1)
