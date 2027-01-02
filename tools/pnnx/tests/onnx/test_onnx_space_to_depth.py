# Copyright 2027 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import importlib
import subprocess

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
import torch


def test():
    cases = [(1, 2, 2, 2, 2), (1, 3, 6, 9, 3), (1, 1, 4, 6, 2), (1, 5, 4, 6, 1)]
    passed = True

    for i, (n, c, h, w, blocksize) in enumerate(cases):
        name = "test_onnx_space_to_depth_%d" % i
        shape = [n, c, h, w]
        output_shape = [n, c * blocksize * blocksize, h // blocksize, w // blocksize]
        graph = helper.make_graph(
            [helper.make_node("SpaceToDepth", ["x"], ["y"], blocksize=blocksize)],
            name,
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape)],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
        onnx.checker.check_model(model)
        onnx.save(model, name + ".onnx")

        torch.manual_seed(0)
        x = torch.rand(shape)
        session = ort.InferenceSession(name + ".onnx", providers=["CPUExecutionProvider"])
        expected = session.run(None, {"x": x.numpy()})[0]
        subprocess.run(["../../src/pnnx", name + ".onnx", "inputshape=[%d,%d,%d,%d]" % tuple(shape), "fp16=0"], check=True)

        pnnx_output = importlib.import_module(name + "_pnnx").test_inference()
        ncnn_output = importlib.import_module(name + "_ncnn").test_inference()
        ok_pnnx = np.array_equal(expected, pnnx_output.numpy())
        ok_ncnn = np.array_equal(expected, ncnn_output.numpy())
        if not (ok_pnnx and ok_ncnn):
            print("SpaceToDepth %s blocksize=%d: pnnx=%s ncnn=%s" % (shape, blocksize, ok_pnnx, ok_ncnn))
            passed = False

    return passed


if __name__ == "__main__":
    exit(0 if test() else 1)
