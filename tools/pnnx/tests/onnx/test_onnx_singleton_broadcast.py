# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import ncnn
from onnx import helper, numpy_helper


def test():
    executable = Path(os.environ.get("PNNX_TEST_EXECUTABLE", "../../src/pnnx")).resolve()
    values = np.array([-1, -.25, .5, 2], dtype=np.float32)

    for constant_shape, input_shape in (
        ((), (4,)),
        ((1,), (4,)),
        ((1, 1), (4,)),
        ((1, 1, 1), (4,)),
        ((1, 4), (4,)),
        ((1, 1), (1, 4)),
    ):
        for swap in (False, True):
            with TemporaryDirectory() as directory:
                initializer = numpy_helper.from_array(
                    np.ones(constant_shape, dtype=np.float32), "K")
                shape = numpy_helper.from_array(np.array([4], dtype=np.int64), "shape")
                add_inputs = ["K", "X"] if swap else ["X", "K"]
                graph = helper.make_graph(
                    [helper.make_node("Add", add_inputs, ["A"]),
                     helper.make_node("Softmax", ["A"], ["B"], axis=0),
                     helper.make_node("Reshape", ["B", "shape"], ["Y"])],
                    "singleton_broadcast",
                    [helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, input_shape)],
                    [helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [4])],
                    [initializer, shape])
                model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
                model.ir_version = 8
                onnx.checker.check_model(model, full_check=True)
                path = Path(directory) / "test.onnx"
                onnx.save(model, path)
                x = values.reshape(input_shape)
                options = ort.SessionOptions()
                options.intra_op_num_threads = 1
                options.inter_op_num_threads = 1
                expected = ort.InferenceSession(str(path), sess_options=options,
                    providers=["CPUExecutionProvider"]).run(None, {"X": x})[0]
                subprocess.run([str(executable), "test.onnx",
                                "inputshape=[" + ",".join(map(str, input_shape)) + "]",
                                "fp16=0"], cwd=directory, check=True)
                with ncnn.Net() as net:
                    net.opt.num_threads = 1
                    if net.load_param(str(Path(directory) / "test.ncnn.param")) != 0:
                        return False
                    if net.load_model(str(Path(directory) / "test.ncnn.bin")) != 0:
                        return False
                    with net.create_extractor() as ex:
                        if ex.input("in0", ncnn.Mat(x, batch_index=233).clone()) != 0:
                            return False
                        status, out = ex.extract("out0")
                        if status != 0:
                            return False
                        actual = out.numpy(batch_index=233)
                if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=1e-5, atol=1e-6):
                    print("Mismatch:", constant_shape, input_shape, swap, expected, actual)
                    return False
    return True


if __name__ == "__main__":
    exit(0 if test() else 1)
