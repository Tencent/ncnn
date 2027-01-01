# SPDX-License-Identifier: BSD-3-Clause

import os
import subprocess
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


def test():
    pnnx = os.path.abspath("../../src/pnnx")
    weight = np.arange(4096, dtype=np.float32).reshape(64, 64) / 4096
    x = np.linspace(-1, 1, 64, dtype=np.float32).reshape(1, 64)

    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "weight"], ["y"])],
        "external_data",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 64])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 64])],
        [numpy_helper.from_array(weight, "weight")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8

    with tempfile.TemporaryDirectory() as root:
        source = os.path.join(root, "source")
        output = os.path.join(root, "output")
        os.mkdir(source)
        os.mkdir(output)
        onnx.save_model(model, os.path.join(source, "model.onnx"), save_as_external_data=True, location="model.onnx.data", size_threshold=0)

        subprocess.run([pnnx, "model.onnx", "out_dir=" + output], cwd=source, check=True)

        # the simplified model must not depend on the source directory
        os.remove(os.path.join(source, "model.onnx.data"))
        with open(os.path.join(output, "model.pnnxsim.onnx"), "rb") as f:
            assert b"model.pnnxsim.onnx.data" in f.read()
        session = ort.InferenceSession(os.path.join(output, "model.pnnxsim.onnx"), providers=["CPUExecutionProvider"])
        y = session.run(None, {session.get_inputs()[0].name: x})[0]
        del session

    return np.allclose(y, x @ weight, 1e-4, 1e-4)


if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
