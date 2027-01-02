# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import os
import subprocess
import tempfile

import numpy as np
import ncnn
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper


def test():
    pnnx = os.path.abspath("../../src/pnnx")
    cases = [
        ([1, 8, 2, 2], 2, 2, True, True),
        ([1, 4, 4, 2], 2, 2, True, False),
        ([1, 8, 2, 2], 2, 2, False, True),
        ([1, 4, 2, 4], 2, 2, False, True),
        # These valid identity shuffles already work with the legacy fusion.
        ([1, 32], 1, 4, True, False),
        ([2, 4, 2, 2], 1, 4, True, False),
    ]
    for shape, groups, channels_per_group, flatten, needs_reshape in cases:
        x = np.arange(1, 33, dtype=np.float32).reshape(shape)
        dims = [[1, groups, channels_per_group, 4, 2], [1, 4, 4, 2]]
        if flatten:
            dims.append([1, 32])
        initializers = [numpy_helper.from_array(np.array(d, dtype=np.int64), "d" + str(i))
                        for i, d in enumerate(dims)]
        nodes = [
            helper.make_node("Reshape", ["X", "d0"], ["a"]),
            helper.make_node("Transpose", ["a"], ["b"], perm=[0, 2, 1, 3, 4]),
            helper.make_node("Reshape", ["b", "d1"], ["z" if flatten else "Y"]),
        ]
        if flatten:
            nodes.extend([
                helper.make_node("Relu", ["z"], ["t"]),
                helper.make_node("Reshape", ["t", "d2"], ["Y"]),
            ])
        output_shape = [1, 32] if flatten else [1, 4, 4, 2]
        graph = helper.make_graph(nodes, "channel_shuffle_shape",
                                  [helper.make_tensor_value_info("X", 1, shape)],
                                  [helper.make_tensor_value_info("Y", 1, output_shape)], initializers)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
        onnx.checker.check_model(model, full_check=True)

        with tempfile.TemporaryDirectory() as directory:
            model_path = os.path.join(directory, "test.onnx")
            onnx.save(model, model_path)
            session_options = ort.SessionOptions()
            session_options.intra_op_num_threads = 1
            session_options.inter_op_num_threads = 1
            session = ort.InferenceSession(model_path, sess_options=session_options, providers=["CPUExecutionProvider"])
            expected = session.run(None, {"X": x})[0]

            subprocess.run([pnnx, "test.onnx", "inputshape=[" + ",".join(map(str, shape)) + "]",
                            "fp16=0"], cwd=directory, check=True)
            with ncnn.Net() as net:
                net.opt.num_threads = 1
                net.opt.use_vulkan_compute = False
                assert net.load_param(os.path.join(directory, "test.ncnn.param")) == 0
                assert net.load_model(os.path.join(directory, "test.ncnn.bin")) == 0
                with net.create_extractor() as ex:
                    assert ex.input("in0", ncnn.Mat(x[0] if shape[0] == 1 else x).clone()) == 0
                    ret, output = ex.extract("out0")
                    assert ret == 0
                    actual = output.numpy()
                    assert actual.shape == tuple(output_shape[1:])
                    assert np.array_equal(actual, expected[0])

            with open(os.path.join(directory, "test.pnnx.param")) as f:
                operators = [line.split() for line in f if line.strip()][2:]
            shuffles = [i for i, op in enumerate(operators) if op[0] == "nn.ChannelShuffle"]
            assert len(shuffles) == 1
            shuffle = operators[shuffles[0]]
            assert "groups=" + str(groups) in shuffle
            previous = operators[shuffles[0] - 1]
            assert (previous[0] == "Tensor.reshape") == needs_reshape
            if needs_reshape:
                assert "shape=(1,4,4,2)" in previous
                assert previous[5] == shuffle[4]
    return True


if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
