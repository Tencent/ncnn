# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import os
from pathlib import Path
import subprocess

import torch

from common import inference, save_caffe

def test_invalid_models():
    # invalid caffe input must fail without falling back to onnx
    data = 'input: "data" input_shape { dim: 1 dim: 4 dim: 7 dim: 8 }'
    for name, proto, weights in [
        ("missing", None, None),
        ("malformed", "layer {", b""),
        ("missing_weights", data, None),
        ("malformed_weights", data, b"\xff"),
        ("missing_bottom", data + 'layer { name: "broken" type: "ReLU" bottom: "absent" top: "out" }', b""),
        ("duplicate_input", data + data, b""),
        ("missing_conv_weights", data + 'layer { name: "conv" type: "Convolution" bottom: "data" top: "out" '
                                        'convolution_param { num_output: 4 kernel_size: 3 } }', b""),
        ("unsupported", data + 'layer { name: "unsupported" type: "NotACaffeOperator" bottom: "data" top: "out" }', b""),
    ]:
        if proto is not None:
            Path(name + ".prototxt").write_text(proto)
        if weights is not None:
            Path(name + ".caffemodel").write_bytes(weights)
        result = subprocess.run(["../../src/pnnx", name + ".prototxt"], capture_output=True, text=True)
        if result.returncode <= 0 or "caffe" not in result.stderr.lower():
            return False
        if name == "unsupported" and result.stderr.count("unsupported operator type") != 1:
            return False

    # an unknown input shape is distinct from a scalar reduction result
    for proto in [
        'input: "data"',
        'layer { name: "in" type: "Input" top: "data" }',
        'input: "data" layer { name: "relu" type: "ReLU" bottom: "data" top: "out" }',
        'input: "data" layer { name: "split" type: "Split" bottom: "data" top: "a" top: "b" }'
        'layer { name: "relu" type: "ReLU" bottom: "a" top: "out" }',
        'input: "unknown" layer { name: "in" type: "Input" top: "data" input_param { shape { dim: 1 dim: 4 } } }'
        'layer { name: "reduce" type: "Reduction" bottom: "data" top: "reduced" }'
        'layer { name: "sum" type: "Eltwise" bottom: "reduced" bottom: "unknown" top: "out" }',
    ]:
        save_caffe("unknown", proto)
        result = subprocess.run(["../../src/pnnx", "unknown.prototxt"], capture_output=True, text=True)
        if result.returncode <= 0 or "shape is unknown" not in result.stderr:
            return False

    return True

def test_model_path(x):
    directory = Path('models.测试 with spaces')
    directory.mkdir(exist_ok=True)
    path = directory / 'network.v1.prototxt'
    path.write_text("""
layer { name: "in" type: "Input" top: "data" input_param { shape { dim: 1 dim: 4 dim: 7 dim: 8 } } }
layer { name: "relu" type: "ReLU" bottom: "data" top: "out" }
""")
    path.with_suffix('.caffemodel').write_bytes(b'')
    subprocess.run(['../../src/pnnx', str(path), 'fp16=0', 'pnnxpy=path_case_pnnx.py',
                    'ncnnparam=path_case.ncnn.param', 'ncnnbin=path_case.ncnn.bin'], check=True)
    pytorch, actual = inference('path_case', [x])
    if len(pytorch) != 1 or len(actual) != 1:
        return False
    a = x.relu()
    if pytorch[0].shape != a.shape or actual[0].shape != a[0].shape:
        return False
    if not torch.allclose(pytorch[0], a, 1e-4, 1e-5) or not torch.allclose(actual[0], a[0], 1e-4, 1e-5):
        return False

    return True

def test():
    torch.manual_seed(0)
    x = torch.randn(1, 4, 7, 8)
    if not test_invalid_models():
        return False
    if not test_model_path(x):
        return False

    proto = """
layer { name: "in" type: "Input" top: "data" input_param { shape { dim: 1 dim: 4 dim: 3 dim: 3 } } }
layer { name: "relu" type: "ReLU" bottom: "data" top: "relu" }
layer { name: "leaky" type: "ReLU" bottom: "relu" top: "relu" relu_param { negative_slope: 0.1 } }
layer { name: "cat" type: "Concat" bottom: "data" bottom: "relu" top: "out" concat_param { axis: 1 } }
"""
    save_caffe('override', proto)
    if os.system("../../src/pnnx override.prototxt fp16=0 inputshape=[1,4,7,8]") != 0:
        return False
    b, c = inference('override', [x])
    a = torch.cat([x, x.relu()], 1)
    if a.shape != b[0].shape or a[0].shape != c[0].shape:
        return False
    if not torch.allclose(a, b[0], 1e-4, 1e-5) or not torch.allclose(a[0], c[0], 1e-4, 1e-5):
        return False

    proto = """
input: "data" input_shape { dim: 1 dim: 4 dim: 7 dim: 8 }
layer { name: "dropout" type: "Dropout" bottom: "data" top: "out" dropout_param { dropout_ratio: 0.75 } }
layer { name: "training" type: "NotACaffeOperator" bottom: "training_data" top: "training_output" include { phase: TRAIN } }
"""
    save_caffe('phase', proto)
    if os.system("../../src/pnnx phase.prototxt fp16=0") != 0:
        return False
    b, c = inference('phase', [x])
    if x.shape != b[0].shape or x[0].shape != c[0].shape:
        return False
    if not torch.allclose(x, b[0], 1e-4, 1e-5) or not torch.allclose(x[0], c[0], 1e-4, 1e-5):
        return False

    proto = """
layer { name: "memory" type: "MemoryData" top: "data" memory_data_param { batch_size: 1 channels: 4 height: 7 width: 8 } }
layer { name: "relu" type: "ReLU" bottom: "data" top: "out" }
"""
    save_caffe('memory', proto)
    if os.system("../../src/pnnx memory.prototxt fp16=0") != 0:
        return False
    b, c = inference('memory', [x])
    a = x.relu()
    if a.shape != b[0].shape or a[0].shape != c[0].shape:
        return False
    if not torch.allclose(a, b[0], 1e-4, 1e-5) or not torch.allclose(a[0], c[0], 1e-4, 1e-5):
        return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
