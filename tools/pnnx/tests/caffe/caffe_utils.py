# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import importlib
import os
from pathlib import Path
import subprocess

import ncnn
import torch

pnnx = os.environ.get("PNNX", "../../src/pnnx")

def blob(value):
    return 'blobs { shape { %s } %s }' % (
        ' '.join('dim: %d' % d for d in value.shape),
        ' '.join('data: %.9g' % d for d in value.flatten().tolist()))

def layer(name, kind, bottom, top, params=''):
    return 'layer { name: "%s" type: "%s" %s %s %s }\n' % (
        name, kind, ' '.join('bottom: "%s"' % b for b in bottom),
        ' '.join('top: "%s"' % t for t in top), params)

def input_layer(shape, name='data'):
    return layer('input_' + name, 'Input', [], [name],
                 'input_param { shape { %s } }' % ' '.join('dim: %d' % d for d in shape))

def inputs(shapes):
    return ''.join(input_layer(shape, 'data%d' % i) for i, shape in enumerate(shapes))

def encode_weights(weights):
    protoc = os.environ.get("PROTOC", "protoc")
    schema = Path(__file__).resolve().parents[2] / "src" / "caffe.proto"
    return subprocess.check_output([protoc, "--proto_path=" + str(schema.parent),
                                    "--encode=caffe.NetParameter", str(schema)], input=weights.encode())

def save_caffe(name, proto, weights=b""):
    if isinstance(weights, str):
        weights = encode_weights(weights) if weights else b""
    Path(name + ".prototxt").write_text(proto)
    Path(name + ".caffemodel").write_bytes(weights)

def convert(name, prefix=None, fp16=0, options=(), capture_output=False):
    command = [pnnx, name + ".prototxt", "fp16=%d" % fp16, *options]
    if prefix:
        command += ["pnnxparam=" + prefix + ".pnnx.param", "pnnxbin=" + prefix + ".pnnx.bin",
                    "pnnxpy=" + prefix + "_pnnx.py", "ncnnparam=" + prefix + ".ncnn.param",
                    "ncnnbin=" + prefix + ".ncnn.bin", "ncnnpy=" + prefix + "_ncnn.py"]
    return subprocess.run(command, check=True, capture_output=capture_output, text=True)

def ncnn_inference(param, weight, inputs, input_batch_axes, output_batch_axes=None):
    with ncnn.Net() as net:
        net.opt.num_threads = 1
        net.opt.use_fp16_packed = False
        net.opt.use_fp16_storage = False
        net.opt.use_fp16_arithmetic = False
        if net.load_param(str(param)) != 0 or net.load_model(str(weight)) != 0:
            raise RuntimeError("failed to load " + str(param))
        if len(net.input_names()) != len(inputs) or len(inputs) != len(input_batch_axes):
            raise ValueError("input count mismatch")

        names = net.output_names()
        if output_batch_axes is not None:
            # restore the batch axes in graph output order
            if len(names) != len(output_batch_axes):
                raise ValueError("output count mismatch")
            names = ["out%d" % i for i in range(len(names))]

        outputs = []
        with net.create_extractor() as ex:
            for name, x, axis in zip(net.input_names(), inputs, input_batch_axes):
                if output_batch_axes is None:
                    x = x.select(axis, 0) if axis is not None else x
                    axis = 233
                if ex.input(name, ncnn.Mat(x.numpy(), batch_index=axis if axis is not None else 233).clone()) != 0:
                    raise RuntimeError("failed to set " + name)
            for i, name in enumerate(names):
                ret, out = ex.extract(name)
                if ret != 0:
                    raise RuntimeError("failed to extract " + name)
                axis = output_batch_axes[i] if output_batch_axes is not None else 233
                outputs.append(torch.from_numpy(out.numpy(batch_index=axis).copy()) if out.dims else torch.empty(0))
        return outputs

def inference(prefix, x, batch_axes=None, output_batch_axes=None):
    inputs = x if isinstance(x, (tuple, list)) else [x]
    if batch_axes is None:
        batch_axes = [0] * len(inputs)
    module = importlib.import_module(prefix + "_pnnx")
    with torch.no_grad():
        b = module.Model().eval()(*inputs)
    if not isinstance(b, (tuple, list)):
        b = [b]
    c = ncnn_inference(prefix + ".ncnn.param", prefix + ".ncnn.bin", inputs, batch_axes, output_batch_axes)
    return b, c

def compare(a, b, fp16=0):
    if a.shape != b.shape:
        return False
    if fp16:
        return torch.allclose(a, b, rtol=1e-2, atol=1e-3)
    return torch.allclose(a, b, rtol=1e-4, atol=1e-5)
