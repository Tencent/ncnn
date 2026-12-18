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
        if output_batch_axes is None:
            output_batch_axes = [233] * len(names)
        else:
            if len(names) != len(output_batch_axes):
                raise ValueError("output count mismatch")
            names = ["out%d" % i for i in range(len(names))]

        outputs = []
        with net.create_extractor() as ex:
            for name, x, axis in zip(net.input_names(), inputs, input_batch_axes):
                if ex.input(name, ncnn.Mat(x.numpy(), batch_index=axis).clone()) != 0:
                    raise RuntimeError("failed to set " + name)
            for name, axis in zip(names, output_batch_axes):
                ret, out = ex.extract(name)
                if ret != 0:
                    raise RuntimeError("failed to extract " + name)
                outputs.append(torch.from_numpy(out.numpy(batch_index=axis).copy()) if out.dims else torch.empty(0))
    return outputs

def inference(name, inputs, input_batch_axes=None, output_batch_axes=None):
    if input_batch_axes is None:
        input_batch_axes = [0] * len(inputs)
    module = importlib.import_module(name + "_pnnx")
    with torch.no_grad():
        b = module.Model().eval()(*inputs)
    if isinstance(b, torch.Tensor):
        b = [b]
    c = ncnn_inference(name + ".ncnn.param", name + ".ncnn.bin", inputs, input_batch_axes, output_batch_axes)
    return b, c
