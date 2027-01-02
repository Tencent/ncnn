# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import os
import ncnn
import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version


class ExternalReference(nn.Module):
    def forward(self, x, y):
        return x.reshape(y.size(0), -1)


class UnsupportedReference(nn.Module):
    def forward(self, x, y):
        return x.reshape(y.size(0), -1), x.reshape(x.size(1), -1)


class InferDimension(nn.Module):
    def forward(self, x):
        return x.reshape(-1, 12)


class OneDimensionalReference(nn.Module):
    def forward(self, x):
        return x.reshape(x.size(0) * x.size(1))


class AdjacentInfer(nn.Module):
    def forward(self, x):
        return x.reshape(-1).reshape(-1, 12)


class AdjacentReference(nn.Module):
    def forward(self, x, y):
        return x.reshape(-1).reshape(y.size(0), -1)


class UnsqueezeReference(nn.Module):
    def forward(self, x, y):
        return x.reshape(y.size(0), -1).unsqueeze(0)


class SharedInfer(nn.Module):
    def forward(self, x, y, z):
        shape = (y.size(0), y.size(1), -1)
        return x.reshape(shape), z.reshape(shape)


class IntermediateReference(nn.Module):
    def forward(self, x, y):
        z = y.flatten(0, 1)
        return x.reshape(z.size(0), -1)


class IntermediateFlatten(nn.Module):
    def forward(self, x):
        return x.flatten(0, 1).transpose(0, 1).flatten(1, 2)


class PartialFlatten(nn.Module):
    def forward(self, x):
        return x.flatten(0, 1)


class BatchFlatten(nn.Module):
    def forward(self, x):
        x = F.max_pool2d(x, 1).flatten(0, 1)
        return F.max_pool1d(x, 1, return_indices=True)[0]


class IntermediateUnflatten(nn.Module):
    def forward(self, x):
        return x.flatten(0, 1).unflatten(0, (2, -1))


class UnflattenReference(nn.Module):
    def forward(self, x, y):
        z = y.flatten(0, 1)
        return x.unflatten(-2, (z.size(0), -1))


class IntermediateBatchLayout(nn.Module):
    def forward(self, x):
        x = F.max_pool2d(x, 1).flatten(0, 1)
        x = F.max_pool1d(x, 1, return_indices=True)[0]
        return x.transpose(0, 1).flatten(1, 2)


def compare(expected, actual):
    if not isinstance(expected, tuple):
        expected = (expected,)
    if not isinstance(actual, tuple):
        actual = (actual,)
    if len(expected) != len(actual):
        return False
    for i, (a, b) in enumerate(zip(expected, actual)):
        if not torch.equal(a, b):
            print("output", i, "expected", tuple(a.shape), "actual", tuple(b.shape))
            return False
    return True


def run_case(pt2, name, model, shapes, input_batch_axes, output_batch_axes):
    name = "test_ncnn_reshape_semantics_" + name
    model.eval()
    inputs = []
    for sample in shapes:
        data = []
        for shape in sample:
            count = 1
            for size in shape:
                count *= size
            data.append(torch.arange(count, dtype=torch.float32).reshape(shape))
        inputs.append(tuple(data))

    if pt2:
        if isinstance(model, (InferDimension, AdjacentInfer)):
            example = (torch.rand(3, 6, 6),)
            dynamic_shapes = ({0: torch.export.Dim.AUTO, 1: 2 * torch.export.Dim("half_width", min=1)},)
        else:
            example = inputs[0]
            dynamic_shapes = []
            for j, x in enumerate(example):
                dims = {}
                for i in range(x.dim()):
                    if any(data[j].size(i) != x.size(i) for data in inputs[1:]):
                        dims[i] = torch.export.Dim.AUTO
                dynamic_shapes.append(dims)
            dynamic_shapes = tuple(dynamic_shapes)
        ep = torch.export.export(model, example, dynamic_shapes=dynamic_shapes)
        torch.export.save(ep, name + ".pt2")
    else:
        torch.jit.trace(model, inputs[0]).save(name + ".pt")
    # conversion samples cover the dynamic extents used by the third sample
    shape0 = ",".join(str(list(s)).replace(" ", "") for s in shapes[0])
    shape1 = ",".join(str(list(s)).replace(" ", "") for s in shapes[1])
    pnnxcmd = "../../src/pnnx " + name + (".pt2" if pt2 else ".pt") + " inputshape=" + shape0 + " inputshape2=" + shape1
    os.system(pnnxcmd)

    with ncnn.Net() as net:
        net.opt.num_threads = 1
        if net.load_param(name + ".ncnn.param") != 0 or net.load_model(name + ".ncnn.bin") != 0:
            return False
        input_names = net.input_names()
        for data in inputs:
            expected = model(*data)
            if not isinstance(expected, tuple):
                expected = (expected,)
            if len(data) != len(input_batch_axes) or len(expected) != len(output_batch_axes):
                print(name, "batch axis count mismatch")
                return False
            with net.create_extractor() as ex:
                for i, x in enumerate(data):
                    if ex.input(input_names[i], ncnn.Mat(x.numpy(), batch_index=input_batch_axes[i]).clone()) != 0:
                        print(name, "input", i, "failed")
                        return False
                actual = []
                for i, axis in enumerate(output_batch_axes):
                    ret, out = ex.extract("out%d" % i)
                    if ret != 0:
                        print(name, "output", i, "failed", ret)
                        return False
                    actual.append(torch.from_numpy(out.numpy(batch_index=axis).copy()))
            if not compare(expected, tuple(actual)):
                print(name, "ncnn inputs", [tuple(x.shape) for x in data])
                return False
    return True


def test_flatten(pt2, name, model, shapes, batch_axis, expected_params):
    if not run_case(pt2, name, model, shapes, (batch_axis,), (batch_axis,)):
        return False
    with open("test_ncnn_reshape_semantics_" + name + ".ncnn.param") as f:
        reshapes = [line.split() for line in f if line.startswith("Reshape ") and line.split()[1].startswith("flatten_")]
    if len(reshapes) != 1:
        print(name, "expected one flatten reshape")
        return False
    fields = reshapes[0]
    param_start = 4 + int(fields[2]) + int(fields[3])
    params = dict(x.split("=", 1) for x in fields[param_start:])
    if params != expected_params:
        print(name, "unexpected flatten parameters", params)
        return False
    return True


def test_unsupported_reference(pt2):
    name = "test_ncnn_reshape_semantics_unsupported_reference"
    model = UnsupportedReference().eval()
    inputs = (torch.zeros(2, 3, 4), torch.zeros(2, 1, 1, 1, 1))
    if pt2:
        dynamic_shapes = ({0: torch.export.Dim.AUTO, 1: torch.export.Dim.AUTO, 2: torch.export.Dim.AUTO}, {0: torch.export.Dim.AUTO})
        ep = torch.export.export(model, inputs, dynamic_shapes=dynamic_shapes)
        torch.export.save(ep, name + ".pt2")
    else:
        torch.jit.trace(model, inputs).save(name + ".pt")
    pnnxcmd = "../../src/pnnx " + name + (".pt2" if pt2 else ".pt") + " inputshape=[2,3,4],[2,1,1,1,1] inputshape2=[3,4,5],[3,1,1,1,1]"
    os.system(pnnxcmd)

    # an unsupported shape reference must not prevent later reshapes from converting
    output_types = {}
    with open(name + ".ncnn.param") as f:
        for line in f:
            fields = line.split()
            if fields and fields[0] in ("Tensor.reshape", "Reshape"):
                output_types[fields[4 + int(fields[2])]] = fields[0]
    if output_types.get("out0") != "Tensor.reshape" or output_types.get("out1") != "Reshape":
        print(name, "unexpected reshape conversions", output_types)
        return False
    return True


def test(pt2):
    reference_shapes = [((24,), (2, 1)), ((36,), (3, 1)), ((48,), (4, 1))]
    infer_shapes = [((2, 2, 6),), ((1, 6, 6),), ((3, 2, 6),)]
    static_infer_shapes = [((2, 2, 6),), ((1, 4, 6),), ((4, 1, 6),)]
    intermediate_shapes = [((2, 3, 4, 5),), ((3, 4, 6, 7),), ((4, 2, 8, 9),)]
    pool = nn.Sequential(nn.MaxPool2d(2), nn.MaxPool2d(3, stride=2, ceil_mode=True), nn.AvgPool2d(2, ceil_mode=True))
    cases = [
        # one dynamic output extent can be inferred after folding the static extent
        ("external", ExternalReference(), reference_shapes, (233, 233), (233,)),
        ("dynamic_external", ExternalReference(), [((24,), (2, 1)), ((30,), (3, 1)), ((48,), (2, 1))], (233, 233), (233,)),
        # matching input/output metadata with one dynamic extent allows noop elimination
        ("noop", ExternalReference(), [((2, 12), (2, 1)), ((3, 12), (3, 1)), ((4, 12), (4, 1))], (233, 233), (233,)),
        ("infer", InferDimension(), infer_shapes, (233,), (233,)),
        ("static_infer", InferDimension(), static_infer_shapes, (233,), (233,)),
        ("one_dimensional", OneDimensionalReference(), [((2, 3),), ((3, 4),), ((4, 5),)], (233,), (233,)),
        ("adjacent_infer", AdjacentInfer(), infer_shapes, (233,), (233,)),
        ("adjacent_reference", AdjacentReference(), [((2, 3, 4), (2, 1)), ((3, 4, 4), (3, 1)), ((4, 3, 4), (2, 1))], (233, 233), (233,)),
        ("unsqueeze_reference", UnsqueezeReference(), reference_shapes, (233, 233), (233,)),
        # identical shape expressions are shared, but each reshape infers its own size
        ("shared", SharedInfer(), [((24,), (2, 3), (48,)), ((48,), (3, 4), (96,)), ((16,), (2, 2), (32,))], (233, 233, 233), (233, 233)),
        # intermediate dimensions are dynamic only when conversion samples vary them
        ("intermediate_reference", IntermediateReference(), [((24,), (2, 3, 1)), ((36,), (3, 4, 1)), ((48,), (4, 2, 1))], (233, 233), (233,)),
        ("flatten", IntermediateFlatten(), intermediate_shapes, (233,), (233,)),
        ("batch_layout", IntermediateBatchLayout(), intermediate_shapes, (0,), (233,)),
        # the first pool produces 5x5 for both conversion samples and 6x6 at runtime
        ("pooling", pool, [((2, 3, 10, 10),), ((3, 3, 11, 11),), ((4, 3, 12, 12),)], (0,), (0,)),
        ("pooling_unbatched", pool, [((3, 10, 10),), ((3, 11, 11),), ((3, 12, 12),)], (233,), (233,)),
    ]
    if version.parse(torch.__version__) >= version.parse("1.13"):
        cases.append(("unflatten", IntermediateUnflatten(), [((2, 3, 4),), ((3, 4, 4),), ((4, 2, 4),)], (233,), (233,)))
        cases.append(("unflatten_reference", UnflattenReference(), [((24, 2), (2, 3, 1)), ((36, 2), (3, 4, 1)), ((48, 2), (4, 2, 1))], (233, 233), (233,)))
    for name, model, shapes, input_batch_axes, output_batch_axes in cases:
        if not run_case(pt2, name, model, shapes, input_batch_axes, output_batch_axes):
            return False

    # pt2 preserves symbolic products even if both samples flatten to six
    expected_params = {"6": '"4,*(0c,0h)"'} if pt2 else {"0": "4", "1": "6"}
    if not test_flatten(pt2, "static_flatten", PartialFlatten(), [((2, 3, 4),), ((3, 2, 4),), ((1, 6, 4),)], 233, expected_params):
        return False
    expected_params = {"6": '"0w,*(0c,0h)"'} if pt2 else {"6": '"0w,6"'}
    if not test_flatten(pt2, "mixed_flatten", PartialFlatten(), [((2, 3, 4),), ((3, 2, 5),), ((1, 6, 7),)], 233, expected_params):
        return False
    expected_params = {"6": '"0w,4,*(0c,0n)"', "12": "0", "13": "0"} if pt2 else {"6": '"0w,4,6"', "12": "0", "13": "0"}
    if not test_flatten(pt2, "batch_flatten", BatchFlatten(), [((2, 3, 4, 5),), ((3, 2, 4, 7),), ((1, 6, 4, 9),)], 0, expected_params):
        return False

    return test_unsupported_reference(pt2)


if __name__ == "__main__":
    if version.parse(torch.__version__) < version.parse('2.16') and not test(False):
        exit(1)
    if version.parse(torch.__version__) >= version.parse('2.11') and not test(True):
        exit(1)
