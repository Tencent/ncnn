# SPDX-License-Identifier: BSD-3-Clause

import importlib
from pathlib import Path
import subprocess

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import torch


def convert(name, nodes, constants, outputs, dynamic=False):
    prefix = 'test_onnx_singleton_' + name
    # Vary two dimensions so a reshape cannot be inferred from a static size and -1.
    shape = ['n', 'm', 4] if dynamic else [2, 3, 4]
    # Exercise raw_data and int64_data initializers in the same graph.
    initializers = []
    for key in sorted({key for node in nodes for key in node.input} & constants.keys()):
        value = np.asarray(constants[key], dtype=np.int64)
        if key == 'last':
            initializers.append(numpy_helper.from_array(value, key))
        else:
            initializers.append(helper.make_tensor(key, TensorProto.INT64, value.shape, value.reshape(-1)))
    graph = helper.make_graph(
        nodes, prefix,
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info(key, TensorProto.FLOAT, dims) for key, dims in outputs.items()],
        initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, prefix + '.onnx')
    args = ['../../src/pnnx', prefix + '.onnx', 'inputshape=[2,3,4]', 'fp16=0']
    if dynamic:
        args.append('inputshape2=[5,6,4]')
    subprocess.run(args, check=True)
    return prefix, importlib.import_module(prefix + '_pnnx').Model().eval()


def check_outputs(prefix, model, reference):
    # Use the same input as the generated ncnn test driver.
    torch.manual_seed(0)
    x = torch.rand(2, 3, 4)
    expected = reference(x)
    for backend, actual in [('pnnx', model(x)), ('ncnn', importlib.import_module(prefix + '_ncnn').test_inference())]:
        assert len(actual) == len(expected), (prefix, backend)
        for i, (a, b) in enumerate(zip(actual, expected)):
            assert a.shape == b.shape, (prefix, backend, i, a.shape, b.shape)
            assert torch.allclose(a, b, rtol=1e-5, atol=1e-6), (prefix, backend, i, a, b)


def test_reductions():
    prefix, model = convert('axes', [
        helper.make_node('ReduceSum', ['x', 'last'], ['sum'], keepdims=0),
        helper.make_node('ReduceLogSumExp', ['x', 'one'], ['lse'], keepdims=1),
        helper.make_node('ReduceSum', ['x', 'both'], ['multi'], keepdims=0),
    ], {'last': [-1], 'one': [1], 'both': [1, 2]},
       {'sum': [2, 3], 'lse': [2, 1, 4], 'multi': [2]})

    # PyTorch accepts a scalar dim too. Check the actual ncnn axes arrays.
    params = Path(prefix + '.ncnn.param').read_text().splitlines()
    axes = [field for line in params if line.startswith('Reduction ')
            for field in line.split() if field.startswith('-23303=')]
    assert sorted(axes) == ['-23303=1,1', '-23303=1,2', '-23303=2,1,2'], axes
    check_outputs(prefix, model, lambda x: (x.sum(-1), x.logsumexp(1, keepdim=True), x.sum((1, 2))))


def test_indexing():
    prefix, model = convert('indices', [
        helper.make_node('Gather', ['x', 'scalar'], ['selected'], axis=1),
        helper.make_node('Gather', ['x', 'one'], ['kept'], axis=1),
        helper.make_node('Gather', ['x', 'one'], ['negative_axis'], axis=-2),
        helper.make_node('Gather', ['x', 'last'], ['tail'], axis=2),
        helper.make_node('Slice', ['x', 'one', 'three', 'one', 'one'], ['slice']),
    ], {'last': [-1], 'scalar': 1, 'one': [1], 'three': [3]},
       {'selected': [2, 4], 'kept': [2, 1, 4], 'negative_axis': [2, 1, 4],
        'tail': [2, 3, 1], 'slice': [2, 2, 4]})
    check_outputs(prefix, model, lambda x: (x[:, 1], x[:, 1:2], x[:, 1:2], x[:, :, -1:], x[:, 1:3]))


def test_dynamic_reshape():
    # Keep the first dimension dynamic so Shape cannot be constant-folded.
    for op in ('Slice', 'Gather', 'Unsqueeze', 'SqueezeReshape'):
        nodes = [helper.make_node('Shape', ['x'], ['shape'])]
        if op == 'Slice':
            nodes.append(helper.make_node('Slice', ['shape', 'zero', 'one', 'zero', 'one'], ['n']))
        elif op == 'Gather':
            nodes.append(helper.make_node('Gather', ['shape', 'zero'], ['n'], axis=0))
        elif op == 'SqueezeReshape':
            nodes.append(helper.make_node('Slice', ['shape', 'zero', 'one', 'zero', 'one'], ['vec']))
            nodes.append(helper.make_node('Squeeze', ['vec', 'zero'], ['size']))
            nodes.append(helper.make_node('Reshape', ['size', 'one'], ['n'], allowzero=0))
        else:
            nodes.append(helper.make_node('Gather', ['shape', 'scalar'], ['size'], axis=0))
            nodes.append(helper.make_node('Unsqueeze', ['size', 'zero'], ['n']))
        nodes.append(helper.make_node('Concat', ['n', 'infer'], ['target'], axis=0))
        nodes.append(helper.make_node('Reshape', ['x', 'target'], ['y']))
        constants = {'zero': [0], 'one': [1], 'scalar': 0, 'infer': [-1]}
        _, model = convert(op, nodes, constants, {'y': ['n', 'k']}, dynamic=True)
        for n, m in ((2, 3), (7, 5)):
            x = torch.arange(n * m * 4, dtype=torch.float32).reshape(n, m, 4)
            assert torch.equal(model(x), x.reshape(n, -1))


if __name__ == '__main__':
    test_reductions()
    test_indexing()
    test_dynamic_reshape()
