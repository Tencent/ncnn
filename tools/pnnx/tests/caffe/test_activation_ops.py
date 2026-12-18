# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import subprocess

import torch
import torch.nn.functional as F

from common import input_layer, layer, pnnx, save_caffe

def test():
    torch.manual_seed(0)
    x = torch.rand(1, 4, 7, 8)
    proto = input_layer(x.shape)
    a = []

    proto += layer('signed', 'Power', ['data'], ['x'], 'power_param { scale: 16 shift: -8 }')
    x = x * 16 - 8
    for name, kind, params, ref in [
        ('relu_default', 'ReLU', '', F.relu(x)),
        ('relu_zero_slope', 'ReLU', 'relu_param { negative_slope: 0 engine: CAFFE }', F.relu(x)),
        ('relu_leaky', 'ReLU', 'relu_param { negative_slope: 0.2 engine: CAFFE }', F.leaky_relu(x, .2)),
        ('elu_default', 'ELU', '', F.elu(x)),
        ('softmax_default', 'Softmax', '', F.softmax(x, dim=1)),
        ('softmax_engine', 'Softmax', 'softmax_param { axis: 2 engine: CAFFE }', F.softmax(x, dim=2)),
        ('softmax_parameter_scope', 'Softmax',
         'softmax_param { axis: 2 } concat_param { axis: 1 } slice_param { slice_dim: 3 }', F.softmax(x, dim=2)),
        ('sigmoid_engine', 'Sigmoid', 'sigmoid_param { engine: CAFFE }', x.sigmoid()),
        ('tanh_engine', 'TanH', 'tanh_param { engine: CAFFE }', x.tanh()),
        ('softmax_negative_axis', 'Softmax', 'softmax_param { axis: -1 }', F.softmax(x, dim=-1)),
        ('elu', 'ELU', 'elu_param { alpha: 0.3 }', F.elu(x, .3)),
        ('relu6', 'ReLU6', '', F.relu6(x)),
        ('abs', 'AbsVal', '', x.abs()),
        ('sigmoid', 'Sigmoid', '', x.sigmoid()),
        ('tanh', 'TanH', '', x.tanh()),
        ('bnll', 'BNLL', '', F.softplus(x)),
        ('threshold', 'Threshold', 'threshold_param { threshold: 0.2 }', (x > .2).float())]:
        proto += layer(name, kind, ['x'], [name], params)
        a.append(ref)

    proto += layer('large', 'Power', ['x'], ['large'], 'power_param { scale: 12.5 }')
    proto += layer('bnll_large', 'BNLL', ['large'], ['bnll_large'])
    a.append(F.softplus(x * 12.5))

    for i, threshold in enumerate((0., .25)):
        name = 'boundary%d' % i
        proto += layer('clip%d' % i, 'ReLU', ['x'], ['clip%d' % i])
        proto += layer('shift%d' % i, 'Power', ['clip%d' % i], ['shift%d' % i], 'power_param { shift: %s }' % threshold)
        proto += layer(name, 'Threshold', ['shift%d' % i], [name], 'threshold_param { threshold: %s }' % threshold)
        a.append((x > 0).float())

    proto += layer('softplus_first', 'BNLL', ['x'], ['soft'])
    proto += layer('softplus_second', 'BNLL', ['soft'], ['soft'])
    proto += layer('threshold_first', 'Threshold', ['soft'], ['mask'], 'threshold_param { threshold: 1 }')
    proto += layer('threshold_second', 'Threshold', ['mask'], ['mask'], 'threshold_param { threshold: 0.5 }')
    proto += layer('multiply', 'Eltwise', ['soft', 'mask'], ['masked'], 'eltwise_param { operation: PROD }')
    proto += layer('flatten', 'Flatten', ['masked'], ['out'], 'flatten_param { axis: 1 }')
    soft = F.softplus(F.softplus(x))
    mask = ((soft > 1.).float() > .5).float()
    a.append((soft * mask).flatten(1))

    save_caffe("test_caffe_activation_ops", proto)
    subprocess.run([pnnx, "test_caffe_activation_ops.prototxt", "fp16=0"], check=True)

    import test_caffe_activation_ops_pnnx
    b = test_caffe_activation_ops_pnnx.test_inference()

    import test_caffe_activation_ops_ncnn
    c = test_caffe_activation_ops_ncnn.test_inference()

    if len(a) != len(b) or len(a) != len(c):
        return False
    for a0, b0, c0 in zip(a, b, c):
        if a0.shape != b0.shape or a0.shape != c0.shape:
            return False
        if not torch.allclose(a0, b0, 1e-4, 1e-5) or not torch.allclose(a0, c0, 1e-4, 1e-5):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
