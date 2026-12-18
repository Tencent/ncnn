# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import subprocess

import torch
import torch.nn.functional as F

from common import inputs, layer, pnnx, save_caffe

def test():
    torch.manual_seed(0)
    shapes = [(1, 4, 7, 8), (1, 2, 6, 12), (1, 6, 4, 5), (1, 8), (1, 4, 8), (1, 4), (1, 2, 4), (1, 4, 3, 4)]
    x, y, z, u, v = [torch.rand(shape) for shape in shapes[:5]]
    proto = inputs(shapes)
    proto += layer('signed', 'Power', ['data0'], ['x'], 'power_param { scale: 2 shift: -1 }')
    x = x * 2 - 1
    a = []

    proto += layer('reshape', 'Reshape', ['x'], ['flat'], 'reshape_param { shape { dim: 0 dim: 4 dim: -1 } }')
    proto += layer('permute', 'Permute', ['flat'], ['out'], 'permute_param { order: 0 order: 2 order: 1 }')
    a.append(x.reshape(1, 4, -1).permute(0, 2, 1))
    proto += layer('default', 'Permute', ['x'], ['default'])
    a.append(x)
    proto += layer('partial', 'Permute', ['x'], ['partial'], 'permute_param { order: 0 order: 3 }')
    a.append(x.permute(0, 3, 1, 2))
    proto += layer('merge', 'Reshape', ['x'], ['merge'], 'reshape_param { axis: 2 num_axes: 2 shape { dim: -1 } }')
    a.append(x.reshape(1, 4, 56))
    proto += layer('insert', 'Reshape', ['x'], ['insert'], 'reshape_param { axis: -1 num_axes: 0 shape { dim: 1 } }')
    a.append(x.reshape(1, 4, 7, 8, 1))
    proto += layer('flatten', 'Flatten', ['x'], ['flatten'], 'flatten_param { axis: 1 end_axis: 2 }')
    a.append(x.flatten(1, 2))

    for stride in (1, 2, 3):
        name = 'reorg%d' % stride
        proto += layer(name, 'Reorg', ['data1'], [name], 'reorg_param { stride: %d }' % stride)
        h, w = y.shape[2] // stride, y.shape[3] // stride
        r = y.reshape(1, 2, h, stride, w, stride)
        a.append(r.permute(0, 1, 3, 5, 2, 4).reshape(1, 2 * stride * stride, h, w))

    for group in (1, 2, 3, 6):
        name = 'shuffle%d' % group
        proto += layer(name, 'ShuffleChannel', ['data2'], [name], 'shuffle_channel_param { group: %d }' % group)
        a.append(z.reshape(1, group, 6 // group, 4, 5).transpose(1, 2).reshape_as(z))

    proto += layer('crop2', 'Crop', ['data3', 'data5'], ['crop2'], 'crop_param { axis: 1 offset: 2 }')
    a.append(u[:, 2:6])
    proto += layer('crop3', 'Crop', ['data4', 'data6'], ['crop3'], 'crop_param { axis: 1 offset: 1 offset: 2 }')
    a.append(v[:, 1:3, 2:6])
    proto += layer('crop4', 'Crop', ['x', 'data7'], ['crop4'], 'crop_param { axis: 2 offset: 1 offset: 2 }')
    a.append(x[:, :, 1:4, 2:6])

    for name, params, cropped, size in [
        ('interp_size', 'height: 11 width: 13', x, (11, 13)),
        ('interp_zoom', 'zoom_factor: 2', x, (13, 15)),
        ('interp_shrink', 'shrink_factor: 2', x, (4, 4)),
        ('interp_shrink_zoom', 'shrink_factor: 2 zoom_factor: 3', x, (10, 10)),
        ('interp_crop', 'pad_beg: -1 pad_end: -2 height: 5 width: 6', x[:, :, 1:-2, 1:-2], (5, 6)),
        ('interp_crop_zoom', 'pad_beg: -1 pad_end: -1 zoom_factor: 2', x[:, :, 1:-1, 1:-1], (9, 11)),
        ('interp_singleton', 'height: 1 width: 1', x, (1, 1))]:
        proto += layer(name, 'Interp', ['x'], [name], 'interp_param { %s }' % params)
        a.append(F.interpolate(cropped, size=size, mode='bilinear', align_corners=True))

    proto += layer('slice', 'Slice', ['x'], ['a', 'b'], 'slice_param { axis: 1 slice_point: 1 }')
    a.extend([x[:, :1], x[:, 1:]])
    proto += layer('three', 'Slice', ['x'], ['c', 'd', 'e'], 'slice_param { axis: 1 slice_point: 1 slice_point: 3 }')
    proto += layer('inplace', 'ReLU', ['d'], ['d'])
    a.extend([x[:, :1], x[:, 3:], x[:, 1:3].relu()])
    proto += layer('split', 'Split', ['x'], ['f', 'g'])
    a.extend([x, x])
    proto += layer('equal', 'Slice', ['x'], ['h', 'i'], 'slice_param { axis: 1 }')
    proto += layer('silence', 'Silence', ['h'], [])
    a.append(x[:, 2:])

    proto += layer('relu', 'ReLU', ['x'], ['relu'])
    for i, (axis, field) in enumerate([(2, 'axis'), (-1, 'axis'), (2, 'concat_dim')]):
        name = 'cat%d' % i
        proto += layer(name, 'Concat', ['x', 'relu'], [name], 'concat_param { %s: %d }' % (field, axis))
        a.append(torch.cat([x, x.relu()], axis))
    for i, (axis, field) in enumerate([(2, 'axis'), (-1, 'axis'), (2, 'slice_dim')]):
        name = 'slice%d' % i
        params = 'slice_param { %s: %d slice_point: 2 }' % (field, axis)
        proto += layer(name, 'Slice', ['x'], [name + 'a', name + 'b'], params)
        a.extend(torch.split(x, [2, x.shape[axis] - 2], dim=axis))

    for scale_train in (False, True):
        for ratio in (0., .25, .75):
            name = 'dropout%d' % len(a)
            params = 'dropout_param { dropout_ratio: %s scale_train: %s }' % (ratio, str(scale_train).lower())
            proto += layer(name, 'Dropout', ['x'], [name], params)
            a.append(x if scale_train else x * (1. - ratio))

    for axis, tiles in [(0, 1), (1, 1), (1, 3), (2, 2), (-1, 2)]:
        name = 'tile%d' % len(a)
        proto += layer(name, 'Tile', ['x'], [name], 'tile_param { axis: %d tiles: %d }' % (axis, tiles))
        sizes = [1] * x.ndim
        sizes[axis] = tiles
        a.append(x.repeat(*sizes))

    save_caffe("test_caffe_layout_ops", proto)
    subprocess.run([pnnx, "test_caffe_layout_ops.prototxt", "fp16=0"], check=True)

    import test_caffe_layout_ops_pnnx
    b = test_caffe_layout_ops_pnnx.test_inference()

    import test_caffe_layout_ops_ncnn
    c = test_caffe_layout_ops_ncnn.test_inference()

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
