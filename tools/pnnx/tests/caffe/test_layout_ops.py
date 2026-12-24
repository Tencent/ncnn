# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn.functional as F

from common import save_caffe

prototxt = """
input: "data0" input_shape { dim: 1 dim: 4 dim: 7 dim: 8 }
input: "data1" input_shape { dim: 1 dim: 2 dim: 6 dim: 12 }
input: "data2" input_shape { dim: 1 dim: 6 dim: 4 dim: 5 }
input: "data3" input_shape { dim: 1 dim: 8 }
input: "data4" input_shape { dim: 1 dim: 4 dim: 8 }
input: "data5" input_shape { dim: 1 dim: 4 }
input: "data6" input_shape { dim: 1 dim: 2 dim: 4 }
input: "data7" input_shape { dim: 1 dim: 4 dim: 3 dim: 4 }

layer { name: "signed" type: "Power" bottom: "data0" top: "x" power_param { scale: 2 shift: -1 } }
layer { name: "reshape" type: "Reshape" bottom: "x" top: "flat" reshape_param { shape { dim: 0 dim: 4 dim: -1 } } }
layer { name: "permute" type: "Permute" bottom: "flat" top: "out" permute_param { order: 0 order: 2 order: 1 } }
layer { name: "default" type: "Permute" bottom: "x" top: "default" }
layer { name: "partial" type: "Permute" bottom: "x" top: "partial" permute_param { order: 0 order: 3 } }
layer { name: "merge" type: "Reshape" bottom: "x" top: "merge" reshape_param { axis: 2 num_axes: 2 shape { dim: -1 } } }
layer { name: "insert" type: "Reshape" bottom: "x" top: "insert" reshape_param { axis: -1 num_axes: 0 shape { dim: 1 } } }
layer { name: "flatten" type: "Flatten" bottom: "x" top: "flatten" flatten_param { axis: 1 end_axis: 2 } }

layer { name: "reorg1" type: "Reorg" bottom: "data1" top: "reorg1" reorg_param { stride: 1 } }
layer { name: "reorg2" type: "Reorg" bottom: "data1" top: "reorg2" reorg_param { stride: 2 } }
layer { name: "reorg3" type: "Reorg" bottom: "data1" top: "reorg3" reorg_param { stride: 3 } }
layer { name: "shuffle1" type: "ShuffleChannel" bottom: "data2" top: "shuffle1" shuffle_channel_param { group: 1 } }
layer { name: "shuffle2" type: "ShuffleChannel" bottom: "data2" top: "shuffle2" shuffle_channel_param { group: 2 } }
layer { name: "shuffle3" type: "ShuffleChannel" bottom: "data2" top: "shuffle3" shuffle_channel_param { group: 3 } }
layer { name: "shuffle6" type: "ShuffleChannel" bottom: "data2" top: "shuffle6" shuffle_channel_param { group: 6 } }

layer { name: "crop2" type: "Crop" bottom: "data3" bottom: "data5" top: "crop2" crop_param { axis: 1 offset: 2 } }
layer { name: "crop3" type: "Crop" bottom: "data4" bottom: "data6" top: "crop3" crop_param { axis: 1 offset: 1 offset: 2 } }
layer { name: "crop4" type: "Crop" bottom: "x" bottom: "data7" top: "crop4" crop_param { axis: 2 offset: 1 offset: 2 } }
layer { name: "interp_size" type: "Interp" bottom: "x" top: "interp_size" interp_param { height: 11 width: 13 } }
layer { name: "interp_zoom" type: "Interp" bottom: "x" top: "interp_zoom" interp_param { zoom_factor: 2 } }
layer { name: "interp_shrink" type: "Interp" bottom: "x" top: "interp_shrink" interp_param { shrink_factor: 2 } }
layer { name: "interp_shrink_zoom" type: "Interp" bottom: "x" top: "interp_shrink_zoom"
    interp_param { shrink_factor: 2 zoom_factor: 3 } }
layer { name: "interp_crop" type: "Interp" bottom: "x" top: "interp_crop"
    interp_param { pad_beg: -1 pad_end: -2 height: 5 width: 6 } }
layer { name: "interp_crop_zoom" type: "Interp" bottom: "x" top: "interp_crop_zoom"
    interp_param { pad_beg: -1 pad_end: -1 zoom_factor: 2 } }
layer { name: "interp_singleton" type: "Interp" bottom: "x" top: "interp_singleton" interp_param { height: 1 width: 1 } }

layer { name: "slice" type: "Slice" bottom: "x" top: "a" top: "b" slice_param { axis: 1 slice_point: 1 } }
layer { name: "three" type: "Slice" bottom: "x" top: "c" top: "d" top: "e" slice_param { axis: 1 slice_point: 1 slice_point: 3 } }
layer { name: "inplace" type: "ReLU" bottom: "d" top: "d" }
layer { name: "split" type: "Split" bottom: "x" top: "f" top: "g" }
layer { name: "equal" type: "Slice" bottom: "x" top: "h" top: "i" slice_param { axis: 1 } }
layer { name: "silence" type: "Silence" bottom: "h" }

layer { name: "relu" type: "ReLU" bottom: "x" top: "relu" }
layer { name: "cat0" type: "Concat" bottom: "x" bottom: "relu" top: "cat0" concat_param { axis: 2 } }
layer { name: "cat1" type: "Concat" bottom: "x" bottom: "relu" top: "cat1" concat_param { axis: -1 } }
layer { name: "cat2" type: "Concat" bottom: "x" bottom: "relu" top: "cat2" concat_param { concat_dim: 2 } }
layer { name: "slice0" type: "Slice" bottom: "x" top: "slice0a" top: "slice0b" slice_param { axis: 2 slice_point: 2 } }
layer { name: "slice1" type: "Slice" bottom: "x" top: "slice1a" top: "slice1b" slice_param { axis: -1 slice_point: 2 } }
layer { name: "slice2" type: "Slice" bottom: "x" top: "slice2a" top: "slice2b" slice_param { slice_dim: 2 slice_point: 2 } }

layer { name: "dropout0" type: "Dropout" bottom: "x" top: "dropout0" dropout_param { dropout_ratio: 0.0 scale_train: false } }
layer { name: "dropout1" type: "Dropout" bottom: "x" top: "dropout1" dropout_param { dropout_ratio: 0.25 scale_train: false } }
layer { name: "dropout2" type: "Dropout" bottom: "x" top: "dropout2" dropout_param { dropout_ratio: 0.75 scale_train: true } }
layer { name: "tile0" type: "Tile" bottom: "x" top: "tile0" tile_param { axis: 0 tiles: 1 } }
layer { name: "tile1" type: "Tile" bottom: "x" top: "tile1" tile_param { axis: 1 tiles: 1 } }
layer { name: "tile2" type: "Tile" bottom: "x" top: "tile2" tile_param { axis: 1 tiles: 3 } }
layer { name: "tile3" type: "Tile" bottom: "x" top: "tile3" tile_param { axis: 2 tiles: 2 } }
layer { name: "tile4" type: "Tile" bottom: "x" top: "tile4" tile_param { axis: -1 tiles: 2 } }
"""

def interp(x, size):
    return F.interpolate(x, size, mode="bilinear", align_corners=True)

def test():
    torch.manual_seed(0)
    x = torch.rand(1, 4, 7, 8) * 2 - 1
    y = torch.rand(1, 2, 6, 12)
    z = torch.rand(1, 6, 4, 5)
    u = torch.rand(1, 8)
    v = torch.rand(1, 4, 8)

    # reference inference
    a = (
        x.reshape(1, 4, -1).permute(0, 2, 1),
        x,
        x.permute(0, 3, 1, 2),
        x.reshape(1, 4, 56),
        x.unsqueeze(-1),
        x.flatten(1, 2),

        y,
        F.pixel_unshuffle(y, 2),
        F.pixel_unshuffle(y, 3),
        z,
        z.reshape(1, 2, 3, 4, 5).transpose(1, 2).reshape_as(z),
        z.reshape(1, 3, 2, 4, 5).transpose(1, 2).reshape_as(z),
        z,

        u[:, 2:6],
        v[:, 1:3, 2:6],
        x[:, :, 1:4, 2:6],
        interp(x, (11, 13)),
        interp(x, (13, 15)),
        interp(x, (4, 4)),
        interp(x, (10, 10)),
        interp(x[:, :, 1:-2, 1:-2], (5, 6)),
        interp(x[:, :, 1:-1, 1:-1], (9, 11)),
        interp(x, (1, 1)),

        x[:, :1], x[:, 1:],
        x[:, :1], x[:, 3:], x[:, 1:3].relu(),
        x, x,
        x[:, 2:],

        torch.cat((x, x.relu()), 2),
        torch.cat((x, x.relu()), -1),
        torch.cat((x, x.relu()), 2),
        *torch.split(x, (2, 5), dim=2),
        *torch.split(x, (2, 6), dim=-1),
        *torch.split(x, (2, 5), dim=2),

        x, x * .75, x,
        x, x,
        x.repeat(1, 3, 1, 1),
        x.repeat(1, 1, 2, 1),
        x.repeat(1, 1, 1, 2),
    )

    # save caffe
    save_caffe("test_caffe_layout_ops", prototxt)

    # caffe to pnnx and ncnn
    import os
    if os.system("../../src/pnnx test_caffe_layout_ops.prototxt fp16=0") != 0:
        return False

    # pnnx inference
    import test_caffe_layout_ops_pnnx
    b = test_caffe_layout_ops_pnnx.test_inference()

    # ncnn inference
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
