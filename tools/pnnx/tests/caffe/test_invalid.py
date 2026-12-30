# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

from pathlib import Path
import subprocess
import tempfile

import torch

from common import encode_weights, input_layer, save_caffe, weight_layer

def rejected(prototxt, reason, weights=b""):
    save_caffe("invalid", prototxt, weights)
    pnnx = str(Path("../../src/pnnx").resolve())
    with tempfile.TemporaryDirectory() as directory:
        result = subprocess.run([pnnx, str(Path("invalid.prototxt").resolve())],
                                cwd=directory, capture_output=True, text=True)
        if any(Path(directory).iterdir()):
            return False
    if result.returncode <= 0 or reason not in result.stderr:
        print(prototxt, result.stderr)
        return False
    return True

def test_layers():
    for shape, kind, params in [
        ((1, 4, 7, 8), "Convolution", "convolution_param { num_output: 4 kernel_size: 1 axis: 0 }"),
        ((1, 4, 7, 8), "Convolution", "convolution_param { num_output: 4 kernel_size: 1 group: 3 }"),
        ((1, 4, 7, 8), "Pooling", "pooling_param { pool: STOCHASTIC kernel_size: 2 }"),
        ((1, 4, 7, 8), "Pooling", "pooling_param { kernel_size: 2 stride: 0 }"),
        ((1, 1, 4, 4), "Pooling", "pooling_param { pool: AVE kernel_size: 2 stride: 4 }"),
        ((1, 1, 4, 4), "Pooling", "pooling_param { pool: AVE kernel_size: 2 stride: 5 }"),
        ((1, 4, 7, 8), "InnerProduct", "inner_product_param { num_output: 2 axis: 0 }"),
        ((1, 4, 7, 8), "InnerProduct", "inner_product_param { num_output: 2 }"),
        ((1, 4, 7, 8), "BatchNorm", ""),
        ((1, 4, 7, 8), "Scale", "scale_param { axis: 5 }"),
        ((1, 4, 7, 8), "Tile", "tile_param { axis: 1 tiles: 0 }"),
        ((1, 4, 7, 8), "Tile", "tile_param { axis: 4 tiles: 2 }"),
        ((1, 4, 7, 8), "Tile", "tile_param { axis: 0 tiles: 2 }"),
        ((1, 4, 7, 8), "Exp", "exp_param { base: 0 }"),
        ((1, 4, 7, 8), "Exp", "exp_param { base: -2 }"),
        ((1, 4, 7, 8), "Log", "log_param { base: 0 }"),
        ((1, 4, 7, 8), "Log", "log_param { base: -2 }"),
        ((1, 4, 7, 8), "Log", "log_param { base: 1 }"),
        ((1, 4, 4, 4), "Reorg", "reorg_param { stride: 2 reverse: true }"),
        ((1, 536870912, 2, 2), "Reorg", "reorg_param { stride: 2 }"),
        ((1, 2, 3, 4, 5, 6), "Permute", "permute_param { order: 0 order: 2 }"),
        ((1, 3, 4), "LRN", ""),
        ((1, 3, 2, 4), "LRN", "lrn_param { norm_region: WITHIN_CHANNEL local_size: 2 }"),
        ((1, 3, 2, 4), "LRN", "lrn_param { norm_region: ACROSS_CHANNELS local_size: 2 }"),
        ((1, 3, 4, 5), "Reduction", "reduction_param { axis: 4 }"),
        ((2, 3, 4, 5), "Reduction", "reduction_param { axis: 0 }"),
        ((1, 3, 2, 3), "ArgMax", "argmax_param { top_k: 18 }"),
        ((1, 3, 1, 3), "ArgMax", "argmax_param { top_k: 1 }"),
        ((1, 6, 1, 1), "ArgMax", "argmax_param { axis: 1 top_k: 2 out_max_val: true }"),
        ((1, 3, 2, 3), "ArgMax", "argmax_param { top_k: 0 }"),
        ((1, 3, 2, 3), "ArgMax", "argmax_param { axis: 1 }"),
        ((1, 3, 2, 3), "ArgMax", "argmax_param { axis: 1 top_k: 2 out_max_val: true }"),
        ((2, 3, 2, 3), "ArgMax", ""),
    ]:
        proto = input_layer(shape)
        proto += 'layer { name: "op" type: "%s" bottom: "data" top: "out" %s }' % (kind, params)
        if not rejected(proto, kind):
            return False

    # wrong weight layout with the correct element count
    proto = """
input: "data" input_shape { dim: 1 dim: 2 dim: 3 dim: 3 }
layer { name: "conv" type: "Convolution" bottom: "data" top: "out"
    convolution_param { num_output: 4 kernel_size: 1 bias_term: false } }
"""
    weights = encode_weights(weight_layer("conv", "Convolution", torch.ones(2, 4, 1, 1)))
    return rejected(proto, "weight shape", weights)

def test_shared_input():
    proto = """
input: "x" input_shape { dim: 1 dim: 1 dim: 2 dim: 3 }
input: "w" input_shape { dim: 2 dim: 3 }
input: "y" input_shape { dim: 2 dim: 3 }
"""
    scale = 'layer { name: "scale" type: "Scale" bottom: "x" bottom: "w" top: "out" scale_param { axis: 2 } }'
    add = 'layer { name: "sum" type: "Eltwise" bottom: "w" bottom: "y" top: "sum" }'
    for layers in (scale + add, add + scale):
        if not rejected(proto + layers, "batch"):
            return False

    # embed indices cannot share storage with a floating point branch
    weights = encode_weights(weight_layer("embed", "Embed", torch.ones(7, 5)))
    for bottom, branch in [
        ("computed", 'layer { name: "floating" type: "Power" bottom: "data" top: "computed" power_param { scale: 1 } }'),
        ("data", 'layer { name: "floating" type: "ReLU" bottom: "data" top: "out" }'),
        ("indices", 'layer { name: "split" type: "Split" bottom: "data" top: "indices" top: "floats" }'
                    'layer { name: "floating" type: "ReLU" bottom: "floats" top: "out" }'),
    ]:
        proto = input_layer((4,)) + branch + """
layer { name: "embed" type: "Embed" bottom: "%s" top: "embedding"
    embed_param { input_dim: 7 num_output: 5 bias_term: false } }
""" % bottom
        if not rejected(proto, "indices", weights):
            return False
    return True

def test_lstm():
    weights = encode_weights(weight_layer("lstm", "LSTM", torch.ones(16, 3), torch.zeros(16), torch.ones(16, 4)))
    lstm = 'layer { name: "lstm" type: "LSTM" bottom: "data" top: "seq" recurrent_param { num_output: 4 } }'
    x = input_layer((5, 1, 3))
    softmax = 'layer { name: "softmax" type: "Softmax" bottom: "data" top: "prob" softmax_param { axis: 1 } }'
    scale = 'layer { name: "scale" type: "Scale" bottom: "values" bottom: "data" top: "out" }'
    for layers in (softmax + lstm, lstm + softmax):
        if not rejected(x + layers, "batch", weights):
            return False
    for layers in (scale + lstm, lstm + scale):
        if not rejected(x + input_layer((1, 5, 1, 3), "values") + layers, "batch", weights):
            return False

    for layer in [
        'layer { name: "cat" type: "Concat" bottom: "seq" bottom: "seq" top: "out" concat_param { axis: 1 } }',
        'layer { name: "tile" type: "Tile" bottom: "seq" top: "out" tile_param { axis: 1 tiles: 2 } }',
    ]:
        if not rejected(x + lstm + layer, "batch", weights):
            return False

    for shape in [(5, 2, 3), (1, 1, 5, 3), (5, 4)]:
        if not rejected(input_layer(shape) + lstm, "LSTM", weights):
            return False
    for params in ["num_output: 0", "num_output: 4 expose_hidden: true"]:
        proto = x + 'layer { name: "lstm" type: "LSTM" bottom: "data" top: "out" recurrent_param { %s } }' % params
        if not rejected(proto, "LSTM", weights):
            return False

    # continuation must fail before export
    for shape, mask in [((5, 3), (5,)), ((5, 3), (5, 1)), ((5, 1, 3), (5,)), ((5, 1, 3), (5, 1)), ((5, 1, 3), (4, 1))]:
        proto = input_layer(shape) + input_layer(mask, "cont")
        proto += 'layer { name: "lstm" type: "LSTM" bottom: "data" bottom: "cont" top: "out" recurrent_param { num_output: 4 } }'
        if not rejected(proto, "continuation", weights):
            return False
    return True

def test_detection():
    prior = 'layer { name: "prior" type: "PriorBox" bottom: "feature" bottom: "image" top: "out" prior_box_param { min_size: 2 } }'
    for n, m in [(2, 1), (1, 2), (2, 2)]:
        proto = input_layer((n, 8, 2, 2), "feature") + input_layer((m, 3, 8, 8), "image")
        if not rejected(proto + prior, "PriorBox"):
            return False

    # even a single region has no image batch axis
    proto = input_layer((1, 3, 8, 8), "image") + input_layer((1, 5), "rois")
    proto += 'layer { name: "roi" type: "ROIPooling" bottom: "image" bottom: "rois" top: "feature" roi_pooling_param { pooled_h: 2 pooled_w: 2 } }'
    if not rejected(proto + prior, "incompatible batch axis"):
        return False

    for params in [
        "", "code_type: CORNER", "code_type: CENTER_SIZE share_location: false",
        "code_type: CENTER_SIZE background_label_id: 1",
        "code_type: CENTER_SIZE variance_encoded_in_target: true",
        "code_type: CENTER_SIZE nms_param { eta: 0.5 }",
    ]:
        proto = """
input: "loc" input_shape { dim: 1 dim: 4 }
input: "conf" input_shape { dim: 1 dim: 2 }
input: "prior" input_shape { dim: 1 dim: 2 dim: 4 }
layer { name: "detection" type: "DetectionOutput" bottom: "loc" bottom: "conf" bottom: "prior" top: "out"
    detection_output_param { num_classes: 2 %s } }
""" % params
        if not rejected(proto, "DetectionOutput"):
            return False

    # the number of proposals is only known at runtime
    proto = """
input: "feature" input_shape { dim: 1 dim: 8 dim: 128 dim: 128 }
input: "scores" input_shape { dim: 1 dim: 18 dim: 1 dim: 2 }
input: "deltas" input_shape { dim: 1 dim: 36 dim: 1 dim: 2 }
input: "info" input_shape { dim: 1 dim: 3 }
layer { name: "proposal" type: "Python" bottom: "scores" bottom: "deltas" bottom: "info" top: "rois"
    python_param { module: "rpn.proposal_layer" layer: "ProposalLayer" param_str: "feat_stride: 64" } }
"""
    for kind, params in [
        ("ROIPooling", "roi_pooling_param { pooled_h: 2 pooled_w: 2 }"),
        ("PSROIPooling", "psroi_pooling_param { output_dim: 2 group_size: 2 spatial_scale: 1 }"),
        ("ROIAlign", "roi_align_param { pooled_h: 2 pooled_w: 2 }"),
    ]:
        roi = 'layer { name: "roi" type: "%s" bottom: "feature" bottom: "rois" top: "out" %s }' % (kind, params)
        if not rejected(proto + roi, "multi-ROI"):
            return False
    return True

def test():
    return test_layers() and test_shared_input() and test_lstm() and test_detection()

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
