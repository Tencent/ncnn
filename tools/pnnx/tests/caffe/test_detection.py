# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import importlib
import math
from unittest import mock

import torch

from common import inference, input_layer, save_caffe

prototxt = """
layer { name: "detection" type: "DetectionOutput" bottom: "loc" bottom: "conf" bottom: "prior" top: "out"
    detection_output_param { num_classes: %d code_type: CENTER_SIZE confidence_threshold: 0.5 %s } }
"""

def test_detection(name, loc, conf, prior, rows, params=""):
    # caffe groups by class while ncnn sorts by score and drops the image id
    if rows:
        a = torch.tensor(rows).reshape(1, 1, -1, 7)
        native = torch.tensor(sorted(rows, key=lambda row: -row[2]))[:, 1:]
    else:
        a = torch.tensor([[[[0., -1., -1., -1., -1., -1., -1.]]]])
        native = torch.empty(0)

    # save caffe
    proto = input_layer(loc.shape, "loc") + input_layer(conf.shape, "conf") + input_layer(prior.shape, "prior")
    classes = conf.numel() // (loc.numel() // 4)
    name = "test_caffe_detection_" + name
    save_caffe(name, proto + prototxt % (classes, params))

    # caffe to pnnx and ncnn
    import os
    if os.system("../../src/pnnx %s.prototxt fp16=0" % name) != 0:
        return False

    # pnnx and ncnn inference
    b, c = inference(name, [loc, conf, prior])
    if len(b) != 1 or len(c) != 1 or b[0].shape != a.shape or c[0].shape != native.shape:
        return False
    if not torch.allclose(b[0], a, 1e-4, 1e-5) or not torch.allclose(c[0], native, 1e-4, 1e-5):
        return False

    # the generated script must preserve the native [R, 6] output
    if rows:
        module = importlib.import_module(name + "_ncnn")
        with mock.patch.object(module.torch, "rand", side_effect=[loc, conf, prior]):
            out = module.test_inference()
        if out.shape != native.shape or not torch.allclose(out, native, 1e-4, 1e-5):
            return False
    return True

def test():
    # the third box duplicates the first with a lower score
    loc = torch.zeros(1, 12)
    prior = torch.tensor([[[.1, .1, .3, .3, .6, .6, .8, .8, .1, .1, .3, .3], [.1] * 12]])
    conf = torch.tensor([[.05, .95, .2, .8, .3, .7]])
    rows = [[0., 1., .95, .1, .1, .3, .3], [0., 1., .8, .6, .6, .8, .8]]
    params = "keep_top_k: 10 nms_param { nms_threshold: 0.3 top_k: 10 }"
    if not test_detection("nms_duplicate", loc, conf, prior, rows, params):
        return False

    # scores equal to the confidence threshold are discarded
    conf = torch.tensor([[.5, .5, .05, .95, .2, .8]])
    rows = [[0., 1., .95, .6, .6, .8, .8], [0., 1., .8, .1, .1, .3, .3]]
    if not test_detection("boundary", loc, conf, prior, rows, params):
        return False
    if not test_detection("empty", loc, torch.zeros_like(conf), prior, [], params):
        return False
    if not test_detection("negative", loc, -torch.ones_like(conf), prior, [], params):
        return False

    # center moves from (.3, .4) to (.32, .36), width doubles and height halves
    loc = torch.tensor([[.5, -.5, math.log(2) / .3, math.log(.5) / .4]])
    conf = torch.tensor([[.1, .9]])
    prior = torch.tensor([[[.1, .2, .5, .6], [.1, .2, .3, .4]]])
    if not test_detection("decode", loc, conf, prior, [[0., 1., .9, -.08, .26, .72, .46]], params):
        return False

    loc = torch.zeros(1, 12)
    conf = torch.tensor([[.05, .8, .15, .1, .7, .2, .05, .05, .9]])
    prior = torch.tensor([[[0., 0., .25, .25, .5, .5, .75, .75, 0., 0., .25, .25], [.1] * 12]])
    rows = [[0., 1., .8, 0., 0., .25, .25], [0., 1., .7, .5, .5, .75, .75], [0., 2., .9, 0., 0., .25, .25]]
    for name, options, expected in [
        ("multiclass", "keep_top_k: 10 nms_param { top_k: 10 }", rows),
        ("top_k", "keep_top_k: 10 nms_param { top_k: 1 }", [rows[0], rows[2]]),
        ("keep_top_k", "keep_top_k: 1 nms_param { top_k: 10 }", [rows[2]]),
        ("default_limits", "", rows),
        ("top_k_zero", "nms_param { top_k: 0 }", []),
        ("keep_top_k_zero", "keep_top_k: 0", []),
    ]:
        if not test_detection(name, loc, conf, prior, expected, options):
            return False

    # overlap equal to the nms threshold keeps both boxes
    loc = torch.zeros(1, 8)
    conf = torch.tensor([[.1, .9, .2, .8]])
    prior = torch.tensor([[[0., 0., 1., 1., 0., 0., .5, 1.], [.1] * 8]])
    rows = [[0., 1., .9, 0., 0., 1., 1.], [0., 1., .8, 0., 0., .5, 1.]]
    if not test_detection("nms", loc, conf, prior, rows, "nms_param { nms_threshold: 0.5 }"):
        return False

    # small channel planes may have allocation padding in ncnn
    loc = torch.tensor([[.5, -.5, 0., 0., -.5, .5, 0., 0.]])
    prior = torch.tensor([[[0., 0., .25, .25, .5, .5, .75, .75], [.1] * 8]])
    rows = [[0., 1., .9, .0125, -.0125, .2625, .2375], [0., 1., .8, .4875, .5125, .7375, .7625]]
    for i, j in [(3, 3), (4, 2), (2, 4), (4, 4), (5, 5)]:
        x = loc.reshape((1, 8) + (1,) * (i - 2))
        y = conf.reshape((1, 4) + (1,) * (j - 2))
        if not test_detection("layout%d_%d" % (i, j), x, y, prior, rows, params):
            return False
    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
