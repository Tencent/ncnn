# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import importlib
import math
import subprocess
from unittest import mock

import torch

from common import inference, inputs, layer, pnnx, save_caffe

def prior_reference(height, width, image_h, image_w, min_sizes, max_sizes,
                    ratios, variance, step_h, step_w, offset, clip):
    # scalar enumeration independent of the exported vectorized Torch helper
    boxes = []
    for row in range(height):
        for col in range(width):
            cx, cy = (col + offset) * step_w, (row + offset) * step_h
            for index, size in enumerate(min_sizes):
                sizes = [(size, size)]
                if max_sizes:
                    side = math.sqrt(size * max_sizes[index])
                    sizes.append((side, side))
                sizes += [(size * math.sqrt(r), size / math.sqrt(r)) for r in ratios]
                for bw, bh in sizes:
                    box = [(cx - bw / 2) / image_w, (cy - bh / 2) / image_h,
                           (cx + bw / 2) / image_w, (cy + bh / 2) / image_h]
                    boxes.extend([max(0., min(1., v)) for v in box] if clip else box)
    return torch.tensor([[boxes, variance * (len(boxes) // 4)]])

def test():
    torch.set_num_threads(1)
    # single centered square: center=(5,5), side=2 in a 10x10 image
    prior = torch.tensor([[[.4, .4, .6, .6], [.1, .1, .1, .1]]])
    proto = inputs([(1, 1, 1, 1), (1, 3, 10, 10)])
    proto += layer('prior', 'PriorBox', ['data0', 'data1'], ['out'],
                   'prior_box_param { min_size: 2 variance: 0.1 }')
    cases = [('prior', proto, [torch.zeros(1, 1, 1, 1), torch.zeros(1, 3, 10, 10)], prior, prior[0])]
    prior_cases = [
        ('prior_grid_multiple_sizes', 'min_size: 2 min_size: 4 max_size: 3 max_size: 5',
         [2, 4], [3, 5], [], [.1] * 4, 6, 12, 3., 4., .5, False),
        ('prior_ratio_no_flip', 'min_size: 2 aspect_ratio: 2 flip: false',
         [2], [], [2], [.1] * 4, 6, 12, 3., 4., .5, False),
        ('prior_ratio_flip', 'min_size: 2 aspect_ratio: 2 flip: true',
         [2], [], [2, .5], [.1] * 4, 6, 12, 3., 4., .5, False),
        ('prior_ratio_dedup', 'min_size: 2 aspect_ratio: 1 aspect_ratio: 2 aspect_ratio: 2 aspect_ratio: 0.5',
         [2], [], [2, .5], [.1] * 4, 6, 12, 3., 4., .5, False),
        ('prior_square_override_clip', 'min_size: 20 img_size: 10 step: 4 offset: 0 clip: true variance: 0.2',
         [20], [], [], [.2] * 4, 10, 10, 4., 4., 0., True),
        ('prior_rect_override_variance', 'min_size: 2 img_h: 8 img_w: 20 step_h: 2 step_w: 3 '
         'offset: 0.25 variance: 0.1 variance: 0.2 variance: 0.3 variance: 0.4',
         [2], [], [], [.1, .2, .3, .4], 8, 20, 2., 3., .25, False),
    ]
    for name, params, mins, maxs, ratios, variance, ih, iw, sh, sw, offset, clip in prior_cases:
        proto = inputs([(1, 1, 2, 3), (1, 3, 6, 12)])
        proto += layer('prior', 'PriorBox', ['data0', 'data1'], ['out'], 'prior_box_param { %s }' % params)
        expected = prior_reference(2, 3, ih, iw, mins, maxs, ratios, variance, sh, sw, offset, clip)
        cases.append((name, proto, [torch.zeros(1, 1, 2, 3), torch.zeros(1, 3, 6, 12)], expected, expected[0]))

    for name, proto, values, ref_torch, ref_ncnn in cases:
        save_caffe(name, proto)
        subprocess.run([pnnx, name + '.prototxt', 'fp16=0'], check=True)
        b, c = inference(name, values)
        if b[0].shape != ref_torch.shape or c[0].shape != ref_ncnn.shape:
            return False
        if not torch.allclose(b[0], ref_torch, 1e-4, 1e-5) or not torch.allclose(c[0], ref_ncnn, 1e-4, 1e-5):
            return False

    # the third box duplicates the first with a lower score
    cases = []
    priors = torch.tensor([[[.1, .1, .3, .3, .6, .6, .8, .8, .1, .1, .3, .3], [.1] * 12]])
    scores = torch.tensor([[.05, .95, .2, .8, .3, .7]])
    proto = inputs([(1, 12), (1, 6), (1, 2, 12)])
    proto += layer('detection', 'DetectionOutput', ['data0', 'data1', 'data2'], ['out'],
        'detection_output_param { num_classes: 2 code_type: CENTER_SIZE confidence_threshold: 0.5 '
        'keep_top_k: 10 nms_param { nms_threshold: 0.3 top_k: 10 } }')
    expected = torch.tensor([[[[0., 1., .95, .1, .1, .3, .3], [0., 1., .8, .6, .6, .8, .8]]]])
    cases.append(('detection', proto, [torch.zeros(1, 12), scores, priors], expected, expected[0, 0, :, 1:]))
    # confidence comparison is strict: a score exactly at the threshold is
    # discarded. Reordered confidence makes output order observable as well
    scores = torch.tensor([[.5, .5, .05, .95, .2, .8]])
    expected = torch.tensor([[[[0., 1., .95, .6, .6, .8, .8], [0., 1., .8, .1, .1, .3, .3]]]])
    cases.append(('confidence_boundary', proto, [torch.zeros(1, 12), scores, priors], expected, expected[0, 0, :, 1:]))
    risk_proto = inputs([(1, 4), (1, 2), (1, 2, 4)])
    risk_proto += layer('detection', 'DetectionOutput', ['data0', 'data1', 'data2'], ['out'],
        'detection_output_param { num_classes: 2 code_type: CENTER_SIZE confidence_threshold: 0.5 '
        'keep_top_k: 10 nms_param { nms_threshold: 0.3 top_k: 10 } }')
    save_caffe('confidence', risk_proto)
    result = subprocess.run([pnnx, 'confidence.prototxt', 'fp16=0'], check=True, capture_output=True, text=True)
    if 'warning:' not in result.stderr or 'DetectionOutput' not in result.stderr:
        return False
    if 'normalized class probabilities' not in result.stderr or 'unsupported' not in result.stderr:
        return False

    for name, score in [('no_detection_zero', 0.), ('no_detection_negative', -1.)]:
        expected = torch.full((1, 1, 1, 7), -1.)
        expected[0, 0, 0, 0] = 0.
        cases.append((name, proto, [torch.zeros(1, 12), torch.full((1, 6), score), priors], expected, torch.empty(0)))

    def detection_case(name, boxes, variances, locations, confidence, rows, options):
        count, classes = len(boxes), len(confidence[0])
        model = inputs([(1, count * 4), (1, count * classes), (1, 2, count * 4)])
        model += layer('detection', 'DetectionOutput', ['data0', 'data1', 'data2'], ['out'],
            'detection_output_param { num_classes: %d code_type: CENTER_SIZE %s }' % (classes, options))
        values = [torch.tensor(locations).reshape(1, -1), torch.tensor(confidence).reshape(1, -1),
                  torch.tensor([boxes, variances]).reshape(1, 2, -1)]
        if rows:
            ref = torch.tensor(rows).reshape(1, 1, -1, 7)
            # caffe groups by class while ncnn sorts by score
            native = torch.tensor(sorted(rows, key=lambda row: -row[2]))[:, 1:]
        else:
            ref = torch.full((1, 1, 1, 7), -1.)
            ref[0, 0, 0, 0] = 0.
            native = torch.empty(0)
        cases.append((name, model, values, ref, native))

    # center (.3,.4) moves to (.32,.36), width doubles, height halves
    detection_case('detection_nonzero_decode', [[.1, .2, .5, .6]], [[.1, .2, .3, .4]],
                   [[.5, -.5, math.log(2) / .3, math.log(.5) / .4]], [[.1, .9]],
                   [[0., 1., .9, -.08, .26, .72, .46]],
                   'confidence_threshold: 0.5 keep_top_k: 10 nms_param { top_k: 10 nms_threshold: 0.3 }')
    boxes = [[0., 0., .25, .25], [.5, .5, .75, .75], [0., 0., .25, .25]]
    rows = [[0., 1., .8] + boxes[0], [0., 1., .7] + boxes[1], [0., 2., .9] + boxes[2]]
    confidence = [[.05, .8, .15], [.1, .7, .2], [.05, .05, .9]]
    for name, options, expected in [
        ('detection_multiclass', 'keep_top_k: 10 nms_param { top_k: 10 }', rows),
        ('detection_top_k_one', 'keep_top_k: 10 nms_param { top_k: 1 }', [rows[0], rows[2]]),
        ('detection_keep_top_k_one', 'keep_top_k: 1 nms_param { top_k: 10 }', [rows[2]]),
        ('detection_default_limits', '', rows),
        ('detection_top_k_zero', 'nms_param { top_k: 0 }', []),
        ('detection_keep_top_k_zero', 'keep_top_k: 0', []),
    ]:
        detection_case(name, boxes, [[.1] * 4] * 3, [[0.] * 4] * 3, confidence, expected,
                       'confidence_threshold: 0.5 ' + options)
    # exact binary fractions give IoU exactly .5: equality must not suppress
    boxes = [[0., 0., 1., 1.], [0., 0., .5, 1.]]
    detection_case('detection_nms_equality', boxes, [[.1] * 4] * 2, [[0.] * 4] * 2,
                   [[.1, .9], [.2, .8]], [[0., 1., .9] + boxes[0], [0., 1., .8] + boxes[1]],
                   'confidence_threshold: 0.5 keep_top_k: 10 nms_param { top_k: 10 nms_threshold: 0.5 }')
    # detection inputs must be contiguous even when ncnn pads small channel planes
    for location_rank, confidence_rank in [(3, 3), (4, 2), (2, 4), (4, 4), (5, 5)]:
        location_shape = (1, 8) + (1,) * (location_rank - 2)
        confidence_shape = (1, 4) + (1,) * (confidence_rank - 2)
        values = [torch.tensor([.5, -.5, 0., 0., -.5, .5, 0., 0.]).reshape(location_shape),
                  torch.tensor([.1, .9, .2, .8]).reshape(confidence_shape),
                  torch.tensor([[[0., 0., .25, .25, .5, .5, .75, .75], [.1] * 8]])]
        proto = inputs([value.shape for value in values])
        proto += layer('detection', 'DetectionOutput', ['data0', 'data1', 'data2'], ['out'],
            'detection_output_param { num_classes: 2 code_type: CENTER_SIZE confidence_threshold: 0.5 '
            'keep_top_k: 10 nms_param { nms_threshold: 0.3 top_k: 10 } }')
        expected = torch.tensor([[[[0., 1., .9, .0125, -.0125, .2625, .2375],
                                   [0., 1., .8, .4875, .5125, .7375, .7625]]]])
        name = 'detection_layout_rank%d_rank%d' % (location_rank, confidence_rank)
        cases.append((name, proto, values, expected, expected[0, 0, :, 1:]))
    for name, proto, values, ref_torch, ref_ncnn in cases:
        save_caffe(name, proto)
        subprocess.run([pnnx, name + '.prototxt', 'fp16=0'], check=True)
        pytorch, actual = inference(name, values)
        if len(pytorch) != 1 or len(actual) != 1:
            return False
        if pytorch[0].shape != ref_torch.shape or actual[0].shape != ref_ncnn.shape:
            return False
        if not torch.allclose(pytorch[0], ref_torch, 1e-4, 1e-5) or not torch.allclose(actual[0], ref_ncnn, 1e-4, 1e-5):
            return False
        if not torch.equal(pytorch[0][..., :2], ref_torch[..., :2]):
            return False
        if ref_ncnn.numel():
            if not torch.equal(actual[0][:, 0], ref_ncnn[:, 0]):
                return False
            # check that the generated helper describes native
            # [R,6] detections without an extra axis
            module = importlib.import_module(name + '_ncnn')
            with mock.patch.object(module.torch, 'rand', side_effect=values):
                generated = module.test_inference()
            if generated.shape != ref_ncnn.shape or not torch.allclose(generated, ref_ncnn, 1e-4, 1e-5):
                return False

    for name, options in [
        ('reject_code_type_default', ''),
        ('reject_code_type_corner', 'code_type: CORNER'),
        ('reject_share_location', 'code_type: CENTER_SIZE share_location: false'),
        ('reject_background', 'code_type: CENTER_SIZE background_label_id: 1'),
        ('reject_variance_encoded', 'code_type: CENTER_SIZE variance_encoded_in_target: true'),
        ('reject_eta', 'code_type: CENTER_SIZE nms_param { eta: 0.5 }'),
    ]:
        model = inputs([(1, 4), (1, 2), (1, 2, 4)])
        model += layer('unsupported_detection', 'DetectionOutput', ['data0', 'data1', 'data2'], ['out'],
                       'detection_output_param { num_classes: 2 %s }' % options)
        save_caffe(name, model)
        result = subprocess.run([pnnx, name + '.prototxt'], capture_output=True, text=True)
        assert result.returncode != 0, name
        assert 'unsupported_detection' in result.stderr and 'DetectionOutput' in result.stderr, result.stderr
        print(name + ': diagnostic passed')

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
