# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

from itertools import product
from pathlib import Path
import subprocess

import torch

from common import blob, inference, inputs, layer, pnnx, save_caffe

def test():
    torch.set_num_threads(1)
    scores = torch.zeros(1, 18, 1, 1)
    scores[0, 9:, 0, 0] = torch.arange(1, 10).float() / 10
    values = [scores, torch.zeros(1, 36, 1, 1), torch.tensor([[32., 32., 1.]])]
    # all nine anchors clip to the image bounds and only the highest score survives
    reference = [torch.tensor([[0., 0., 0., 31., 31.]]), torch.tensor([[.9]])]
    native = [reference[0][:, None, 1:], reference[1][:, None]]
    for locations, count in product((1, 2), (1, 2)):
        name = 'proposal_%d_%d' % (locations, count)
        proto = inputs([(1, 18, 1, locations), (1, 36, 1, locations), (1, 3)])
        proto += layer('proposal', 'Python', ['data0', 'data1', 'data2'], ['rois', 'scores'][:count],
            'python_param { module: "rpn.proposal_layer" layer: "ProposalLayer" param_str: "\'feat_stride\': 16" }')
        save_caffe(name, proto)
        conversion = subprocess.run([pnnx, name + '.prototxt', 'fp16=0'], check=True, capture_output=True, text=True)
        assert 'caffe layer proposal (caffe.Python)' in conversion.stderr, conversion.stderr
        assert 'exclusive NMS' in conversion.stderr and 'empty candidates may fail' in conversion.stderr, conversion.stderr
        # both native outputs carry regions without an implicit batch
        script = Path(name + '_ncnn.py').read_text()
        assert script.count('.numpy(batch_index=233)') == count
        for text in Path(name + '.ncnn.param').read_text().splitlines():
            if text.startswith('Proposal '):
                assert ' 6=' not in text and ' 7=' not in text, text
        if locations != 1:
            continue
        pytorch, actual = inference(name, values)
        if len(pytorch) != count or len(actual) != count:
            return False
        for i in range(count):
            if pytorch[i].shape != reference[i].shape or actual[i].shape != native[i].shape:
                return False
            if not torch.allclose(pytorch[i], reference[i], 1e-4, 1e-5) or not torch.allclose(actual[i], native[i], 1e-4, 1e-5):
                return False

    # proposal scores and deltas determine the box count only at runtime
    for locations in (1, 2):
        shapes = [(1, 8, 128, 128), (1, 18, 1, locations), (1, 36, 1, locations), (1, 3)]
        for kind, params in [
            ('ROIPooling', 'roi_pooling_param { pooled_h: 2 pooled_w: 2 spatial_scale: 1 }'),
            ('PSROIPooling', 'psroi_pooling_param { output_dim: 2 group_size: 2 spatial_scale: 1 }'),
            ('ROIAlign', 'roi_align_param { pooled_h: 2 pooled_w: 2 spatial_scale: 1 }')]:
            name = kind + str(locations)
            proto = inputs(shapes)
            proto += layer('proposal', 'Python', ['data1', 'data2', 'data3'], ['rois'],
                           'python_param { module: "rpn.proposal_layer" layer: "ProposalLayer" param_str: "feat_stride: 64" }')
            proto += layer('roi', kind, ['data0', 'rois'], ['out'], params)
            save_caffe(name, proto)
            result = subprocess.run([pnnx, name + '.prototxt', 'fp16=0'],
                                    capture_output=True, text=True)
            assert result.returncode != 0, result.stderr
            assert 'caffe layer proposal (caffe.Python)' in result.stderr, result.stderr
            assert 'unsupported runtime multi-ROI support' in result.stderr, result.stderr

            invalid = name + '_downstream'
            save_caffe(invalid, proto + layer('cross_roi', 'Softmax', ['out'], ['final'], 'softmax_param { axis: 0 }'))
            result = subprocess.run([pnnx, invalid + '.prototxt'], capture_output=True, text=True)
            assert result.returncode != 0 and 'unsupported runtime multi-ROI support' in result.stderr, result.stderr

    torch.manual_seed(0)
    for kind, explicit in product(('ROIPooling', 'PSROIPooling', 'ROIAlign'), (False, True)):
        channels = 1 if kind == 'PSROIPooling' else 4
        width = channels * 4
        weights = [torch.rand(6, width) - .5, torch.rand(6) - .5,
                   torch.rand(3, 6) - .5, torch.rand(3) - .5,
                   torch.rand(4, 6) - .5, torch.rand(4) - .5]
        proto = inputs([(1, 4, 128, 128), (1, 18, 1, 2), (1, 36, 1, 2), (1, 3)])
        proto += layer('proposal', 'Python', ['data1', 'data2', 'data3'], ['rois'],
                       'python_param { module: "rpn.proposal_layer" layer: "ProposalLayer" param_str: "feat_stride: 64" }')
        if kind == 'PSROIPooling':
            params = 'psroi_pooling_param { output_dim: 1 group_size: 2 spatial_scale: 1 }'
        else:
            field = 'roi_align_param' if kind == 'ROIAlign' else 'roi_pooling_param'
            params = field + ' { pooled_h: 2 pooled_w: 2 spatial_scale: 1 }'
        proto += layer('roi', kind, ['data0', 'rois'], ['pooled'], params)
        proto += layer('roi_relu', 'ReLU', ['pooled'], ['pooled'])
        if explicit:
            proto += layer('roi_prob', 'Softmax', ['pooled'], ['pooled'], 'softmax_param { axis: 1 }')
            proto += layer('flatten', 'Flatten', ['pooled'], ['flat'], 'flatten_param { axis: 1 end_axis: -1 }')
        proto += layer('fc1', 'InnerProduct', ['flat' if explicit else 'pooled'], ['hidden'],
                       'inner_product_param { num_output: 6 axis: 1 }')
        proto += layer('relu', 'ReLU', ['hidden'], ['hidden'])
        proto += layer('class', 'InnerProduct', ['hidden'], ['logits'], 'inner_product_param { num_output: 3 axis: 1 }')
        proto += layer('prob', 'Softmax', ['logits'], ['prob'], 'softmax_param { axis: 1 }')
        proto += layer('box', 'InnerProduct', ['hidden'], ['box'], 'inner_product_param { num_output: 4 axis: 1 }')
        model = ''.join(layer(name, 'InnerProduct', [], [], blob(weights[i * 2]) + blob(weights[i * 2 + 1]))
                        for i, name in enumerate(('fc1', 'class', 'box')))
        name = kind + ('_explicit' if explicit else '_implicit')
        save_caffe(name, proto, model)
        result = subprocess.run([pnnx, name + '.prototxt', 'fp16=0'],
                                capture_output=True, text=True)
        assert result.returncode != 0, result.stderr
        assert 'caffe layer proposal (caffe.Python)' in result.stderr, result.stderr
        assert 'unsupported runtime multi-ROI support' in result.stderr, result.stderr

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
