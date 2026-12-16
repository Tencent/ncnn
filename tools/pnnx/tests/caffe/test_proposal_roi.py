# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

from test_utils import inputs, layer


def test(args):
    pnnx = shutil.which(args.pnnx)
    assert pnnx, 'pnnx is required'
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(output)
    results = []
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
            Path(name + '.prototxt').write_text(proto)
            Path(name + '.caffemodel').write_bytes(b'')
            for fp16 in (0, 1):
                prefix = name + '_fp%d' % fp16
                result = subprocess.run([pnnx, name + '.prototxt', 'optlevel=2', 'fp16=%d' % fp16],
                                        capture_output=True, text=True)
                assert result.returncode != 0, result.stderr
                assert 'caffe layer proposal (caffe.Python)' in result.stderr, result.stderr
                assert 'unsupported runtime multi-ROI support' in result.stderr, result.stderr
                results.append(dict(name=prefix + '/dynamic_roi_diagnostic', passed=True, diagnostic=True))

            invalid = name + '_downstream'
            Path(invalid + '.prototxt').write_text(proto + layer('cross_roi', 'Softmax', ['out'], ['final'], 'softmax_param { axis: 0 }'))
            Path(invalid + '.caffemodel').write_bytes(b'')
            result = subprocess.run([pnnx, invalid + '.prototxt', 'optlevel=2'], capture_output=True, text=True)
            assert result.returncode != 0 and 'unsupported runtime multi-ROI support' in result.stderr, result.stderr
            results.append(dict(name=invalid + '/diagnostic', passed=True, diagnostic=True))

    report = dict(results=results, passed=sum(r['passed'] for r in results),
                  numerical_passed=sum(r['passed'] and not r.get('diagnostic', False) for r in results),
                  diagnostic_passed=sum(r['passed'] and r.get('diagnostic', False) for r in results),
                  failed=sum(not r['passed'] for r in results), skipped=0)
    Path('results.json').write_text(json.dumps(report, indent=2) + '\n')
    return report['failed'] == 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pnnx', required=True)
    parser.add_argument('--output-dir', required=True)
    exit(0 if test(parser.parse_args()) else 1)
