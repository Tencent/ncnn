# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import os

import torch

from common import inference, save_caffe

prototxt = """
input: "scores" input_shape { dim: 1 dim: 18 dim: 1 dim: %d }
input: "deltas" input_shape { dim: 1 dim: 36 dim: 1 dim: %d }
input: "info" input_shape { dim: 1 dim: 3 }

layer { name: "proposal" type: "Python" bottom: "scores" bottom: "deltas" bottom: "info" top: "rois" %s
    python_param { module: "rpn.proposal_layer" layer: "ProposalLayer" param_str: "'feat_stride': 16" } }
"""

def test():
    for locations, count in [(1, 1), (1, 2), (2, 1), (2, 2)]:
        scores = torch.zeros(1, 18, 1, locations)
        scores[0, 9:, 0, 0] = torch.arange(1, 10).float() / 10
        deltas = torch.zeros(1, 36, 1, locations)
        info = torch.tensor([[32., 32., 1.]])

        # all anchors clip to the image bounds and only the highest score survives
        a = (torch.tensor([[0., 0., 0., 31., 31.]]), torch.tensor([[.9]]))
        native = (a[0][:, None, 1:], a[1][:, None])

        name = "proposal_%d_%d" % (locations, count)
        proto = prototxt % (locations, locations, 'top: "prob"' if count == 2 else "")
        save_caffe(name, proto)
        if os.system("../../src/pnnx %s.prototxt fp16=0" % name) != 0:
            return False

        b, c = inference(name, [scores, deltas, info])
        if len(b) != count or len(c) != count:
            return False
        for i in range(count):
            if b[i].shape != a[i].shape or c[i].shape != native[i].shape:
                return False
            if not torch.allclose(b[i], a[i], 1e-4, 1e-5) or not torch.allclose(c[i], native[i], 1e-4, 1e-5):
                return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
