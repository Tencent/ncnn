# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

from unittest import mock

import torch
import torch.nn.functional as F

from common import encode_weights, save_caffe, weight_layer

prototxt = """
input: "feature" input_shape { dim: 1 dim: 8 dim: 5 dim: 5 }
input: "rois" input_shape { dim: 2 dim: 5 }
input: "single" input_shape { dim: 1 dim: 5 }
input: "scaled" input_shape { dim: 2 dim: 5 }

layer { name: "pool0" type: "ROIPooling" bottom: "feature" bottom: "rois" top: "pool0"
    roi_pooling_param { pooled_h: 2 pooled_w: 2 spatial_scale: 1 } }
layer { name: "ps0" type: "PSROIPooling" bottom: "feature" bottom: "rois" top: "ps0"
    psroi_pooling_param { output_dim: 2 group_size: 2 spatial_scale: 1 } }
layer { name: "align0" type: "ROIAlign" bottom: "feature" bottom: "rois" top: "align0"
    roi_align_param { pooled_h: 2 pooled_w: 2 spatial_scale: 1 } }

layer { name: "pool1" type: "ROIPooling" bottom: "feature" bottom: "single" top: "pool1"
    roi_pooling_param { pooled_h: 2 pooled_w: 2 spatial_scale: 1 } }
layer { name: "conv" type: "Convolution" bottom: "pool1" top: "conv"
    convolution_param { num_output: 1 kernel_size: 1 bias_term: false } }
layer { name: "ps1" type: "PSROIPooling" bottom: "feature" bottom: "single" top: "ps1"
    psroi_pooling_param { output_dim: 2 group_size: 2 spatial_scale: 1 } }
layer { name: "align1" type: "ROIAlign" bottom: "feature" bottom: "single" top: "align1"
    roi_align_param { pooled_h: 2 pooled_w: 2 spatial_scale: 1 } }

layer { name: "pool2" type: "ROIPooling" bottom: "feature" bottom: "scaled" top: "pool2"
    roi_pooling_param { pooled_h: 2 pooled_w: 2 spatial_scale: 0.5 } }
layer { name: "ps2" type: "PSROIPooling" bottom: "feature" bottom: "scaled" top: "ps2"
    psroi_pooling_param { output_dim: 2 group_size: 2 spatial_scale: 0.5 } }
layer { name: "align2" type: "ROIAlign" bottom: "feature" bottom: "scaled" top: "align2"
    roi_align_param { pooled_h: 2 pooled_w: 2 spatial_scale: 0.5 } }

layer { name: "roi" type: "ROIPooling" bottom: "feature" bottom: "rois" top: "regions"
    roi_pooling_param { pooled_h: 2 pooled_w: 2 } }
layer { name: "lrn" type: "LRN" bottom: "regions" top: "lrn" lrn_param { norm_region: WITHIN_CHANNEL local_size: 3 } }
layer { name: "roi3" type: "ROIPooling" bottom: "feature" bottom: "rois" top: "regions3"
    roi_pooling_param { pooled_h: 3 pooled_w: 3 } }
layer { name: "avg" type: "Pooling" bottom: "regions3" top: "avg" pooling_param { pool: AVE kernel_size: 2 stride: 2 } }
"""

def sample(centers):
    # on an affine image the mean of each bin equals its value at the center
    p = torch.tensor(centers)
    c = torch.arange(8).reshape(1, 8, 1, 1)
    return (c * 25 + p[:, None, :, None] * 5 + p[:, None, None, :]) / 100

def position_sensitive(x):
    return torch.stack([x[:, i::4, i // 2, i % 2] for i in range(4)], dim=2).reshape(-1, 2, 2, 2)

def test():
    x = torch.arange(8 * 5 * 5).float().reshape(1, 8, 5, 5) / 100
    rois = torch.tensor([[0., 0., 0., 3., 3.], [0., 1., 1., 4., 4.]])
    scaled = torch.tensor([[0., 1., 1., 7., 7.], [0., 2., 2., 8., 8.]])
    weight = torch.arange(1, 9).float().reshape(1, 8, 1, 1)

    # reference inference
    regions = torch.cat((x[:, :, :4, :4], x[:, :, 1:, 1:]))
    pooled = F.max_pool2d(regions, 2)
    pooled3 = F.adaptive_max_pool2d(regions, 3)
    ps = position_sensitive(F.avg_pool2d(regions, 2))
    aligned = sample([[.75, 2.25], [1.75, 3.25]])

    # psroi rounds the inclusive end before applying spatial_scale
    scaled_ps = position_sensitive(sample([[1., 2.5], [1.5, 3.]]))
    a = (
        pooled, ps, aligned,
        F.conv2d(pooled[:1], weight), ps[:1], aligned[:1],
        pooled[[1, 1]], scaled_ps, sample([[1.25, 2.75], [1.75, 3.25]]),
        pooled * (1 + F.avg_pool2d(pooled.square(), 3, 1, 1)).pow(-.75),
        F.avg_pool2d(pooled3, 2, 2, ceil_mode=True),
    )

    # save caffe
    weights = weight_layer("conv", "Convolution", weight)
    save_caffe("test_caffe_roi", prototxt, encode_weights(weights))

    # caffe to pnnx and ncnn
    import os
    if os.system("../../src/pnnx test_caffe_roi.prototxt fp16=0") != 0:
        return False

    # pnnx inference
    import test_caffe_roi_pnnx
    with torch.no_grad():
        b = test_caffe_roi_pnnx.Model().eval()(x, rois, rois[:1], scaled)

    # ncnn inference
    import test_caffe_roi_ncnn
    with mock.patch.object(torch, "rand", side_effect=[x, rois, rois[:1], scaled]):
        c = test_caffe_roi_ncnn.test_inference()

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
