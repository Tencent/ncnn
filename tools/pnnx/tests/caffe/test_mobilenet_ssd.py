# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import hashlib
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch

from common import inference

def test():
    source = Path(os.environ["CAFFE_SSD_MODEL_DIR"])
    # https://github.com/chuanqi305/MobileNet-SSD/tree/bb17b6c3eef36d80be441ae8e5339be66e8e3b7a
    hashes = {
        'deploy.prototxt': '2d180f723b3109e21f8287f6b3c691390d07b60eed998327cd3259ffa0e50608',
        'mobilenet_iter_73000.caffemodel': '52eed8be80522c152a17fb56740de705b79881bde1a167e0e747310523685fc7',
        'images/000001.jpg': '3f0bdad67d01aa452929683b74a124a2926b6bce534c85f3ee0f00e20eeacab0'
    }
    for name, expected in hashes.items():
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == expected, name
    # follow the upstream demo.py preprocessing, retaining BGR order
    image = cv2.imread(str(source / 'images' / '000001.jpg'))
    assert image is not None, 'MobileNet-SSD sample image 000001.jpg is required'
    value = (cv2.resize(image, (300, 300)) - 127.5) * .007843
    x = torch.from_numpy(value.astype(np.float32).transpose(2, 0, 1).copy()).unsqueeze(0)
    torch.set_num_threads(1)
    # complete fp32 output from the original converter at ncnn 974dda373
    # label, confidence, xmin, ymin, xmax, ymax
    reference = torch.tensor([[15., 0.979482114, 0.028621614, 0.032767624, 0.993520319, 1.00186980]])
    for fp16 in (0, 1):
        prefix = 'mobilenet_ssd_fp%d' % fp16
        shutil.copyfile(source / 'deploy.prototxt', prefix + '.prototxt')
        shutil.copyfile(source / 'mobilenet_iter_73000.caffemodel', prefix + '.caffemodel')
        if os.system("../../src/pnnx %s.prototxt fp16=%d" % (prefix, fp16)) != 0:
            return False
        b, c = inference(prefix, [x])
        pytorch, actual = b[0], c[0]
        assert pytorch.ndim == 4 and pytorch.shape[:2] == (1, 1) and pytorch.shape[-1] == 7
        assert torch.equal(pytorch[0, 0, :, 0], torch.zeros(pytorch.shape[2]))
        pytorch = pytorch[0, 0, :, 1:]
        # compare all detections in score order
        assert actual.shape == pytorch.shape == reference.shape
        assert torch.equal(actual[:, 0], reference[:, 0])
        assert torch.equal(pytorch[:, 0], reference[:, 0])
        rtol, atol = (1e-2, 1e-3) if fp16 else (1e-4, 1e-5)
        if not torch.allclose(pytorch, reference, 1e-4, 1e-5):
            return False
        if not torch.allclose(actual, reference, rtol, atol) or not torch.allclose(actual, pytorch, rtol, atol):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
