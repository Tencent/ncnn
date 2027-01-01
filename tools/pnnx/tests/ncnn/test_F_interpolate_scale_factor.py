# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging import version

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.up = nn.Upsample(scale_factor=1.5, mode='bilinear', align_corners=False)
        self.up_recompute = None
        self.up_recompute_nearest = None
        if version.parse(torch.__version__) >= version.parse('1.11'):
            self.up_recompute = nn.Upsample(scale_factor=1.5, mode='bilinear', align_corners=False, recompute_scale_factor=True)
            self.up_recompute_nearest = nn.Upsample(scale_factor=(1.5, 0.8), mode='nearest', recompute_scale_factor=True)

    def forward(self, x, y, z):
        outputs = [
            F.interpolate(x, scale_factor=1.5, mode='linear', align_corners=False),
            F.interpolate(x, scale_factor=0.8, mode='linear', align_corners=False),
            F.interpolate(x, scale_factor=1.5, mode='linear', align_corners=False, recompute_scale_factor=True),
            F.interpolate(x, scale_factor=1.1, mode='linear', align_corners=False),
            F.interpolate(y, scale_factor=1.5, mode='nearest', recompute_scale_factor=True),
            self.up(y),
        ]
        for mode in ['bilinear', 'bicubic']:
            outputs += [
                F.interpolate(y, scale_factor=1.5, mode=mode, align_corners=False),
                F.interpolate(y, scale_factor=0.8, mode=mode, align_corners=False),
                F.interpolate(y, scale_factor=1.5, mode=mode, align_corners=False, recompute_scale_factor=True),
                F.interpolate(y, scale_factor=0.8, mode=mode, align_corners=False, recompute_scale_factor=True),
                F.interpolate(y, scale_factor=(1.5, 0.8), mode=mode, align_corners=False, recompute_scale_factor=True),
                F.interpolate(y, scale_factor=(0.8, 1.5), mode=mode, align_corners=False, recompute_scale_factor=True),
                F.interpolate(y, scale_factor=(1.1, 1.5), mode=mode, align_corners=False),
                F.interpolate(y, scale_factor=(1.5, 1.1), mode=mode, align_corners=False),
                F.interpolate(y, size=(10, 10), mode=mode, align_corners=False),
                F.interpolate(y, scale_factor=1.5, mode=mode, align_corners=True),
                F.interpolate(y, scale_factor=0.2, mode=mode, align_corners=True),
                F.interpolate(z, scale_factor=1.5, mode=mode, align_corners=False),
            ]
            # pytorch before 1.9 copies same-size bicubic outputs without applying the scale
            if mode != 'bicubic' or version.parse(torch.__version__) >= version.parse('1.9'):
                outputs += [
                    F.interpolate(y, scale_factor=1.1, mode=mode, align_corners=False),
                    F.interpolate(z, scale_factor=1.1, mode=mode, align_corners=False),
                ]
        if self.up_recompute is not None:
            outputs.append(self.up_recompute(y))
            outputs.append(self.up_recompute_nearest(y))
        return tuple(outputs)

class DynamicScale(nn.Module):
    def forward(self, x):
        a = F.interpolate(x, scale_factor=0.29, mode='bilinear', align_corners=False, recompute_scale_factor=True)
        b = F.interpolate(x, scale_factor=0.7, mode='bilinear', align_corners=False, recompute_scale_factor=True)
        c = F.interpolate(x, scale_factor=0.99999999, mode='bilinear', align_corners=False, recompute_scale_factor=True)
        return a, b, c

def test_dynamic_scale():
    import os
    import ncnn
    import importlib

    net = DynamicScale().eval()
    x = torch.rand(1, 3, 90, 100)
    x2 = torch.rand(1, 3, 91, 101)
    dynamic_shapes = ({2: torch.export.Dim.AUTO, 3: torch.export.Dim.AUTO},)
    ep = torch.export.export(net, (x,), dynamic_shapes=dynamic_shapes)

    for dynamic in (False, True):
        name = 'test_dynamic_scale' if dynamic else 'test_static_scale'
        torch.export.save(ep, name + '.pt2')
        command = '../../src/pnnx ' + name + '.pt2 inputshape=[1,3,90,100]'
        if dynamic:
            command += ' inputshape2=[1,3,91,101]'
        os.system(command)

        model = importlib.import_module(name + '_pnnx').Model().eval()
        if dynamic:
            models = [torch.export.export(model, (x,), dynamic_shapes=dynamic_shapes).module()]
            if hasattr(torch.jit, 'trace'):
                models.append(torch.jit.trace(model, x))
            for data in (x, x2):
                a = model(data)
                for exported in models:
                    b = exported(data)
                    if len(a) != len(b):
                        return False
                    for a0, b0 in zip(a, b):
                        if a0.shape != b0.shape or not torch.allclose(a0, b0, 1e-4, 1e-4):
                            return False

        with ncnn.Net() as ncnn_net:
            ncnn_net.load_param(name + '.ncnn.param')
            ncnn_net.load_model(name + '.ncnn.bin')

            for data in (x, x2) if dynamic else (x,):
                b = model(data)
                if len(b) != 3:
                    return False
                with ncnn_net.create_extractor() as ex:
                    ex.input("in0", ncnn.Mat(data.numpy(), batch_index=0).clone())
                    for i, scale in enumerate((0.29, 0.7, 0.99999999)):
                        # recompute the output size with float32 scales
                        size = torch.tensor(data.shape[2:], dtype=torch.float32) * scale
                        a0 = F.interpolate(data, size=size.int().tolist(), mode='bilinear', align_corners=False)
                        if a0.shape != b[i].shape or not torch.allclose(a0, b[i], 1e-4, 1e-4):
                            return False
                        _, out = ex.extract("out%d" % i)
                        c0 = torch.from_numpy(out.numpy(batch_index=0))
                        if a0.shape != c0.shape or not torch.allclose(a0, c0, 1e-4, 1e-4):
                            return False
    return True

def test(pt2):
    if pt2 and not test_dynamic_scale():
        return False

    net = Model()
    net.eval()
    torch.manual_seed(0)
    inputs = (torch.rand(1, 3, 7), torch.rand(1, 3, 7, 7), torch.rand(1, 3, 2, 3))
    inputs2 = (torch.rand(1, 3, 9), torch.rand(1, 3, 9, 11), torch.rand(1, 3, 3, 2))

    if not pt2:
        mod = torch.jit.trace(net, inputs)

    import os
    for dynamic in [False, True]:
        name = 'test_F_interpolate_scale_factor_dynamic' if dynamic else 'test_F_interpolate_scale_factor_static'
        if pt2:
            dynamic_shapes = None
            if dynamic:
                dynamic_shapes = ({2: torch.export.Dim.AUTO}, {2: torch.export.Dim.AUTO, 3: torch.export.Dim.AUTO}, {2: torch.export.Dim.AUTO, 3: torch.export.Dim.AUTO})
            ep = torch.export.export(net, inputs, dynamic_shapes=dynamic_shapes)
            torch.export.save(ep, name + '.pt2')
        else:
            mod.save(name + '.pt')

        command = '../../src/pnnx ' + name + ('.pt2' if pt2 else '.pt') + ' inputshape=[1,3,7],[1,3,7,7],[1,3,2,3]'
        if dynamic:
            command += ' inputshape2=[1,3,9],[1,3,9,11],[1,3,3,2]'
        os.system(command)

        import ncnn
        import numpy as np
        with ncnn.Net() as converted:
            converted.opt.num_threads = 1
            converted.opt.use_fp16_packed = False
            converted.opt.use_fp16_storage = False
            converted.opt.use_fp16_arithmetic = False
            converted.opt.use_bf16_storage = False
            if converted.load_param(name + '.ncnn.param') != 0:
                return False
            if converted.load_model(name + '.ncnn.bin') != 0:
                return False

            # run both shapes through the same dynamic model
            for data in [inputs, inputs2] if dynamic else [inputs]:
                a = net(*data)
                with converted.create_extractor() as ex:
                    for i, x in enumerate(data):
                        if ex.input('in%d' % i, ncnn.Mat(x.squeeze(0).numpy()).clone()) != 0:
                            return False
                    for i, a0 in enumerate(a):
                        ret, out = ex.extract('out%d' % i)
                        if ret != 0:
                            return False
                        b0 = torch.from_numpy(np.array(out)).unsqueeze(0)
                        if a0.shape != b0.shape:
                            print('dynamic', dynamic, 'input shapes', [tuple(x.shape) for x in data], 'output', i, 'shape mismatch', tuple(a0.shape), tuple(b0.shape))
                            return False
                        if not torch.allclose(a0, b0, 1e-4, 1e-4):
                            print('dynamic', dynamic, 'input shapes', [tuple(x.shape) for x in data], 'output', i, 'shapes', tuple(a0.shape), tuple(b0.shape), 'max diff', (a0 - b0).abs().max().item())
                            return False
    return True

if __name__ == '__main__':
    if version.parse(torch.__version__) < version.parse('2.16') and not test(False):
        exit(1)
    if version.parse(torch.__version__) >= version.parse('2.11') and not test(True):
        exit(1)
