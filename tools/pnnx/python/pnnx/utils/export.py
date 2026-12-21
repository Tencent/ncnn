# Copyright 2020 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
from .utils import input_types_dict

def export(model, ptpath, inputs = None, inputs2 = None, input_shapes = None, input_types = None,
           input_shapes2 = None, input_types2 = None, device = None, customop = None,
           moduleop = None, optlevel = None, pnnxparam = None, pnnxbin = None,
           pnnxpy = None, pnnxonnx = None, ncnnparam = None, ncnnbin = None, ncnnpy = None,
           check_trace = True, fp16 = True):
    if (inputs is None) and (input_shapes is None):
        raise Exception("inputs or input_shapes should be specified.")
    if not (input_shapes is None) and (input_types is None):
        raise Exception("when input_shapes is specified, then input_types should be specified correspondingly.")

    pt2 = ptpath.endswith('.pt2') or not hasattr(torch.jit, 'trace')
    if inputs is None:
        if input_types and (not input_shapes or isinstance(input_shapes[0], int)):
            input_shapes = [input_shapes]
        if isinstance(input_types, str):
            input_types = [input_types]
        if len(input_shapes) != len(input_types):
            raise ValueError("input_shapes and input_types should have the same length")
        dtypes = input_types_dict()
        inputs = [torch.zeros(shape, dtype=dtypes[t], device='cpu' if pt2 else device) for shape, t in zip(input_shapes, input_types)]

    if pt2:
        # the pt2 loader expects cpu tensor metadata
        if any(x.device.type != 'cpu' for x in model.parameters()) or any(x.device.type != 'cpu' for x in model.buffers()):
            import copy
            model = copy.deepcopy(model).cpu()

        model.eval()
        device = 'cpu'
        args = (inputs,) if isinstance(inputs, torch.Tensor) else tuple(inputs)
        if inputs2 is not None:
            args2 = (inputs2,) if isinstance(inputs2, torch.Tensor) else tuple(inputs2)
            input_shapes2 = [list(x.shape) for x in args2]
        elif input_shapes2 is not None and (not input_shapes2 or isinstance(input_shapes2[0], int)):
            input_shapes2 = [input_shapes2]

        dynamic_shapes = None
        if input_shapes2:
            if len(args) != len(input_shapes2):
                raise ValueError("alternative inputs should have the same count")
            dynamic_shapes = []
            use_second = False
            for x, shape in zip(args, input_shapes2):
                if x.dim() != len(shape):
                    raise ValueError("alternative inputs should have the same ranks")
                dims = {}
                for i in range(x.dim()):
                    if x.size(i) != shape[i]:
                        dims[i] = torch.export.Dim.AUTO
                        if x.size(i) < 2:
                            use_second = True
                dynamic_shapes.append(dims)
            dynamic_shapes = tuple(dynamic_shapes)

            # export specializes dimensions of size zero or one
            if use_second:
                samples = []
                for j, (x, shape, dims) in enumerate(zip(args, input_shapes2, dynamic_shapes)):
                    size = list(shape)
                    for i in dims:
                        if size[i] < 2:
                            size[i] = max(2, x.size(i))
                    if inputs2 is not None and size == list(shape):
                        x = args2[j]
                    elif size != list(x.shape):
                        x = x.new_zeros(size)
                    samples.append(x)
                args = tuple(samples)

        args = tuple(x.cpu() for x in args)
        ep = torch.export.export(model, args, dynamic_shapes=dynamic_shapes)
        torch.export.save(ep, ptpath)
    else:
        model.eval()
        mod = torch.jit.trace(model, inputs, check_trace=check_trace)
        mod.save(ptpath)

    from . import convert
    return convert(ptpath, inputs, inputs2, input_shapes, input_types, input_shapes2, input_types2, device, customop, moduleop, optlevel, pnnxparam, pnnxbin, pnnxpy, pnnxonnx, ncnnparam, ncnnbin, ncnnpy, fp16)
