# Copyright 2020 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch

def export(model, ptpath, inputs = None, inputs2 = None, input_shapes = None, input_types = None,
           input_shapes2 = None, input_types2 = None, device = None, customop = None,
           moduleop = None, optlevel = None, pnnxparam = None, pnnxbin = None,
           pnnxpy = None, pnnxonnx = None, ncnnparam = None, ncnnbin = None, ncnnpy = None,
           check_trace = True, fp16 = True):
    if (inputs is None) and (input_shapes is None):
        raise Exception("inputs or input_shapes should be specified.")
    if not (input_shapes is None) and (input_types is None):
        raise Exception("when input_shapes is specified, then input_types should be specified correspondingly.")

    model.eval()
    if ptpath.endswith('.pt2') or not hasattr(torch.jit, 'trace'):
        if inputs is None:
            if isinstance(input_shapes[0], int):
                input_shapes = [input_shapes]
            if isinstance(input_types, str):
                input_types = [input_types]
            dtypes = {'f32': torch.float32, 'f64': torch.float64, 'f16': torch.float16, 'bf16': torch.bfloat16,
                      'u8': torch.uint8, 'i8': torch.int8, 'i16': torch.int16, 'i32': torch.int32, 'i64': torch.int64,
                      'c32': torch.complex32, 'c64': torch.complex64, 'c128': torch.complex128, 'bool': torch.bool}
            inputs = [torch.zeros(shape, dtype=dtypes[t], device='cuda' if device == 'gpu' else 'cpu')
                      for shape, t in zip(input_shapes, input_types)]

        args = (inputs,) if isinstance(inputs, torch.Tensor) else tuple(inputs)
        if inputs2 is not None:
            args2 = (inputs2,) if isinstance(inputs2, torch.Tensor) else tuple(inputs2)
            input_shapes2 = [list(x.shape) for x in args2]
        elif input_shapes2 and isinstance(input_shapes2[0], int):
            input_shapes2 = [input_shapes2]

        dynamic_shapes = None
        if input_shapes2:
            dynamic_shapes = tuple({i: torch.export.Dim.AUTO for i, size in enumerate(x.shape) if size != shape[i]}
                                   for x, shape in zip(args, input_shapes2))

            # export specializes dimensions of size zero or one
            if any(x.shape[i] < 2 for x, dims in zip(args, dynamic_shapes) for i in dims):
                if inputs2 is not None and all(x.shape[i] >= 2 for x, dims in zip(args2, dynamic_shapes) for i in dims):
                    args = args2
                else:
                    samples = []
                    for x, shape, dims in zip(args, input_shapes2, dynamic_shapes):
                        size = list(x.shape)
                        for i in dims:
                            if size[i] < 2:
                                size[i] = max(2, shape[i])
                        if size != list(x.shape):
                            x = x.expand(size).contiguous() if x.numel() else x.new_zeros(size)
                        samples.append(x)
                    args = tuple(samples)

        ep = torch.export.export(model, args, dynamic_shapes=dynamic_shapes)
        torch.export.save(ep, ptpath)
    else:
        mod = torch.jit.trace(model, inputs, check_trace=check_trace)
        mod.save(ptpath)

    from . import convert
    return convert(ptpath, inputs, inputs2, input_shapes, input_types, input_shapes2, input_types2, device, customop, moduleop, optlevel, pnnxparam, pnnxbin, pnnxpy, pnnxonnx, ncnnparam, ncnnbin, ncnnpy, fp16)
