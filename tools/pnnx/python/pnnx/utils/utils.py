# Copyright 2020 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch

def check_type(data, dataname, types, typesname):
    if not(data is None):
        if (type(data) in types):
            return True
        else:
            raise Exception(dataname + " should be "+ typesname + ".")
    else:
        return True

def get_shape_from_inputs(inputs):
    return [list(x.shape) for x in inputs]

def input_types_dict():
    types = {'f32': torch.float32, 'f64': torch.float64, 'f16': torch.float16, 'bf16': torch.bfloat16,
             'u8': torch.uint8, 'i8': torch.int8, 'i16': torch.int16, 'i32': torch.int32, 'i64': torch.int64,
             'c64': torch.complex64, 'c128': torch.complex128, 'bool': torch.bool}
    if hasattr(torch, 'complex32'):
        types['c32'] = torch.complex32
    return types

def get_type_from_inputs(inputs):
    types = {dtype: name for name, dtype in input_types_dict().items()}
    return [types[x.dtype] for x in inputs]

def normalize_input_shapes(shapes, types):
    if isinstance(types, str):
        types = [types]
    if types and (not shapes or isinstance(shapes[0], int)):
        shapes = [shapes]
    if len(shapes) != len(types):
        raise ValueError("input shapes and types should have the same length")
    return shapes, types

def generate_inputs_arg(shapes, types):
    return ','.join('[' + ','.join(map(str, shape)) + ']' + t for shape, t in zip(shapes, types))

def str_in_list_to_str(input_list):
    generated_str = ""
    for i in range(0, len(input_list) - 1):
        generated_str += input_list[i] + ','
    generated_str += input_list[-1]
    return generated_str

