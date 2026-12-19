# Copyright 2020 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch
import os
from .utils import check_type, get_shape_from_inputs, get_type_from_inputs, generate_inputs_arg, str_in_list_to_str
import subprocess
from .. import EXEC_PATH

def convert(ptpath, inputs = None, inputs2 = None, input_shapes = None, input_types = None,
            input_shapes2 = None, input_types2 = None, device = None, customop = None,
            moduleop = None, optlevel = None, pnnxparam = None, pnnxbin = None,
            pnnxpy = None, pnnxonnx = None, ncnnparam = None, ncnnbin = None, ncnnpy = None, fp16 = True):

    check_type(ptpath, "modelname", [str], "str")
    check_type(inputs, "inputs", [torch.Tensor, tuple, list], "torch.Tensor or tuple/list of torch.Tensor")
    check_type(inputs2, "inputs2", [torch.Tensor, tuple, list], "torch.Tensor or tuple/list of torch.Tensor")
    check_type(input_shapes, "input_shapes", [list], "list of list with int type inside")
    check_type(input_types, "input_types", [str, list], "str or list of str")
    check_type(input_shapes2, "input_shapes2", [list], "list of list with int type inside")
    check_type(input_types2, "input_types2", [str, list], "str or  list of str")
    check_type(device, "device", [str], "str")
    check_type(customop, "customop", [str, list], "str or list of str")
    check_type(moduleop, "moduleop", [str, list], "str or list of str")
    check_type(optlevel, "optlevel", [int], "int")

    if isinstance(inputs, torch.Tensor):
        inputs = [inputs]
    if isinstance(inputs2, torch.Tensor):
        inputs2 = [inputs2]

    if inputs is not None:
        input_shapes = get_shape_from_inputs(inputs)
        input_types = get_type_from_inputs(inputs)
    elif input_shapes is None and input_types is None:
        input_shapes = []
        input_types = []
    elif input_shapes is None or input_types is None:
        raise ValueError("input_shapes and input_types should be specified together.")

    if input_types and (not input_shapes or isinstance(input_shapes[0], int)):
        input_shapes = [input_shapes]
    if isinstance(input_types, str):
        input_types = [input_types]

    if inputs2 is not None:
        input_shapes2 = get_shape_from_inputs(inputs2)
        input_types2 = get_type_from_inputs(inputs2)
    elif input_shapes2 == [] and input_types2:
        input_shapes2 = [[]]
    elif input_shapes2 and isinstance(input_shapes2[0], int):
        input_shapes2 = [input_shapes2]
    if input_types2 is None:
        input_types2 = input_types
    elif isinstance(input_types2, str):
        input_types2 = [input_types2]

    if customop is None:
        customop = []
    elif type(customop) != list:
        customop = [customop]
    if moduleop is None:
        moduleop = []
    elif type(moduleop) != list:
        moduleop = [moduleop]
    if device is None:
        device = "cpu"
    if optlevel is None:
        optlevel = 2

    command_list = [EXEC_PATH, ptpath, "device=" + device, "optlevel=" + str(optlevel)]
    if input_shapes or input_types:
        input_arg1 = generate_inputs_arg(input_shapes, input_types)
        command_list.append("inputshape=" + input_arg1)
    if input_shapes2:
        input_arg2 = generate_inputs_arg(input_shapes2, input_types2)
        command_list.append("inputshape2=" + input_arg2)
    if customop:
        command_list.append("customop=" + str_in_list_to_str(customop))
    if moduleop:
        command_list.append("moduleop=" + str_in_list_to_str(moduleop))
    if pnnxparam is not None:
        command_list.append("pnnxparam=" + pnnxparam)
    if pnnxbin is not None:
        command_list.append("pnnxbin=" + pnnxbin)
    if pnnxpy is not None:
        command_list.append("pnnxpy=" + pnnxpy)
    if pnnxonnx is not None:
        command_list.append("pnnxonnx=" + pnnxonnx)
    if ncnnparam is not None:
        command_list.append("ncnnparam=" + ncnnparam)
    if ncnnbin is not None:
        command_list.append("ncnnbin=" + ncnnbin)
    if ncnnpy is not None:
        command_list.append("ncnnpy=" + ncnnpy)
    if not fp16:
        command_list.append("fp16=0")

    subprocess.run(command_list, stdout=subprocess.PIPE, text=True, cwd=os.getcwd(), check=True)

    # return pnnx model
    if pnnxpy is None:
        pnnxpy = os.path.splitext(ptpath)[0] + '_pnnx.py'

    # sanitize aaa/bbb-ccc/xxx-yyy.py to aaa/bbb-ccc/xxx_yyy.py
    pnnxpy = os.path.join(os.path.dirname(pnnxpy), os.path.basename(pnnxpy).replace('-', '_'))

    pnnx_module_name = os.path.splitext(pnnxpy)[0]

    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location(pnnx_module_name, pnnxpy)
    foo = importlib.util.module_from_spec(spec)
    sys.modules[pnnx_module_name] = foo
    spec.loader.exec_module(foo)
    return foo.Model()
