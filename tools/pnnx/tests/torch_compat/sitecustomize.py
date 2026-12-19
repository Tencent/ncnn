# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import torch

# torch 2.16 removed the public torchscript entry points
if not hasattr(torch.jit, 'trace'):
    torch.jit.trace = torch.jit._trace.trace
if not hasattr(torch.jit, 'script'):
    torch.jit.script = torch.jit._script.script
if not hasattr(torch.jit, 'load'):
    torch.jit.load = torch.jit._serialization.load
