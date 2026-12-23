# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import os
import subprocess
import sys

import pytest

import ncnn


def run_and_exit(code, cwd):
    # import the same ncnn package as this process, not a source tree found from the working directory
    env = dict(os.environ)
    ncnn_parent = os.path.dirname(os.path.dirname(os.path.abspath(ncnn.__file__)))
    env["PYTHONPATH"] = os.pathsep.join(
        [ncnn_parent] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=120,
    )


@pytest.mark.skipif(
    not hasattr(ncnn, "get_gpu_count"), reason="ncnn is built without vulkan"
)
def test_exit_after_gpu_enumeration(tmp_path):
    proc = run_and_exit("import ncnn; ncnn.get_gpu_count()", tmp_path)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")


@pytest.mark.skipif(
    not hasattr(ncnn, "get_gpu_count"), reason="ncnn is built without vulkan"
)
def test_exit_with_live_vulkan_net(tmp_path):
    if ncnn.get_gpu_count() == 0:
        pytest.skip("no vulkan device")

    code = """
import ncnn
net = ncnn.Net()
net.opt.use_vulkan_compute = True
net.load_param_mem("7767517\\n2 2\\nInput in 0 1 in\\nAbsVal abs 1 1 in out\\n")
net.load_model(ncnn.DataReaderFromEmpty())
m = ncnn.Mat(16, 16, 4)
m.fill(-1.0)
ex = net.create_extractor()
ex.input("in", m)
ret, out = ex.extract("out")
assert ret == 0
"""
    proc = run_and_exit(code, tmp_path)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")


@pytest.mark.skipif(
    not hasattr(ncnn, "get_gpu_count"), reason="ncnn is built without vulkan"
)
def test_exit_without_interpreter_finalization(tmp_path):
    proc = run_and_exit("import ncnn, os; ncnn.get_gpu_count(); os._exit(0)", tmp_path)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
