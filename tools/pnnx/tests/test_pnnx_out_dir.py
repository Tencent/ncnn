# SPDX-License-Identifier: BSD-3-Clause

import subprocess
import tempfile
from pathlib import Path

import torch
from packaging import version


def test():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        output = root / "output files"
        output.mkdir()
        model = torch.nn.ReLU().eval()
        x = torch.rand(1, 3)
        if version.parse(torch.__version__) < version.parse('2.16'):
            source = root / "my-model.pt"
            torch.jit.trace(model, x).save(str(source))
            args = ["inputshape=[1,3]"]
        else:
            source = root / "my-model.pt2"
            torch.export.save(torch.export.export(model, (x,)), str(source))
            args = []

        custom = root / "custom.param"
        command = ["../src/pnnx", str(source)] + args
        subprocess.run(command + ["pnnxparam=" + str(custom), "out_dir=" + str(output)], check=True)
        assert custom.is_file()
        assert not (output / "my_model.pnnx.param").exists()
        for suffix in (".pnnx.bin", "_pnnx.py", ".ncnn.param", ".ncnn.bin", "_ncnn.py"):
            assert (output / ("my_model" + suffix)).is_file()
            assert not (root / ("my_model" + suffix)).exists()

        subprocess.run(command + ["out_dir="], check=True)
        assert (root / "my_model.pnnx.param").is_file()


if __name__ == "__main__":
    test()
