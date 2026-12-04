# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import os
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.rnn = nn.RNN(input_size=32, hidden_size=16, nonlinearity="relu")

    def forward(self, x, h):
        x, _ = self.rnn(x, h)
        return x

def test():
    net = Model().eval()
    torch.set_grad_enabled(False)
    x = torch.rand(8, 2, 32)
    h = torch.rand(1, 2, 16)
    mod = torch.jit.trace(net, (x, h), check_trace=False)
    mod.save("test_nn_RNN_relu.pt")

    os.system("../../src/pnnx test_nn_RNN_relu.pt inputshape=[8,2,32],[1,2,16] 2> test_nn_RNN_relu.log")

    # the converter must actually have produced the ncnn model
    if not os.path.exists("test_nn_RNN_relu.ncnn.param"):
        print("pnnx did not produce test_nn_RNN_relu.ncnn.param")
        return False

    # nn.RNN(nonlinearity="relu") is not equivalent to the tanh-only ncnn RNN layer.
    # The converter must not silently rewrite it into that layer; it should stay an
    # unsupported op instead of producing a model that computes the wrong values.
    with open("test_nn_RNN_relu.ncnn.param", "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.split(" ")[0] == "RNN":
                print("relu nn.RNN was silently rewritten to the tanh-only ncnn RNN layer")
                return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
