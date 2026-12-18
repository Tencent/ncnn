# Caffe to ncnn conversion guide

Use [pnnx](https://github.com/pnnx/pnnx) to convert Caffe models to ncnn.
It replaces the standalone `caffe2ncnn` tool. You can convert a model without
installing Caffe.

pnnx supports the Caffe V2 format (`layer`). For older models using `layers`,
upgrade the network with Caffe's `upgrade_net_proto_text` and the weights
with `upgrade_net_proto_binary` before conversion.

## Convert a model

Place the deployment network and trained weights in the same directory with
the same base name, for example `model.prototxt` and `model.caffemodel`.
Pass the network file to a version of pnnx with Caffe support.

```sh
pnnx model.prototxt
```

pnnx loads the weights automatically and writes `model.ncnn.param` and
`model.ncnn.bin`. Use the blob names in the generated `.param` file when
calling `ex.input()` and `ex.extract()`. A model with one input and one
output uses `in0` and `out0`.

If the network omits the input shape, supply it in NCHW order for an image
model. Quote the argument to keep the shell from expanding the brackets.

```sh
pnnx model.prototxt 'inputshape=[1,3,224,224]'
```

The generated Python examples use random input data. For models with
`Embed` or ROI layers, supply valid vocabulary indices or region coordinates
before running the examples. Use image index 0 for each region.

## Try SqueezeNet

The [examples](../../examples) directory contains a matching pair of Caffe
files. From the ncnn repository root, run the following commands to keep
the weights in FP32 and choose the output filenames.

```sh
cd examples
pnnx squeezenet_v1.1.prototxt ncnnparam=squeezenet.param ncnnbin=squeezenet.bin fp16=0
```

If you build [pnnx from source](../pnnx), install the protobuf development
files and a matching `protoc` before configuring CMake. Look for
`Building with caffe2pnnx` in the configuration output.
