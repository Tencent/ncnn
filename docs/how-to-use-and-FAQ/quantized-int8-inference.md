# Post Training Quantization Tools

To support int8 model deployment on mobile devices,we provide the universal post training quantization tools which can convert the float32 model to int8 model.

## User Guide

Example with mobilenet, just need three steps.

### 1. Optimize model

NOTE: **If your model is converted via pnnx, skip this step.**

```shell
./ncnnoptimize mobilenet.param mobilenet.bin mobilenet-opt.param mobilenet-opt.bin 0
```

### 2. Create the calibration table file

#### 2.1 From image

We suggest that using the verification dataset for calibration, which is more than 5000 images.

Some imagenet sample images here https://github.com/nihui/imagenet-sample-images

```shell
find images/ -type f > imagelist.txt
./ncnn2table mobilenet-opt.param mobilenet-opt.bin imagelist.txt mobilenet.table mean=[104,117,123] norm=[0.017,0.017,0.017] shape=[224,224,3] pixel=BGR thread=8 method=kl
```

* mean and norm are the values you passed to ```Mat::substract_mean_normalize()```
* shape is the blob shape of your model, [w,h] or [w,h,c]

>
    * if w and h both are given, image will be resized to exactly size.
    * if w and h both are zero or negative, image will not be resized.
    * if only h is zero or negative, image's width will scaled resize to w, keeping aspect ratio.
    * if only w is zero or negative, image's height will scaled resize to h

* pixel is the pixel format of your model, image pixels will be converted to this type before ```Extractor::input()```
* thread is the CPU thread count that could be used for parallel inference
* method is the post training quantization algorithm, kl, aciq, eq and percentile are currently supported

To use percentile calibration, set `method=percentile`. The optional `percentile` argument accepts one value or a list of candidate values in `(0, 1]`; ncnn2table will select the candidate with the lowest quantization error.

Percentile calibration uses the absolute input activation values, including zeros, of Convolution, ConvolutionDepthWise and InnerProduct layers. It does not calibrate the dynamic inputs of Gemm or MultiHeadAttention.

```shell
./ncnn2table mobilenet-opt.param mobilenet-opt.bin imagelist.txt mobilenet.table mean=[104,117,123] norm=[0.017,0.017,0.017] shape=[224,224,3] pixel=BGR thread=8 method=percentile
```

or you can specify the value of percentile:

```shell
./ncnn2table mobilenet-opt.param mobilenet-opt.bin imagelist.txt mobilenet.table mean=[104,117,123] norm=[0.017,0.017,0.017] shape=[224,224,3] pixel=BGR thread=8 method=percentile percentile=0.9999
```

If your model has multiple input nodes, you can use multiple list files and other parameters

```shell
./ncnn2table mobilenet-opt.param mobilenet-opt.bin imagelist-bgr.txt,imagelist-depth.txt mobilenet.table mean=[104,117,123],[128] norm=[0.017,0.017,0.017],[0.0078125] shape=[224,224,3],[224,224,1] pixel=BGR,GRAY thread=8 method=kl
```

#### 2.2 From npy

We suggest that using the validation(development) set for calibration.

Use the same preprocessing as the training set to get the input vectors, in the case of batchsize=1, store each input vector as an npy file, n inputs correspond to n npy files, the actual stored vectors to remove the batch dimension.


test net, shape is in NCHW format, but there's no `N`.
```txt
in0, shape=[512]
in1, shape=[2, 1, 64]
in2, shape=[2, 1, 64]
```

filelist_in0.txt
```txt
0_in0.npy
1_in0.npy
2_in0.npy
...
```

filelist_in1.txt
```txt
0_in1.npy
1_in1.npy
2_in1.npy
...
```

filelist_in2.txt
```txt
0_in2.npy
1_in2.npy
2_in2.npy
...
```

```shell
./ncnn2table test.param test.bin filelist_in0.txt,filelist_in1.txt,filelist_in2.txt test.table shape=[512],[64,1,2],[64,1,2] thread=8 method=kl type=1
```
**Here shape is WHC, because the order of the arguments to `ncnn::Mat`.**

ncnn2table can generate static weight scales without a calibration dataset for RNN,GRU,LSTM,MultiHeadAttention,Gemm and Embed layers

```shell
./ncnn2table rnn.param rnn.bin rnn.table method=kl
```

### 3. Quantize model

```shell
./ncnn2int8 mobilenet-opt.param mobilenet-opt.bin mobilenet-int8.param mobilenet-int8.bin mobilenet.table
```

For Gemm layers, ncnn2int8 uses `<layer_name>_param_0` scales for constant A and `<layer_name>_param_1` for constant B when present in the table. If none of the required Gemm scales are present, it computes them using absmax, preserving compatibility with older tables and conversion without a table. If some required scales are present but others are missing, or the number of values is incorrect, conversion fails without saving the output model.

## Block quantized Gemm and MultiHeadAttention

LLM-oriented `Gemm` and `MultiHeadAttention` block quantization is separate from the post training int8 flow above. By default, the 4-bit and 6-bit modes store signed int4/int6 blocks and keep activations and output in fp32. For 4-bit weights, pass `act=int8` to `ncnnllm2int` to quantize activations dynamically per row and block. The 8-bit CPU mode is dynamic W8A8 per-block: it stores constant weights as signed int8, dynamically quantizes each fp32 activation row and block to signed int8 for every forward, accumulates int8 dot products in int32, applies the activation and weight descales at each block boundary, and produces fp32 output. The 8-bit mode has no W8A32 compatibility path.

The workflow is similar to `ncnn2table` and `ncnn2int8`:

```shell
./ncnnllm2table in.param in.bin model.llm.table method=minmax bits=6 block=64
./ncnnllm2int in.param in.bin out.param out.bin model.llm.table
```

method can be minmax,mseclip,awq,gptq. bits can be 4,6,8. `bits=8` selects dynamic W8A8 per-block execution on CPU. block can be 32,64,128. thread is the CPU thread count.

awq and gptq need calibration data, same as npy calibration in ncnn2table.

```shell
./ncnnllm2table in.param in.bin calib.list awq.llm.table method=awq bits=4 block=64 type=1 shape=[...]
./ncnnllm2int in.param in.bin awq.param awq.bin awq.llm.table
```

```shell
./ncnnllm2table in.param in.bin calib.list gptq.llm.table method=gptq bits=4 block=128 type=1 shape=[...]
./ncnnllm2int in.param in.bin gptq.param gptq.bin gptq.llm.table
```

The calibration list format follows `ncnn2table`.

```text
gemm_name_param_1 bits=4 block=64 method=mseclip scale0 scale1 ...
mha_name_param_0  bits=4 block=64 method=mseclip scale0 scale1 ...
mha_name_param_1  bits=4 block=64 method=mseclip scale0 scale1 ...
mha_name_param_2  bits=4 block=64 method=mseclip scale0 scale1 ...
mha_name_param_3  bits=4 block=64 method=mseclip scale0 scale1 ...
```

For `MultiHeadAttention`, `_param_0/_param_1/_param_2/_param_3` are q/k/v/out weights.

```text
gemm_name_param_1_input_scale method=awq scale0 scale1 ...
mha_name_param_0_input_scale  method=awq scale0 scale1 ...
```

`method=gptq` uses fixed symmetric block scales and standard GPTQ error compensation. It writes packed qweight files and records them in the table.

```text
gemm_name_param_1 bits=4 block=128 method=gptq qweight=gemm.qweight scale0 scale1 ...
```

The table is text and may be edited before conversion. Missing `Gemm` rows are skipped. `MultiHeadAttention` q/k/v/out rows must exist together. Unused rows are rejected and at least one layer must be quantized.

The generated layer `quantize_term` is `bits * 100 + w4a8 * 20 + input_scale * 10 + block_code`. Block codes 0, 1 and 2 select 32, 64 and 128 weights. Only 4-bit weights allow `w4a8=1`. Dynamic W4A8 keeps the same packed weight file.

For quick conversion without saving a table, `ncnnllm2int` can still compute scales directly:

```shell
./ncnnllm2int in.param in.bin out.param out.bin method=minmax bits=6 block=64
./ncnnllm2int in.param in.bin w4a8.param w4a8.bin bits=4 block=64 act=int8
```

For table-driven conversion, append `act=int8` after the table name to enable W4A8 for its 4-bit rows. This also works with AWQ input scales and GPTQ packed weights. `Gemm` supports dynamic W4A8 on CPU and Vulkan. `MultiHeadAttention` applies it to the four CPU projections. Set `net.opt.use_int8_inference = false` before loading a W4A8 model to use floating-point activations.

This format is signed symmetric scale-only. Zero point is not used.

## Transformer weight import and quantization

Build with `NCNN_WEIGHT_QUANT=ON` and `NCNN_BUILD_TOOLS=ON`. Use `NCNN_VULKAN=ON` for the Vulkan paths. The tools emit standard ncnn `.param` and `.bin` files using magic `7767517`.

`ncnnllm2table`, `ncnnllm2int`, `ncnndit2table` and `ncnndit2int` take ncnn models as input. GGUF and ComfyUI checkpoints have their own import commands.

### Quantize an ncnn model to Q4_0 or Q8_0

```shell
./ncnnllm2int in.param in.bin q4.param q4.bin format=q4_0
./ncnnllm2int in.param in.bin q8.param q8.bin format=q8_0
```

This converts floating-point `Gemm` layers with dynamic A and constant B and floating-point `Embed` tables to mode 903 (Q4_0) or 900 (Q8_0). Each row must have a multiple of 32 weights. The converter skips incompatible layers and reports an error if no layer was converted. Both B layouts are accepted. Choose `method=minmax` (default) or `method=mseclip`. Both formats use a little-endian FP16 multiplier per 32 weights and take no calibration table. Q4_0 minmax maps the first value of largest magnitude to -8. The multiplier may be negative. Conversion fails if a multiplier overflows FP16. The existing `bits=8 block=32` command still produces mode 800 with FP32 divisors.

### Import GGUF tensors using a custom graph

```shell
./ncnngguf2ncnn model.gguf template.ncnn.param out.ncnn.param out.ncnn.bin mapping.txt
```

The mapping selects tensors for one graph, producing `out.ncnn.param` and `out.ncnn.bin`. Give one ncnn layer name, GGUF weight name and optional GGUF bias name per line. Lines starting with `#` are ignored.

```text
rmsn_0 blk.0.attn_norm.weight
gemm_0 blk.0.attn_q.weight blk.0.attn_q.bias
gemm_1 blk.0.attn_k.weight blk.0.attn_k.bias
```

Map every weighted layer in the template. The converter reads the type of each mapped matrix independently. A Q4_K_M file can combine Q4_K and Q6_K in the same graph. F32, F16 and BF16 matrices retain their original storage precision. A file containing other mapped types such as Q4_1 or Q5_K requires additional format support.

| GGUF matrix | ncnn mode | Weights per full block | GGUF bytes | ncnn bytes |
| --- | --- | --- | --- | --- |
| Q4_0 | 903 | 32 | 18 | 18 |
| Q8_0 | 900 | 32 | 34 | 34 |
| Q4_K | 904 | 256 | 144 | 152 |
| Q6_K | 905 | 256 | 210 | 212 |

`Gemm` and `Embed` share the same [packed weight layout](../developer-guide/operators.md#gemm). The converter packs integer codes in K order without requantization. Q4_0 and Q8_0 keep their FP16 multipliers. For Q4_K and Q6_K, the converter expands the block multipliers to FP32 and stores the subblock coefficients in a separate byte array. The table excludes alignment padding at the end of each array.

GGUF input requires complete blocks in each row. Native ncnn models can end a row with a partial block when K is a multiple of 32 for Q4_K or 16 for Q6_K. The last block keeps its FP32 multipliers and stores only the remaining codes and coefficients.

Affine `RMSNorm` and optional vector biases use F32. The template supplies the graph structure, dimensions and operator parameters. Other tensors in the GGUF file are ignored. To reuse tied weights, map the embedding and output layers to the same tensor in their respective graphs.

#### Benchmark LLM templates

The example script generates maps for the Qwen3-0.6B, Qwen2.5-0.5B and TinyLlama-1.1B templates under `benchmark/models/llm`. Check the layer order and RoPE layout before using another graph. The converter takes the operator settings from the template, including normalization epsilon and the RoPE pairing convention.

```shell
model=benchmark/models/llm/qwen3_0.6b
gguf=Qwen3-0.6B-Q8_0.gguf
python3 examples/quantize/gguf_llm.py "${model}_decoder.ncnn.param" "${model}_proj_out.ncnn.param" qwen3 --tied
./ncnngguf2ncnn "$gguf" qwen3.decoder.param qwen3.decoder.ncnn.param qwen3.decoder.ncnn.bin qwen3.decoder.map
./ncnngguf2ncnn "$gguf" qwen3.embed.param qwen3.embed.ncnn.param qwen3.embed.ncnn.bin qwen3.embed.map
./ncnngguf2ncnn "$gguf" "${model}_proj_out.ncnn.param" qwen3.proj_out.ncnn.param qwen3.proj_out.ncnn.bin qwen3.proj_out.map
```

Use `--tied` when the output projection uses `token_embd.weight`. With these bias-free templates the two generated weight files are identical. Load both graphs with `qwen3.embed.ncnn.bin` to share file-backed pages through `Net::opt.use_mapped_model_loading`. Omit `--tied` when the checkpoint has a separate `output.weight`. For TinyLlama GGUF with adjacent Q/K rotary pairs, use `--interleaved` to set `RotaryEmbed` in the generated decoder template.

Set `net.opt.use_int8_inference` before loading the model. When enabled, Q4_0 and Q8_0 quantize activations in groups of 32 on CPU and Vulkan. Q4_K and Q6_K quantize activations in groups of up to 256 on CPU and use floating-point activations on Vulkan. Disabling this option selects floating-point activations for all four types. `Embed` decodes just the requested rows on CPU.

### Quantize an ncnn DiT model

`ncnndit2int` converts a floating-point ncnn `.param/.bin` model. It can compute the weight scales directly or read a table from `ncnndit2table`.

```shell
./ncnndit2int in.param in.bin out-int8.param out-int8.bin storage=bf16
./ncnndit2int in.param in.bin out-int6.param out-int6.bin bits=6 block=64 storage=bf16
./ncnndit2int in.param in.bin out-int4.param out-int4.bin bits=4 block=64 storage=bf16

./ncnndit2table in.param in.bin model.dit.table convrot=auto method=mseclip include=layers.txt
./ncnndit2int in.param in.bin out-convrot.param out-convrot.bin model.dit.table storage=bf16
```

Weight-only INT8 is the default and uses one scale per output channel. Weight-only INT6 and INT4 pack signed weights in K groups of 32, 64 (default) or 128. All three support `method=minmax` (default) and `method=mseclip`. FP16 and BF16 weights are loaded in FP32 for conversion.

For ConvRot INT8, set `convrot=auto` or give a regular Hadamard group size such as `convrot=256`. The tool rotates weights along K before calculating their scales. `auto` selects the largest of 256, 64, 16 and 4 that divides each layer's K and skips dimensions without a valid group. An explicit group must divide K for each selected eligible Gemm. A layer listed in `include` must support the requested conversion unless also excluded. By default INT8 uses floating-point activations (901) without rotation and dynamic INT8 activations (902) with rotation. Set `act=float` or `act=int8` independently of rotation to override this choice. For example, `bits=8 convrot=256 act=float` keeps the rotation with floating-point activations. Use `bits=8 act=int8` for dynamic W8A8 without rotation. INT4 and INT6 support floating-point activations only.

Optional `include=file` and `exclude=file` take one Gemm layer name per line. `storage` controls tagged floating-point weights in the output. Keep the same storage option when comparing direct and table-driven conversion.

A DiT table must contain exactly one row for each Gemm. Use `keep` to leave a layer unchanged. If table generation fails, the existing table is preserved. Quantized rows record the mode, dimensions and the scale values in output-channel order. INT4 and INT6 store divisors in K-group order within each channel. INT8 stores multipliers. The optional `act` field follows `convrot`. Omitting it keeps the defaults above. A row with no scale values requests recomputation using its settings.

```text
gemm_0 bits=8 block=0 convrot=256 act=float method=mseclip N=3840 K=3840
gemm_1 bits=4 block=64 convrot=0 method=minmax N=3840 K=3840
gemm_2 keep
```

### ComfyUI ConvRot INT8 and W4A8

```shell
./ncnncomfy2int8 in.param in.bin checkpoint.safetensors out.param out.bin mapping.txt
```

Map a `Gemm` to a module and a zero-based first output row. The converter reads as many rows as the layer has outputs. This allows several layers to share a fused projection. Map an affine `RMSNorm` directly to its weight tensor, omitting the row offset.

```text
rmsn_0 block.norm.weight
gemm_0 block.qkv 0
gemm_1 block.qkv 1024
gemm_2 block.qkv 2048
```

Unmapped layers keep their weights from `in.bin`. Pass `-` in its place when the mapping supplies all weights. Use `storage=fp16` or `storage=bf16` to change the precision of tagged floating-point weights. The default is `storage=fp32`.

The converter reads each module's `.comfy_quant` metadata and supports `int8_tensorwise` and `asym_w4a8_int8`. For W4A8 it imports packed `.weight` codes, FP32 `.weight_s_channel`, FP8 E4M3 or FP32 `.weight_s_rel`, and an optional 16-entry `.weight_codebook`. Without a codebook, code `q` maps to `q - 8`. The defaults are `convrot_groupsize=256` and `group_size=16`. The converter rejects checkpoints with a per-group additive `.weight_correction`, which modes 906 and 907 cannot represent.

The runtime rotates each input row along K. It reconstructs INT8 weights from the codebook and relative scale as needed, keeping the weights packed in memory. Mode 906 uses dynamic per-row INT8 activations on CPU and on Vulkan devices with an accelerated INT8 dot product or cooperative matrix. Other Vulkan devices use floating-point activations. Set `net.opt.use_int8_inference = false` to use floating-point activations explicitly. Checkpoints with `full_precision_matrix_mult=true` select mode 907 and always use floating-point activations.

For Z-Image-Turbo, generate the mapping from the matching transformer graph. The example accepts `context_refiner`, `noise_refiner` and `layers`.

```shell
python3 examples/quantize/zimage.py in.param layers > layers.map
./ncnncomfy2int8 in.param - checkpoint.safetensors out.param out.bin layers.map
```

## use ncnn int8 inference

the ncnn library would use int8 inference automatically, nothing changed in your code

```cpp
ncnn::Net mobilenet;
mobilenet.load_param("mobilenet-int8.param");
mobilenet.load_model("mobilenet-int8.bin");
```

## mixed precision inference

Before quantize your model, comment the layer weight scale line in table file, then the layer will do the float32 inference

```
conv1_param_0 156.639840536
```

```
#conv1_param_0 156.639840536
```
