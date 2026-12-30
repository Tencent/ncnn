# high-performance transformer inference with mha kv cache in ncnn

This document details the implementation and usage of the key-value (kv) cache for the `MultiHeadAttention` and `SDPA` layer in ncnn. This feature significantly accelerates autoregressive inference for Transformer-based models, such as large language models and other encoder-decoder architectures.

## 1. what is kv cache?

### the challenge of autoregressive inference

Transformer models generate output token by token in a process called autoregressive decoding. In each step, the model takes the previously generated tokens as input to predict the next one. A core component of this is the self-attention mechanism, which computes query (q), key (k), and value (v) matrices based on the sequence generated so far.

Without optimization, the model must recompute the k and v matrices for all preceding tokens at every single step. For a sequence of length `N`, the computational cost for the self-attention mechanism is roughly proportional to `N^2`. As the sequence grows, this becomes a significant performance bottleneck.

### the solution: kv cache

**kv cache** is an optimization technique that stores the key and value tensors from previous decoding steps. When generating a new token, we only need to compute the k and v for the *current* token and append them to the cached values. The model then uses the full set of cached k and v tensors for the attention calculation.

### key benefits

- **dramatic speed-up:** It reduces the computational complexity of the self-attention mechanism from O(N^2) per step to approximately O(N). This drastically cuts down inference latency, especially for long sequences.
- **reduced computation:** It eliminates redundant calculations, saving significant computational resources and energy.
- **enables real-time applications:** The performance gain makes it feasible to deploy large Transformer models for interactive and real-time tasks.

## 2. ncnn kv cache implementation

ncnn introduces kv cache support directly into its `MultiHeadAttention` and `SDPA` layer. The implementation is designed to be efficient and flexible, handling both the dynamic cache of self-attention and the static k/v of cross-attention found in encoder-decoder architectures.

### self-attention vs. cross-attention cache logic

The caching strategy is fundamentally different for self-attention and cross-attention layers within a decoder.

#### self-attention (dynamic cache)
- **purpose:** Allows the decoder to attend to previously generated tokens in its own sequence (e.g., the text being generated).
- **cache Logic:** The cache is **dynamic** and grows with each generated token. In step `t`, the k and v for token `t` are computed and appended to the cache from step `t-1`.
- **ncnn implementation:** The `MultiHeadAttention` and `SDPA` layers for self-attention are modified to accept two additional inputs (`cache_k_in`, `cache_v_in`) and produce two corresponding outputs (`cache_k_out`, `cache_v_out`). The `7=1` parameter enables this dynamic caching behavior inside the layer.

#### cross-attention (static k/v)
- **purpose:** Allows the decoder to attend to the output of the encoder (e.g., attending to audio features in speech recognition, or an input sentence in translation).
- **cache Logic:** The k and v matrices are derived from the encoder's output, which is computed only **once** per input sequence. Therefore, the k and v for cross-attention are **static** and do not change during the decoding process. They are "cached" in the sense that they are pre-computed and reused in every decoding step.
- **ncnn implementation:** A `MultiHeadAttention` layer with separate query and key/value blobs reuses an existing cache without appending it. `SDPA` treats its current key/value inputs as append data; the caller therefore controls whether more data is appended.

## 3. ncnn kv cache representation

Treat each K and V as an opaque handle. Feed the pair back to the same layer of the same network. Start with empty caches when changing the model, CPU instruction set, backend, storage precision or packing options. The buffers have no format tag and cannot serve as a portable file format.

When calling `SDPA::forward()` directly, use the same storage type for Q, the current K and V, and the optional attention mask. ARM and x86 select the kernel from Q and the storage options. `Extractor` applies the layer's storage options to all four inputs.

Leave at least one key unmasked for each query. SDPA does not define the result for a fully masked row.

For a layer with `7=1`, the last two inputs carry past K and V. The first output is the attention result and the next two outputs carry updated K and V. The extractor skips ordinary packing and casting on the two CPU cache ports. Vulkan keeps native pack1 caches and unpacks a pack4 cache uploaded from a host `Mat`. The allocator only controls allocation lifetime and reuse.

Connect the cache inputs and outputs directly to the corresponding `SDPA` or `MultiHeadAttention` layer. Do not insert `Split` or other layers on these paths. The network may repack or cast the cache before running an intermediate layer. Ordinary Q, K and V inputs can still pass through `Split`.

Use `ex.extract(index, cache, 1)` for cache outputs. This preserves storage precision, allocator and capacity. Direct C++ extraction of these outputs also preserves the layout with the default type. Python tuple extraction makes a copy by default. Pass `type=1` in a decode loop to reuse the buffers.

### choosing a cpu layout

Set `net.opt.use_packing_layout` before loading the network. With its default value of `true`, each backend chooses a persistent layout. Setting it to `false` selects linear CPU caches and also disables ordinary packing elsewhere in the network. Both settings use the tiled attention kernels for supported floating point inputs.

| CPU path | K | V |
| --- | --- | --- |
| ARM NEON floating-point SDPA, FP32, FP16 or BF16 storage | panels of four tokens | linear |
| x86 floating-point SDPA, FP32 or BF16 storage | native panels | native panels |
| SDPA with INT8 GEMM (`18=2`) | linear | linear |
| CPU MHA, reference SDPA and SDPA with packing disabled | linear | linear |

A linear head stores one contiguous row per token. A packed head groups tokens to match the load order of the attention kernel. The choice stays fixed across prefill, single-token decode and multi-token verification. The logical length is `Mat::h`. Each head starts at a multiple of `Mat::cstep` elements, including reserved capacity. Neither the public `Mat` layout nor the model parameter format needs an extra field.

### quantized projections

For Q8_0, Q4_0, Q4_K, Q6_K and ConvRot models, set the quantization parameters on each projection `Gemm`. The projections can use different weight formats. Set `7=1` on `SDPA` and leave its INT8 parameter `18` unset for floating-point attention. The cache stores projected K and V in the attention layer's storage precision. Reuse the same cache handles across prefill and decode.

Block-quantized `MultiHeadAttention` uses its own `18` parameter for all four projections. Its CPU W4A8 and W8A8 paths keep linear FP32 caches.

## 4. converting models to support kv cache

To enable kv cache, you must modify the model's `.param` file to add the necessary cache inputs and outputs to all `MultiHeadAttention` and `SDPA` layers in the decoder.

### step 1: export a sequence-length-1 model

First, export your model from its original framework (e.g., PyTorch) using a sequence length of 1 for the decoder. This creates a graph optimized for single-token generation, which is the core of the autoregressive decoding loop.

### step 2: modify the .ncnn.param file

After exporting, a script is needed to edit the generated `.ncnn.param` file to make it cache-aware.

#### A. Adding kv cache to All MultiHeadAttention and SDPA Layers

You must add cache inputs/outputs to **every** `MultiHeadAttention` / `SDPA` layer in the decoder.

- **change `input_count` and `output_count`:** Increase both by 2.
- **add blob names:** Append new, unique blob names for `cache_k_in`, `cache_v_in`, `cache_k_out`, and `cache_v_out`.
- **enable cache behavior:** Add the parameter `7=1`.

Here is a robust Python function that automates this process:
```python
def add_kv_cache_to_ncnn_param(filename):
    """
    Modifies an ncnn.param file to add a kv cache mechanism to all
    MultiHeadAttention and SDPA layers and overwrites the original file.
    This handles both self-attention and cross-attention layers.
    """
    import os

    if not os.path.exists(filename):
        print(f"Error: The file '{filename}' was not found.")
        return

    with open(filename, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    header_line_index = 1  # line 2, after magic number
    header_parts = lines[header_line_index].strip().split()
    original_layer_count = int(header_parts[0])
    original_blob_count = int(header_parts[1])

    attention_indices = [i for i, line in enumerate(lines) if line.strip().startswith("MultiHeadAttention") or line.strip().startswith("SDPA")]
    attention_count = len(attention_indices)

    if attention_count == 0:
        print("No 'MultiHeadAttention' or 'SDPA' layers found. The file will not be modified.")
        return

    # --- modify MultiHeadAttention and SDPA layers ---
    for i, line_index in enumerate(attention_indices):
        parts = lines[line_index].strip().split()
        layer_type, layer_name, input_count_str, output_count_str = parts[:4]
        input_count, output_count = int(input_count_str), int(output_count_str)

        blob_and_params = parts[4:]
        inputs = blob_and_params[:input_count]
        outputs = blob_and_params[input_count : input_count + output_count]
        params = blob_and_params[input_count + output_count:]

        # add cache I/O blobs and enable cache parameter
        inputs.extend([f"cache_k_in_{i}", f"cache_v_in_{i}"])
        outputs.extend([f"cache_k_out_{i}", f"cache_v_out_{i}"])
        params.append("7=1")

        new_line_parts = [
            f"{layer_type:<24}", f"{layer_name:<24}",
            str(input_count + 2), str(output_count + 2),
            *inputs, *outputs, *params
        ]
        lines[line_index] = " ".join(new_line_parts) + "\n"

    # --- add a single input layer to provide all cache blobs ---
    new_layer_count = original_layer_count + 1
    # each mha needs 2 new *input* blobs and produces 2 new *output* blobs.
    # the total number of unique blobs increases by 4 for each mha.
    new_blob_count = original_blob_count + (attention_count * 4)
    lines[header_line_index] = f"{new_layer_count} {new_blob_count}\n"

    # find where to insert the new input layer (after existing ones)
    insert_pos = header_line_index + 1
    while insert_pos < len(lines) and lines[insert_pos].strip().startswith("Input"):
        insert_pos += 1

    cache_blob_names = [name for i in range(attention_count) for name in (f"cache_k_in_{i}", f"cache_v_in_{i}")]
    input_layer_line = (
        f"{'Input':<24} {'kv_cache_in':<24} 0 {len(cache_blob_names)} "
        f"{' '.join(cache_blob_names)}\n"
    )
    lines.insert(insert_pos, input_layer_line)

    with open(filename, 'w', encoding='utf-8') as f:
        f.writelines(lines)

    print(f"Successfully added kv cache to {attention_count} MultiHeadAttention / SDPA layers.")

# usage:
# add_kv_cache_to_ncnn_param("your_model_decoder.ncnn.param")
```

#### B. Supporting Dynamic Sequence Length in Gemm
Feed-forward networks (`Gemm` layers) that process the output of attention blocks must support dynamic sequence lengths, as the cache grows. To achieve this, change the parameter `7=1` (constant input shape) to `7=0` (dynamic input shape) for the relevant `Gemm` layers.

```python
def update_gemm_params(param_file_path):
    """
    Finds all 'Gemm' layers and changes parameter '7=1' to '7=0'
    to support dynamic input shapes.
    """
    import re
    with open(param_file_path, 'r') as f:
        lines = f.readlines()

    new_lines = []
    for line in lines:
        if line.strip().startswith('Gemm'):
            line = re.sub(r'(\b7=)1\b', r'\g<1>0', line)
        new_lines.append(line)

    with open(param_file_path, 'w') as f:
        f.writelines(new_lines)
    print(f"Updated Gemm layers in '{param_file_path}' to support dynamic inputs.")

# usage:
# update_gemm_params("your_model_decoder.ncnn.param")
```

## 5. implementing kv cache inference logic

Your C++ inference code must manage the cache blobs across decoding steps.

### step 1: identify cache blob indices
After loading the network, identify the input and output blob indices for the cache. You can iterate through the mha layers and find the blobs you named in the conversion script.

```cpp
#include "net.h"
#include "layer_type.h"
#include <vector>
#include <string>

struct kvcache_info
{
    std::vector<int> input_indices;
    std::vector<int> output_indices;
};

void find_mha_kvcache_blobs(const ncnn::Net& net, kvcache_info& info)
{
    for (const ncnn::Layer* layer : net.layers())
    {
        // cache-enabled mha layer has 3 outputs (out, cache_k_out, cache_v_out) instead of 1
        if ((layer->typeindex == ncnn::LayerType::MultiHeadAttention || layer->typeindex == ncnn::LayerType::SDPA) && layer->tops.size() == 3)
        {
            // the script adds cache_k and cache_v as the last two inputs/outputs
            int input_count = layer->bottoms.size();
            int output_count = layer->tops.size();

            info.input_indices.push_back(layer->bottoms[input_count - 2]); // cache_k_in
            info.input_indices.push_back(layer->bottoms[input_count - 1]); // cache_v_in

            info.output_indices.push_back(layer->tops[output_count - 2]);  // cache_k_out, i.e., tops[1]
            info.output_indices.push_back(layer->tops[output_count - 1]);  // cache_v_out, i.e., tops[2]
        }
    }
}
```

### step 2: prefill and decode loop
The inference process is split into two phases: "prefill" for the initial prompt and "decode" for subsequent single-token generation.

- **prefill (`run_decoder_pre`):**
  - input: The entire initial sequence of token IDs
  - the kv cache is empty
  - run the decoder once
  - extract the output logits for the *last* token to predict the next token
  - extract the `out_cache_k` and `out_cache_v` blobs from all mha layers and store them

- **decode (`run_decoder_step`):**
  - input: The single, most recently generated token ID
  - the kv cache blobs from the previous step are fed as input
  - run the decoder
  - extract the output logits to predict the next token
  - extract and store the updated kv cache blobs for the next step

Here is a conceptual C++ implementation:

```cpp
// assume 'decoder_net' is loaded and 'kvcache_info' is populated.

// --- prefill step (processes a sequence of tokens) ---
void run_decoder_pre(const std::vector<int>& tokens, const ncnn::Mat& encoder_states, std::vector<ncnn::Mat>& out_kv_cache)
{
    ncnn::Extractor ex = decoder_net.create_extractor();

    ncnn::Mat input_embeds = prepare_input_embeds(tokens); // your embedding logic
    ex.input("in0", input_embeds); // use your input blob name
    ex.input("encoder_out", encoder_states); // use your encoder output blob name

    out_kv_cache.resize(kvcache_info.output_indices.size());
    for (size_t i = 0; i < kvcache_info.output_indices.size(); i++)
    {
        ex.extract(kvcache_info.output_indices[i], out_kv_cache[i], 1);
    }

    ncnn::Mat all_logits;
    ex.extract("out0", all_logits); // Use your output blob name
    // ... process logits for the last token ...
}

// --- decode step (processes a single token) ---
void run_decoder_step(int token, const ncnn::Mat& encoder_states, const std::vector<ncnn::Mat>& kv_cache, std::vector<ncnn::Mat>& out_kv_cache)
{
    ncnn::Extractor ex = decoder_net.create_extractor();

    ncnn::Mat input_embeds = prepare_input_embeds({token});
    ex.input("in0", input_embeds);
    ex.input("encoder_out", encoder_states);

    // feed the existing cache
    for (size_t i = 0; i < kvcache_info.input_indices.size(); i++)
    {
        ex.input(kvcache_info.input_indices[i], kv_cache[i]);
    }

    // extract the updated cache
    out_kv_cache.resize(kvcache_info.output_indices.size());
    for (size_t i = 0; i < kvcache_info.output_indices.size(); i++)
    {
        ex.extract(kvcache_info.output_indices[i], out_kv_cache[i], 1);
    }

    ncnn::Mat logits;
    ex.extract("out0", logits);
    // ... process logits to get the next token ...
}

// --- main inference loop ---
void generate_sequence()
{
    std::vector<int> initial_tokens = { /* SOT and prompt tokens */ };
    ncnn::Mat encoder_states = run_encoder(); // compute encoder output once

    // 1. prefill stage
    std::vector<ncnn::Mat> kv_cache;
    run_decoder_pre(initial_tokens, encoder_states, kv_cache);
    int next_token = get_next_token_from_prefill_logits();

    // 2. autoregressive decoding loop
    while (next_token != EOT_TOKEN && sequence_length < MAX_LENGTH)
    {
        std::vector<ncnn::Mat> next_kv_cache;
        run_decoder_step(next_token, encoder_states, kv_cache, next_kv_cache);
        kv_cache = next_kv_cache; // update cache for the next iteration

        next_token = get_next_token_from_step_logits();
        // append next_token to your generated sequence
    }
}
```
### avoiding repeated cache allocation

CPU backends may reserve additional capacity even without a dedicated allocator. A long-running session can provide its own allocator to control the cache allocation lifetime and reuse policy:

```cpp
ncnn::UnlockedPoolAllocator kvcache_allocator;
kvcache_allocator.set_size_compare_ratio(0.f);

ncnn::Extractor ex = decoder_net.create_extractor();
ex.set_kvcache_allocator(&kvcache_allocator);
ex.set_kvcache_max_seqlen_hint(max_context_length);
```

Set the same allocator on every extractor belonging to the session. The session owns it, and it must outlive every cache `Mat`. The sequence-length hint controls the first reservation. The cache still grows if necessary. On CPU the hint also works without a dedicated allocator. Without a hint, ncnn uses a moderate initial reservation and geometric growth.

The cache allocator must be a different allocator object from the blob allocator. KV cache currently supports only batch size 1.

Cache input follows a consume-and-replace convention. After passing the cache to an extractor, release the caller's old handle and replace it with the extracted output:

```cpp
ex.input(cache_input_index, cache);
cache.release();
ex.extract(cache_output_index, cache, 1);
```

### branching and partial acceptance

A shallow `Mat` copy shares storage. Two continuations of the same prefix would write the same slots. After pruning candidates, let one surviving branch keep the original pair. Before advancing it, copy each self-attention pair for every additional surviving branch. Read-only MHA cross-attention projections can be shared.

```cpp
ncnn::Mat other_k = ncnn::clone_kvcache(key);
ncnn::Mat other_v = ncnn::clone_kvcache(value);
if (other_k.empty() || other_v.empty())
    return -100;
```

`clone_kvcache` copies the entire CPU allocation including its reserved rows. An ordinary `Mat::clone()` may omit part of the final packed panel. Pass the destination session allocator as the second argument if needed. In Python, the returned `Mat` keeps a reference to that allocator. Keep the allocator alive separately if other handles share the same storage.

For multi-token prediction or speculative decoding on a single CPU branch, save the prefix length before verification. Supply the appropriate attention mask for the proposed tokens. After verification, shorten each updated self-attention pair to the accepted prefix before appending again.

```cpp
// accepted is between zero and the number of proposed tokens
key.h = old_length + accepted;
value.h = old_length + accepted;
```

Keep positions and the next attention mask consistent with this length. The next append overwrites the rejected suffix. Only shorten live cache handles. Increasing the length would expose stale rows. This operation assumes a common prefix and does not implement tree verification or token sampling.

### device caches

For Vulkan, use a session-owned `VkAllocator`, call `set_kvcache_vkallocator()`, and keep cache handles as `VkMat` across extractors. The cache allocator must be different from the blob allocator. Blob, workspace, staging, and cache allocators retain their usual independent lifetimes.

Vulkan only reserves extra capacity and uses the sequence-length hint when a cache allocator is set. Otherwise each append allocates the new length with the blob allocator and copies the prefix.

## 6. backend implementation

### allocation and append

MHA and SDPA grow linear caches in `create_or_grow_kvcache()` and copy only the valid rows. ARM manages packed K locally. x86 does the same for both K and V. Packed caches can grow in place while the allocator matches and the next complete panel fits. When reallocating or switching allocators, each backend copies all occupied panels per head, including the entire last panel even if it is only partly filled. The kernel only consumes valid lanes.

On NEON, a K element at token `j` and dimension `d` occupies offset `(j / 4) * 4 * head_dim + 4 * d + j % 4` within its head. A full append interleaves four rows. A partial append fills only the new lanes in the previous panel and initializes a new tail as needed. V remains in row order. No history is repacked when the next query arrives.

### tiled attention

The ARM kernel groups query rows belonging to one KV head. During prefill, a tile normally holds adjacent tokens. During grouped-query decode, the same tile holds up to four query heads. The query length and the appended KV length may differ. In the reference, ARM and x86 SDPA implementations, a mask can share one row across queries or one channel across heads. A finite offset shared by every key in a row cancels in softmax. A one-dimensional mask of length equal to the key count applies across keys, including when the query and key counts match.

For every key tile the kernel computes scaled scores, adds the mask and updates the running maximum `m`. It rescales the old exponential sum and weighted output by `exp(old_m - m)`, adds the current tile contributions and normalizes once after the last tile. All three running quantities use FP32. FP16 storage yields FP16 output. FP32 and BF16 storage yield FP32 output.

With FP32 arithmetic, each active ARM worker reserves `TILE_M * (head_dim + TILE_N + value_dim)` floats plus allocation alignment. NEON uses one or two rows when a KV head serves that many queries and four rows otherwise. The scalar kernel uses one row. The workspace holds the scaled query, the current score tile and the output accumulator.

On AArch64 with FP16 vector arithmetic, enabling both `use_fp16_storage` and `use_fp16_arithmetic` selects eight-row tiles for queries of at least eight tokens. QK and PV use FP16 multiply-adds in groups of up to 32 terms. Partial sums, mask addition, softmax and the merge across key tiles use FP32. Each tile uses its own maximum before converting the exponentials to FP16. If a QK or PV partial sum overflows, the kernel repeats those query rows with FP32 accumulation. Shorter queries and tails of up to four rows keep FP32 arithmetic. Set `use_fp16_arithmetic` to false to keep FP32 accumulation throughout when dot products are sensitive to rounding.

The eight-row kernel needs `4 * head_dim + 12 * TILE_N + 8 * value_dim` floats per active worker, including the FP16 query and probability buffers. Both paths avoid allocating the full query-by-key score matrix. The INT8 GEMM path remains separate.

On x86, packed prefill and decode consume the same native panels. For a short query block, prefill counts the query rows sharing each KV head before deciding whether to repack V. A broadcast mask needs at most one full query block and one tail block during prefill. For a separate mask per query head, prefill packs one key tile at a time when this saves workspace. Packed decode only packs the current key tile of the mask.

With a linear cache and an existing prefix, queries of up to four rows use the decode kernel directly. With an existing packed prefix on x86-64, AVX and AVX-512 also use decode for two to four rows when the query heads sharing a KV head fill whole vectors. Single-token appends read the source row directly. Chunks shorter than a panel use the tile packers serially per head and can span two panels. Larger appends distribute panels across workers.

ARM and x86 linear caches skip OpenMP for appends of fewer than four tokens or a single KV head. ARM also does this for packed K. Both backends run a single decode task directly. For parallel work, both OpenMP and SimpleOMP use `opt.num_threads`. Tiled attention allocates `min(opt.num_threads, num_tasks)` workspaces. The reference SDPA layer uses one task per query head. When the tasks fit within the thread count, each task uses its own slot. Otherwise, each thread reuses its slot across tasks.

### regression tests

Check cache behavior with `test_sdpa`, `test_sdpa_kvcache`, `test_sdpa_kvcache_session`, `test_sdpa_oom`, `test_multiheadattention_kvcache`, `test_multiheadattention_kvcache_allocator` and `test_multiheadattention_block_quant`. Compare attention outputs with independent reference histories across growth, partial acceptance and interleaved branches.
