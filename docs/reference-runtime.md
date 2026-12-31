# Reference runtime baseline

## Purpose

DoryX must reproduce a known-correct Dory2 execution path before introducing custom kernels. This document records the currently published reference implementation and the limits of what it establishes.

## Pinned reference

- Repository: [shan18/llama.cpp](https://github.com/shan18/llama.cpp)
- Branch: `nemotron-academia`
- Pin: `c7a2009584dce855eb7dece379010e89f1ceb521`
- Upstream integration: [ggml-org/llama.cpp PR #32766](https://github.com/ggml-org/llama.cpp/pull/32766)
- Prerequisite: [ggml-org/llama.cpp PR #32765](https://github.com/ggml-org/llama.cpp/pull/32765), rectangular GDN support

NVIDIA's Dory2.0 GGUF model card explicitly recommends the fork and pinned revision until Dory2 support is included in a llama.cpp release. Treat this pin as the reproducibility baseline, not as an endorsement of an unmerged upstream change.

## What the reference integration provides

The Dory2 integration describes:
- Hugging Face-to-GGUF conversion and the `Dory2` model architecture.
- Shared recurrent weights and loop conditioning.
- `per_loop` and `last_loop` attention KV cache modes.
- Mapping virtual execution layers to physical weights for offload and placement.

The prerequisite rectangular GDN change is material: Dory2 GDP uses unequal key/value state dimensions (the PR description identifies `S_k=64` and `S_v=32`). DoryX must not model GDP as a square-state GDN operation.

## Model metadata and operator mapping recovered from the pinned source

The pinned converter and loader expose the following model-specific GGUF metadata. These are verified names from `conversion/dory2.py` and `src/models/dory2.cpp`, not guessed from the public layer-count summary:

- Input, recurrent, and output layer counts; configured recurrent loop count.
- Physical layer pattern, with `M` = GDP/linear-attention, `*` = full attention, and `-` = MLP.
- Recurrent KV-cache mode (`per_loop` or `last_loop`).
- Loop-conditioning hidden size, maximum loops, adapter rank, and input-mixing flag.
- Convolution kernel, inner size, state size, timestep rank, group count, and Householder count.

The converter also enforces `relu2` activation and separate Q/K/V projections (QKV fusion is rejected). It transforms `A_log` as `-exp(A_log)`, maps `dt_bias` to the SSM timestep bias, and squeezes the singleton convolution weight dimension. These transformations must be preserved by any DoryX GGUF adapter.

The model loader expands the physical recurrent block once per configured loop into virtual execution layers while sharing physical weights. For recurrent attention, `last_loop` maps attention KV cache entries back to the physical layer; GDP and convolution recurrent state remain per virtual execution layer. Do not generalise this cache sharing to GDP state.

The graph builds a conditioning embedding from loop progress and loop budget. Each recurrent pass receives the prior state plus the saved input-block output; the updated state is blended using a learned state-update gate and loop exit gate. GDP combines projected Q/K/V and gate tensors with convolution state and a rectangular recurrent state. The implementation uses a ReLU-squared MLP path.

## Reproduction protocol

1. Clone the pinned repository revision, not a moving branch head.
2. Build the CPU reference first; record compiler, CMake version, and flags.
3. Load the official NVIDIA BF16 GGUF before introducing quantized variants.
4. Record the exact GGUF revision and SHA-256.
5. Capture model metadata, tensor names, tensor shapes, tensor types, and layer indices from the actual file.
6. Run fixed prompts at loop counts 1–4 and record token IDs, logits where available, prefill/decode rates, and peak memory.
7. Compare DoryX operator outputs against this reference before enabling any accelerated path.

Do not copy tensor names, tensor dimensions, layer ordering, or cache layout into DoryX based only on aggregate architecture counts. Extract them from the pinned converter/model implementation and the actual GGUF.

## Intel Xe-LPG implications

The upstream Dory2 change is not evidence that Xe-LPG is supported. The Dory2 integration PR is still separate from the mainline release path, and its rectangular GDN prerequisite is a distinct backend change. DoryX must independently validate:
- Level Zero device discovery on the target Intel iGPU.
- Support for each required operation and tensor layout.
- Numerical parity for rectangular GDP state updates.
- Memory residency and transfers across shared system memory.
- Long-context behaviour at 16K, 32K, 64K, and 128K.

No CPU fallback may be reported as GPU execution. If a required operation is unsupported on the selected GPU backend, fail explicitly or require the user to opt into the reference backend.

## Source links

- [NVIDIA Dory2.0 GGUF model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF)
- [Dory2.0 integration PR #32766](https://github.com/ggml-org/llama.cpp/pull/32766)
- [Rectangular GDN prerequisite PR #32765](https://github.com/ggml-org/llama.cpp/pull/32765)
- [Pinned reference commit](https://github.com/shan18/llama.cpp/commit/c7a2009584dce855eb7dece379010e89f1ceb521)
