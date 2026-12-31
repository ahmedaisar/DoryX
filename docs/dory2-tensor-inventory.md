# Dory2 physical tensor inventory

The inventory is derived from the reference loader at:

- Repository: `shan18/llama.cpp`
- Branch: `nemotron-academia`
- Pinned commit: `98738892f86939ae07284cf42bee617f5e3fa748`
- Loader: `src/models/dory2.cpp`
- GGUF tensor names: `src/llama-arch.cpp`
- HF-to-GGUF source mapping: `gguf-py/gguf/tensor_mapping.py`

## Physical layer classes

The converter writes one 52-character `dory2.layer_pattern`:

- `M`: GDP / linear-attention physical block.
- `*`: full-attention physical block.
- `-`: MLP physical block.

The loader uses physical indices in tensor names (`blk.0.*` through `blk.51.*`). Recurrent loops reuse the same physical weights; the GGUF must not duplicate weights for each virtual loop visit.

## Released Dory2.0-4B shape profile

The published checkpoint config specifies hidden size 3,072; vocabulary 131,072; 24 attention heads; 8 KV heads; attention head width 128; FFN width 12,288; GDP value width 96 × 32 = 3,072; GDP key width 8 × 64 = 512; three Householder steps; and convolution width 4. The runtime reads these values from GGUF metadata rather than hardcoding them. See the [published checkpoint config](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/blob/main/config.json).

## Required tensor groups

- Global: token embedding, output norm, loop-conditioning up/down, entry gamma/beta, exit gate, state update, entry norm and state alpha.
- Conditional global: loop input-mix weights/bias only when `dory2.loop_input_mixing=true`.
- Every physical block: attention norm.
- Every recurrent and output physical block: loop gamma/beta/gate; adapter gate/up/down when adapter rank is non-zero.
- `M` blocks: separate attention Q/K/V/gate, SSM alpha/beta/A/DT bias, convolution, norm and output projection.
- `*` blocks: separate attention Q/K/V and attention output projection.
- `-` blocks: FFN up and down projections.
- `output.weight` is optional; the reference loader ties it to token embeddings when absent.

The manifest checks required names and exact GGML dimensions using the loader's create_tensor shape contract. It derives vocabulary size from tokenizer.ggml.tokens and dimensions from the Dory2 architecture metadata. It still does not validate quantization types, quantization scale tensors, tensor byte ranges, or tensor-to-layer semantic equivalence; those need a real reference GGUF and a separate quantization/storage pass.

## Run the check

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure

# Generic metadata and tensor dump
./build/doryx-gguf-inspect /path/to/model.gguf

# Validate Dory2 metadata, required tensor names and exact dimensions
./build/doryx-gguf-inspect --dory2 /path/to/model.gguf
```

The Dory2 mode exits non-zero if metadata is invalid, a required tensor is absent, or any tensor dimensions differ from the loader's expected GGML shape. Missing optional tensors are reported but do not fail validation.
