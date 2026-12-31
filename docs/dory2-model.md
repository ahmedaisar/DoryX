# Dory2.0 model facts and implementation notes

This document records architecture facts published by NVIDIA. It is a model-level inventory, not a complete executable graph specification.

## Verified configuration

| Property | Value |
|---|---:|
| Parameters | 4B |
| Unique layers | 52 |
| Input block | 14 layers |
| Shared recurrent block | 24 layers |
| Output block | 14 layers |
| GDP layers | 23 |
| Full-attention layers | 6 |
| MLP layers | 23 |
| Attention layers in recurrent block | 3 |
| Supported loop count | 1–4 |
| Published maximum context | 262,144 tokens |

Effective layer visits per token are `14 + 24 * loops + 14`: 52 at one loop and 124 at four loops. The recurrent block reuses its weights across loops.

## Loop semantics

For loop `i`, the saved input-block representation is added to the prior recurrent state before the shared block executes. Dory2.0 then applies an adaptive-delta update to the prior state using the recurrent block output. Loop conditioning encodes both progress through the requested loop budget and the requested budget itself. These operations are part of model semantics and must not be approximated away during kernel optimisation.

## Cache implications

GDP layers use fixed-size recurrent state. Attention layers retain context-dependent KV state. NVIDIA documents a last-loop KV-cache option: recurrent attention loops share one cache, with each loop overwriting the current token's K/V values. This keeps attention-cache memory at the one-loop size across loop counts, with a small quality trade-off reported by NVIDIA. DoryX must implement and validate this mode against the reference before making it the default.

## GGUF metadata validation contract

The pinned reference converter writes the physical layer counts, loop count, layer pattern, cache mode, loop-conditioning parameters, and recurrent/GDP dimensions into GGUF metadata. Its loader maps the layer pattern as:

- `M`: GDP / linear-attention layer
- `*`: full-attention layer
- `-`: MLP layer

The DoryX `Dory2Metadata` contract validates the physical layer total and pattern counts, the three recurrent attention layers, loop bounds, cache mode, conditioning dimensions, recurrent dimensions, `relu2` activation, and separate Q/K/V projections. It must run before allocating model weights or runtime state.

This is a validation boundary only. DoryX does not yet parse GGUF files, load tensors, or execute any Dory operators. The metadata structure must be populated by a future loader from the actual GGUF metadata keys; it must not be populated from hard-coded assumptions.

## Implementation constraints

- Treat 256K as the model's published maximum, not a guarantee that a particular device can allocate it.
- 128K is DoryX's initial target acceptance context for the user's 32GB Xe-LPG system.
- Validate the GGUF metadata and tensor inventory at load time; this manifest is not a substitute for parsing the model file.
- Do not assume the exact ordering of layer types from aggregate counts.
- Do not implement the graph from this summary alone. Reproduce the reference implementation's operator ordering, tensor shapes, cache semantics, and loop update.

## Sources

- NVIDIA, [Dory2.0 4B: A Looped Language Model That Teaches Itself](https://research.nvidia.com/labs/nemotron/dory2.0/)
- NVIDIA, [Dory2.0 GGUF model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF)
