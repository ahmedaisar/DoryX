# Dory2 GGUF metadata adapter

`read_dory2_metadata(const GgufFile&)` maps the Dory2 metadata emitted by the pinned llama.cpp converter into the runtime's typed `Dory2Metadata` structure.

## Required keys

| GGUF key | Runtime field |
|---|---|
| `general.architecture` | Must equal `dory2` |
| `dory2.input_layer_count` | Input physical layer count |
| `dory2.recurrent_layer_count` | Shared recurrent layer count |
| `dory2.output_layer_count` | Output physical layer count |
| `dory2.num_loops` | Configured recurrent loop count |
| `dory2.loop_conditioning.max_loops` | Maximum conditioned loop count |
| `dory2.embedding_length` | Hidden size |
| `dory2.loop_conditioning.hidden_size` | Loop-conditioning hidden size |
| `dory2.loop_adapter_rank` | Adapter rank |
| `dory2.loop_input_mixing` | Input-mixing flag |
| `dory2.ssm.conv_kernel` | GDP convolution kernel |
| `dory2.ssm.inner_size` | GDP inner size |
| `dory2.ssm.state_size` | GDP key-state dimension |
| `dory2.ssm.time_step_rank` | GDP timestep/value-head rank |
| `dory2.ssm.group_count` | GDP key-head group count |
| `dory2.ssm.householder_count` | GDP Householder count |
| `dory2.layer_pattern` | Physical layer pattern |
| `dory2.recurrent_kv_cache_mode` | `per_loop` or `last_loop` |

The key names are taken from the pinned reference's `llama-arch.cpp` and `gguf-py/gguf/constants.py`. Integer fields accept unsigned values and non-negative signed values; string and boolean fields require their corresponding GGUF types.

## Fixed converter invariants

The reference converter rejects models whose activation is not `relu2` and rejects fused QKV conversion before writing Dory2 GGUF. The adapter therefore records those two invariants as satisfied after confirming `general.architecture=dory2`.

This is not a substitute for tensor-level verification. The next model-inventory step must verify that the tensor names and shapes actually match the separate Q/K/V and GDP layouts expected by the pinned loader.

## Validation sequence

1. Parse GGUF with `GgufReader`.
2. Map Dory2 metadata with `read_dory2_metadata`.
3. Validate the resulting structure with `validate_dory2_metadata`.
4. Only then proceed to tensor inventory and model allocation.

Missing keys, wrong metadata types, wrong architecture, and unknown cache modes throw explicit errors.
