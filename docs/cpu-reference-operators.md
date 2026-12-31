# CPU reference operators

DoryX provides correctness-first CPU reference primitives:

- `rms_norm(input, weight, epsilon)`: RMS normalization with a double-precision
  sum-of-squares accumulator.
- `residual_add(left, right)`: element-wise residual addition.
- `gguf_embedding_lookup(path, file, tensor, token_id)`: reads and dequantizes
  one vocabulary row from a rank-2 GGUF embedding tensor.
- `gguf_matvec(path, file, tensor, input, bias)`: rank-2 GGUF matrix-vector
  multiplication, reading output rows in bounded batches of 32.
- `gguf_matmul(path, file, tensor, input, sequence, bias)`: multi-token GGUF
  matrix multiplication with token-major input/output and bounded row batches.
- `relu2(input)`: squared ReLU activation.
- `softmax(input)`: max-subtracted, numerically stable vector softmax.
- `sigmoid(input)` and `softplus(input)`: stable scalar activations.
- `l2_normalize_rows(input, rows, width, epsilon)`: row-wise L2 normalization for Q/K vectors.
- `apply_rope(input, position, theta, interleaved)`: rotary position embedding
  for one head, supporting split-half and adjacent/interleaved pairing.
- `gqa_attention(query, keys, values, query_heads, kv_heads, head_dim, scale)`:
  single-token grouped-query attention over a supplied KV sequence. Tensor
  layouts are query [query_heads, head_dim] and keys/values
  [sequence, kv_heads, head_dim].
- `causal_conv1d(input, kernel, history, sequence, channels, kernel_size)`:
  depthwise causal cross-correlation with explicit rolling history. Kernel layout
  is [channels, kernel_size]; history is [kernel_size - 1, channels].
- `gguf_causal_conv1d(...)`: loads the convolution kernel from a GGUF tensor
  laid out as [kernel_size, channels] and executes the same rolling-history path.
- `silu(input)`: numerically stable SiLU activation.
- `dory2_gdp_core(convolved, z, alpha, a, beta_logits, initial_state, norm_weight, ...)`:
  composes Dory2's post-convolution, post-SiLU GDP path: split V/K/Q channels, normalize
  Q/K, construct the softplus decay and sigmoid beta gates, execute the
  multi-substep multi-head recurrence, apply the SiLU output gate, and perform
  grouped RMSNorm. Returns token outputs and updated recurrent state, converting
  the recurrent cache between GGML's [heads, value_dim, key_dim] storage and
  the row-major reference recurrence layout.
- `gated_delta_net(query, key, value, gate, beta, initial_state, sequence, key_dim, value_dim)`:
  rectangular single-head GDN recurrence. Supports scalar gates [sequence] and
  per-key gates [sequence, key_dim], with state [key_dim, value_dim]. Returns
  per-token outputs and final recurrent state. The multi-head wrapper supports
  Dory2-style 8 key/query heads broadcast across 96 value heads. The
  `gated_delta_product` wrapper repeats each token query across its product
  substeps and retains the final substep output, matching Dory2's graph slicing.
  The recurrence follows the pinned llama.cpp ordering: decay state, compute beta-scaled prediction residual,
  update state with the key outer product, then read output from updated state.

The attention primitive handles grouped-query head mapping and stable softmax.
It is a reference building block, not yet a complete Dory2 full-attention block:
model-specific RoPE settings, masks, cache layout and graph wiring must still
be validated against the pinned Dory2 implementation.

These operators do not yet implement Dory2's complete multi-head GDP block,
Householder projections, loop conditioning,
tokenization, sampling or end-to-end inference. No GPU execution or CPU/GPU
fallback policy is implied.
