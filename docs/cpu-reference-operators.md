# CPU reference operators

DoryX provides correctness-first CPU reference primitives:

- `rms_norm(input, weight, epsilon)`: RMS normalization with a double-precision
  sum-of-squares accumulator.
- `residual_add(left, right)`: element-wise residual addition.
- `gguf_embedding_lookup(path, file, tensor, token_id)`: reads and dequantizes
  one vocabulary row from a rank-2 GGUF embedding tensor.
- `gguf_matvec(path, file, tensor, input, bias)`: rank-2 GGUF matrix-vector
  multiplication, reading output rows in bounded batches of 32.
- `relu2(input)`: squared ReLU activation.
- `softmax(input)`: max-subtracted, numerically stable vector softmax.
- `apply_rope(input, position, theta, interleaved)`: rotary position embedding
  for one head, supporting split-half and adjacent/interleaved pairing.
- `gqa_attention(query, keys, values, query_heads, kv_heads, head_dim, scale)`:
  single-token grouped-query attention over a supplied KV sequence. Tensor
  layouts are query [query_heads, head_dim] and keys/values
  [sequence, kv_heads, head_dim].

The attention primitive handles grouped-query head mapping and stable softmax.
It is a reference building block, not yet a complete Dory2 full-attention block:
model-specific RoPE settings, masks, cache layout and graph wiring must still
be validated against the pinned Dory2 implementation.

These operators do not implement GDP recurrence, convolution, loop conditioning,
tokenization, sampling or end-to-end inference. No GPU execution or CPU/GPU
fallback policy is implied.
