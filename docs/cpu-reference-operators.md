# CPU reference operators

DoryX currently provides four foundational CPU reference operators:

- `rms_norm(input, weight, epsilon)`: RMS normalization with a double-precision
  sum-of-squares accumulator and explicit validation of dimensions, epsilon and
  finite inputs/weights.
- `residual_add(left, right)`: element-wise residual addition with matching-width,
  finite-value and overflow checks.
- `gguf_embedding_lookup(path, file, tensor, token_id)`: reads and dequantizes
  one vocabulary row from a rank-2 GGUF embedding tensor laid out as
  [embedding width, vocabulary size]. Token IDs are bounds-checked.
- `gguf_matvec(path, file, tensor, input, bias)`: rank-2 GGUF matrix-vector
  multiplication. GGUF dimensions are interpreted as [input width, output width];
  output rows are read in bounded batches of 32 through the tensor-row range reader,
  dequantized by the existing CPU reference decoder, and accumulated in double precision.

These are correctness-first reference implementations. The matvec currently
uses bounded row batches and scalar accumulation; it is not performance-optimized.
They do not yet implement Dory2 attention, GDP recurrence, convolution, MLP
activation, loop conditioning, tokenization, sampling, or inference orchestration.
No GPU execution or CPU/GPU fallback policy is implied.
