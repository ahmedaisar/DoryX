# CPU reference operators

DoryX currently provides two foundational CPU reference operators:

- `rms_norm(input, weight, epsilon)`: RMS normalization with a double-precision
  sum-of-squares accumulator and explicit validation of dimensions, epsilon and
  finite inputs/weights.
- `gguf_matvec(path, file, tensor, input, bias)`: rank-2 GGUF matrix-vector
  multiplication. GGUF dimensions are interpreted as [input width, output width];
  output rows are read in bounded batches of 32 through the tensor-row range reader,
  dequantized by the existing CPU reference decoder, and accumulated in double precision.

These are correctness-first reference implementations. The matvec currently
opens/reads each tensor row independently and is not performance-optimized.
They do not yet implement Dory2 attention, GDP recurrence, convolution, MLP
activation, loop conditioning, tokenization, sampling, or inference orchestration.
No GPU execution or CPU/GPU fallback policy is implied.
