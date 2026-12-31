# CPU reference dequantization

The first CPU decoding layer converts selected GGML row encodings to float32:

- F32, F16 and BF16 scalar formats.
- Q4_0 and Q4_1 affine/symmetric 4-bit blocks.
- Q5_0 and Q5_1 5-bit blocks.
- Q8_0 8-bit blocks.
- Q4_K, Q5_K and Q6_K 256-element K-quant super-blocks.

Unsupported quantization formats throw an explicit error. The implementation does not silently approximate or reinterpret an unknown block layout. The selected Dory2 Q4_K_M checkpoint's core K-quant weight formats (Q4_K, Q5_K and Q6_K) are now supported. Other formats such as IQ variants remain unsupported and fail explicitly.

The function returns one decoded row only. It is a data-format primitive, not a matrix multiplication or Dory2 operator implementation. Known-value fixtures cover the new K-quant block layouts. A sampled numerical parity comparison against the pinned llama.cpp implementation and real-checkpoint row decoding remain required before operator execution.
