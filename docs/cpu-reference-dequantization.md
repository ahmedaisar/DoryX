# CPU reference dequantization

The first CPU decoding layer converts selected GGML row encodings to float32:

- F32, F16 and BF16 scalar formats.
- Q4_0 and Q4_1 affine/symmetric 4-bit blocks.
- Q5_0 and Q5_1 5-bit blocks.
- Q8_0 8-bit blocks.

Unsupported quantization formats throw an explicit error. The implementation does not silently approximate or reinterpret an unknown block layout. The Dory2 Q4_K_M checkpoint also uses K-quant formats; Q4_K/Q5_K/Q6_K and IQ formats are not yet supported, so this is not yet sufficient to run that checkpoint end-to-end.

The function returns one decoded row only. It is a data-format primitive, not a matrix multiplication or Dory2 operator implementation. Numerical parity against the pinned llama.cpp implementation remains a required next validation step.
