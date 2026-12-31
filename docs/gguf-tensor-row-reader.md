# GGUF tensor row access

`read_gguf_tensor_row` reads one contiguous row of tensor payload bytes from a GGUF file without loading the full tensor.

- Dimension 0 is the row width; dimensions 1..N are flattened into the row index.
- Row byte size is calculated from the pinned GGML type-layout table.
- The reader checks tensor existence, dimensions, row index, integer overflow, file bounds, seek limits, and short reads.
- Unsupported GGML types fail explicitly through `ggml_row_size`; no guessed layout is used.

This API returns **encoded storage bytes**, not floating-point values. It does not dequantize, interpret block scales, or execute an operator. Those are separate correctness milestones and must be tested against the pinned llama.cpp reference before inference is attempted.
