# GGUF tensor storage validation

DoryX validates tensor storage using the GGML type traits from the pinned reference
`shan18/llama.cpp@98738892f86939ae07284cf42bee617f5e3fa748`.

For each supported tensor type, row storage is calculated as:

`row_bytes = (ne[0] / block_elements) * block_bytes`

The total tensor size is `row_bytes * ne[1] * ne[2] * ne[3]`, with overflow
and row-block compatibility checks. The validator checks aligned relative offsets,
file bounds, and overlap between known tensor ranges.

Unknown types are warnings, not hard failures. Their byte sizes cannot safely be
be inferred from a different GGML revision, so their ranges are excluded from
overlap and bounds validation. A warning therefore means the file is not fully
storage-validated.

The type table includes scalar types, common K-quants and IQ-quants, TQ/PTQ,
MXFP4, NVFP4, Q1/Q2, and F8_E4M3. Block sizes are derived from the pinned
`ggml-common.h` structures and `ggml_get_type_traits()`.

This validates the descriptor-level storage layout only. It does not validate
quantized values, scales, numerical correctness, or runtime kernel support.
