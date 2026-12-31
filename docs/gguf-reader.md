# GGUF metadata reader

DoryX includes a bounded, metadata-only GGUF reader and the `doryx-gguf-inspect` utility.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

## Inspect a model

```bash
./build/doryx-gguf-inspect /path/to/model.gguf
```

The inspector prints file version, alignment, tensor-data offset, metadata values (arrays as type/count summaries), and each tensor's name, dimensions, type code, and relative data offset. It does not load or decode tensor payloads.

## Supported format subset

- GGUF versions 2 and 3, little-endian.
- Scalar metadata values and strings.
- Homogeneous arrays; fixed-width arrays and string arrays are skipped safely and represented as summaries.
- Tensor descriptors with zero to four dimensions (matching GGML's scalar-tensor representation).
- Explicit bounds checks for header fields, strings, arrays, tensor descriptors, and tensor offsets; rejects duplicate names and unaligned offsets.
- Configured limits on metadata/tensor counts and string lengths to avoid unbounded allocation.

The reader deliberately does not interpret GGML tensor type codes or calculate quantized tensor byte sizes yet. It also does not support big-endian GGUF, nested arrays, or tensor data loading. Unsupported/corrupt input fails with an error rather than silently guessing.

## Dory2 integration boundary

The reader is generic. A separate Dory2 adapter must map the actual `dory2.*` metadata keys into `Dory2Metadata`, validate them with `validate_dory2_metadata`, then cross-check the parsed tensor inventory against the pinned reference model implementation. No layer order, tensor shape, or weight layout is inferred by this reader.
