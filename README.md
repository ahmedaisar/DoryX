# DoryX

A Dory 2.0-focused inference runtime research project, initially targeting Intel Xe-LPG integrated graphics and long-context software-engineering workloads.

## Project status

Early research and feasibility stage. No claim of working Dory inference, Xe-LPG acceleration, or 128K-context support is made until validated by reproducible tests.

## Initial objectives

- Establish a minimal, testable C++ runtime foundation.
- Reproduce Dory 2.0 model execution and loop semantics against a known-good reference.
- Investigate Intel SYCL / Level Zero execution on Meteor Lake Xe-LPG.
- Measure memory requirements and performance at 16K, 32K, 64K, and 128K context.
- Provide an OpenAI-compatible local API once core inference is validated.

## Development principles

- GPU-first execution with explicit capability reporting; never silently fall back to CPU.
- Separate model semantics, execution scheduling, backend kernels, and memory management.
- Preserve a reference path for correctness comparisons.
- Treat performance estimates as hypotheses until benchmarked on target hardware.

## Inspect a GGUF file

The current development build includes a metadata-only inspector:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --parallel
./build/doryx-gguf-inspect /path/to/model.gguf
# Dory2 metadata + required tensor-name and shape validation
./build/doryx-gguf-inspect --dory2 /path/to/dory2.gguf
```

It reports GGUF metadata and tensor descriptors without loading tensor payloads. The reader currently accepts little-endian GGUF v2/v3 and rejects malformed or unsupported files. See [GGUF reader limitations](docs/gguf-reader.md) before using it on production model files.

## Documentation

See [Architecture](docs/architecture.md), [Roadmap](docs/roadmap.md), [Development](docs/development.md), [Dory2 model facts](docs/dory2-model.md), [Reference runtime](docs/reference-runtime.md), and [GGUF reader](docs/gguf-reader.md), [Dory2 tensor inventory](docs/dory2-tensor-inventory.md).
