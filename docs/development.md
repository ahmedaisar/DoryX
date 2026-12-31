# Development

## Requirements

- CMake 3.20+
- C++20 compiler (GCC 12+, Clang 16+, or compatible MSVC)
- CTest

The initial scaffold intentionally has no third-party runtime dependencies.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

## Current status

The executable is a project/CLI scaffold only. It does not load GGUF, execute Dory, discover an Intel GPU, or run inference. SYCL and Level Zero will be introduced behind an optional backend build once the operator inventory and target toolchain are verified.

## Benchmark record template

For each run, record:
- Commit SHA and build configuration
- Model repository, exact file, revision, and SHA-256
- Reference/runtime revision
- GPU model, driver, SYCL/Level Zero versions
- Quantisation, loop count, context length, KV format
- Prompt tokens, generated tokens, prefill tok/s, decode tok/s
- Peak host and device/shared-memory use
- Correctness result and unsupported operations
