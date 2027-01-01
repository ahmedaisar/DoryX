# Development

## Requirements

CPU/reference build:
- CMake 3.20+
- C++20 compiler (GCC 12+, Clang 16+, or compatible MSVC)
- CTest

Optional Intel GPU build:
- Intel oneAPI DPC++ compiler (`icpx`, CMake compiler ID `IntelLLVM`)
- Intel GPU driver with Level Zero runtime support
- SYCL runtime shipped with oneAPI

## CPU reference build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/doryx --list-backends
```

The CPU implementation is a correctness/reference path. It is not the target
accelerated runtime and must not be selected as a silent substitute for GPU work.

## Optional SYCL Level Zero build

On a oneAPI environment:

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build-sycl \
  -DCMAKE_CXX_COMPILER=icpx \
  -DCMAKE_BUILD_TYPE=Release \
  -DDORYX_ENABLE_SYCL=ON
cmake --build build-sycl --parallel
./build-sycl/doryx --list-backends
./build-sycl/doryx --gpu-smoke
```

`--gpu-smoke` explicitly selects an Intel GPU exposed through SYCL Level Zero,
allocates a small buffer, executes a kernel, then compares the multi-substep GDP recurrence and F32/Q4_K/Q6_K matrix
multiplication against the CPU reference.
It does not fall back to CPU.

`--require-gpu` is the strict execution guard. It fails if the Level Zero
smoke test fails, and currently exits with code 3 even when the device smoke
passes because DoryX inference kernels are not implemented yet. This prevents
a future runtime from silently running unsupported work on CPU.

The SYCL backend is experimental and optional. The default GCC/Clang CI build
does not require oneAPI or an Intel GPU.

## Current implementation status

- GGUF parsing, storage validation, tensor row reads and supported quantized decoders.
- Dory2 checkpoint inventory/shape validation and sampled real-checkpoint decoding.
- CPU reference tensor operations, transformer primitives and Dory2 GDP core.
- Optional Intel SYCL Level Zero GDP recurrence, F32/F16/BF16/Q4_K/Q6_K matrix multiplication, and grouped-query attention with CPU-parity smoke tests (hardware validation still pending).
- No complete Dory2 model forward pass, tokenizer/sampler, SYCL inference kernels,
  or end-to-end GPU token generation yet.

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
