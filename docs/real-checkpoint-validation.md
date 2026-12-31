# Real Dory2 checkpoint validation

DoryX includes a reproducible integration check against the AI Laboratories
Dory2.0-4B Q4_K_M GGUF. The checkpoint is approximately 2.69 GB and is not
committed to this repository.

Run from the repository root:

```bash
bash scripts/validate-dory2-checkpoint.sh
```

The script downloads the checkpoint only when it is absent, verifies its
published SHA-256 before parsing, builds DoryX, runs CTest, and invokes
`doryx-gguf-inspect --dory2`. A successful run requires metadata validation,
complete required tensor inventory, exact expected tensor shapes, and supported
tensor storage ranges to pass.

Optional arguments override the model and report paths:

```bash
bash scripts/validate-dory2-checkpoint.sh /path/to/model.gguf /tmp/dory2-report.txt
```

The model is distributed under OpenMDW License Agreement 1.1. Review the
upstream model repository's LICENSE and NOTICE before redistribution.


## Sampled numerical decoding

The real-checkpoint script also runs `doryx-gguf-inspect --dory2 --decode-samples`.
For every tensor whose GGML type has a DoryX CPU decoder, it reads and decodes the
first and last logical row (one row when the tensor has only one row). This keeps
the validation bounded while touching every supported tensor descriptor and
checking representative data from both ends of each tensor.

The report includes decoded tensor/row/value counts and the aggregate finite value
range. Any NaN or infinity is a hard failure. Any tensor using a GGML type without
a DoryX decoder is reported by type and causes sampled validation to fail; no
approximation or CPU/GPU fallback is implied.

This is a sampled decoder-integrity check, not exhaustive validation of every
weight value and not a numerical inference/parity test against a full model.


## Real quantized matvec smoke test

The checkpoint workflow also runs `--matvec-smoke` against one Q4_K matrix
(`blk.0.attn_gate.weight`) and one Q6_K matrix (`blk.0.attn_v.weight`). It
generates a deterministic finite input vector, executes the CPU reference GGUF
matvec over all output rows, and checks that every result is finite. This exercises
the batched row reader, dequantizer and matrix-vector accumulation together on
actual quantized weights.

This remains a kernel smoke test, not a layer-by-layer comparison with upstream
llama.cpp and not end-to-end token generation.
