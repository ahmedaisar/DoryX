# Roadmap

## M0 — Repository and feasibility foundation
- [x] Establish project scope and architecture boundaries.
- [x] Add a C++ build and test harness.
- [x] Record Dory2 metadata, physical tensor inventory, dimensions and pinned reference revision.
- [x] Validate the real Q4_K_M checkpoint structure and sampled tensor decoding.
- [ ] Establish a complete reproducible CPU token-generation baseline.

## M1 — Dory operator inventory and correctness
- [x] Map required tensors and expected shapes from the pinned Dory2 loader.
- [x] Implement GGUF storage validation, row reads, dequantization and batched matrix operations.
- [x] Implement reference transformer primitives and the rectangular multi-head GDP recurrence core.
- [ ] Complete model-specific projection, convolution-state and attention-cache orchestration.
- [ ] Compare complete Dory2 forward outputs and recurrent states against the pinned reference.

## M2 — Intel Xe-LPG backend feasibility
- [x] Add optional oneAPI DPC++ / SYCL Level Zero build support.
- [x] Add Intel GPU discovery and an explicit allocation/compute smoke test.
- [ ] Run the smoke test on the target Meteor Lake Xe-LPG device.
- [x] Implement SYCL F32/F16/BF16/Q4_K/Q6_K matrix multiplication (hardware parity validation pending).
- [ ] Implement optimized full-attention kernels.
- [x] Add correctness-first SYCL GQA attention for causal prefill and cached decode (GPU parity smoke pending hardware).
- [ ] Enforce GPU-only execution for supported inference operations; never silently fall back to CPU.

## M3 — Dory2 execution
- [ ] Complete the model graph: input/output blocks, full attention, loop conditioning and recurrent scheduling.
- [ ] Add one-, two-, and four-loop execution.
- [ ] Validate token logits and intermediate states against the reference.
- [ ] Implement end-to-end token generation.

## M4 — Long context
- [ ] Measure 16K / 32K / 64K / 128K memory use.
- [ ] Add cache quantisation and reuse experiments.
- [ ] Validate long-prefill correctness and stable decode.
- [ ] Set a documented 128K acceptance threshold based on 32GB UMA constraints.

## M5 — Agent runtime
- [ ] Streaming generation.
- [ ] Tool-call support.
- [ ] OpenAI-compatible API.
- [ ] Repository-level SWE evaluation.

## Acceptance gates

No milestone is marked complete based solely on compilation. Each requires reproducible commands, test results, and hardware/software metadata. Performance claims must identify the exact model file, quantisation, loop count, context, backend, and device.
