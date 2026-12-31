# Roadmap

## M0 — Repository and feasibility foundation
- [x] Establish project scope and architecture boundaries.
- [x] Add a minimal C++ build and test harness.
- [ ] Record exact Dory model metadata, tensor inventory, and reference implementation revision.
- [ ] Build a reproducible baseline on a supported reference backend.

## M1 — Dory operator inventory and correctness
- [ ] Map every tensor and operator from the model artefacts.
- [ ] Document recurrent-state and attention-cache semantics.
- [ ] Implement operator-level reference tests.
- [ ] Validate one-loop execution before multi-loop scheduling.

## M2 — Intel Xe-LPG backend feasibility
- [ ] Detect Intel GPU through SYCL/Level Zero.
- [ ] Run a minimal device allocation and compute smoke test.
- [ ] Establish quantised matmul and attention kernel coverage.
- [ ] Fail clearly when an operation is unsupported; no silent CPU fallback.

## M3 — Dory execution
- [ ] Implement the validated Dory graph.
- [ ] Add one-, two-, and four-loop execution.
- [ ] Compare output and intermediate state against the reference.

## M4 — Long context
- [ ] Measure 16K / 32K / 64K / 128K memory use.
- [ ] Add cache quantisation and reuse experiments.
- [ ] Validate long-prefill correctness and stable decode.
- [ ] Set a documented 128K acceptance threshold.

## M5 — Agent runtime
- [ ] Streaming generation.
- [ ] Tool-call support.
- [ ] OpenAI-compatible API.
- [ ] Repository-level SWE evaluation.

## Acceptance gates

No milestone is marked complete based solely on compilation. Each requires reproducible commands, test results, and hardware/software metadata. Performance claims must identify the exact model file, quantisation, loop count, context, backend, and device.
