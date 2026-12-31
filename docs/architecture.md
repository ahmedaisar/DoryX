# Architecture

## Scope

DoryX is a research runtime for NVIDIA Nemotron Labs Dory 2.0, initially targeting Intel Meteor Lake Xe-LPG integrated graphics. The first milestone is a correct and measurable execution path, not a production inference server.

## Layering

1. **Model adapter** — parses model metadata and tensor names, validates the supported Dory configuration, and exposes an explicit model manifest.
2. **Execution graph** — represents the model's actual operators and dependencies. Derive this from published model configuration and verify it against a trusted implementation; do not infer operator semantics from layer counts alone.
3. **Scheduler** — handles prefill, decode, recurrent-state lifetime, loop count, and sequence scheduling.
4. **Kernel backend** — backend-neutral operator contracts with a SYCL/Level Zero implementation for Xe-LPG. Unsupported operations must return an explicit error.
5. **Memory manager** — owns weights, scratch buffers, recurrent state, and attention cache; tracks host/device placement and peak allocations.
6. **Runtime/API** — local CLI first, then streaming generation and an OpenAI-compatible HTTP interface after inference works.

## Correctness strategy

- Pin the exact model revision and reference runtime revision used for each comparison.
- Compare token IDs and intermediate tensors where practical, not only final text.
- Test each operator independently before enabling graph fusion.
- Keep CPU execution as an optional reference/testing path, never as an implicit production fallback.
- Record model hash, build flags, driver/runtime versions, context length, loop count, quantisation, and benchmark prompts.

## Long-context strategy

128K is a target, not a current capability. Measure actual allocation per cache and recurrent state at each context length. Start with the reference cache format, then evaluate quantised KV storage and last-loop cache reuse only after numerical correctness is established. Report prefill and decode separately.

## Initial backend policy

The first release should expose backend discovery and capability reporting. Xe-LPG support is not considered available until device discovery, kernel execution, and correctness tests pass on the target machine.
