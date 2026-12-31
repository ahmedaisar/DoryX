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

## Documentation

See [Architecture](docs/architecture.md), [Roadmap](docs/roadmap.md), and [Development](docs/development.md).
