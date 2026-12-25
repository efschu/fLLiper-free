# fLLiper-free

Open specification for runtime activation-subspace projection in fLLiper.

**License: MIT. No additional license terms.**

This repository contains an implementation-ready concept, an open artifact
format, and acceptance criteria. It does not contain model weights,
calibration datasets, precomputed direction maps, or runtime code.

## Purpose

The specification describes how to remove a configurable component from a
model's residual activations while leaving the checkpoint unchanged. Directions
are calibrated offline, stored in a portable artifact, and applied during the
normal model forward pass.

The design covers dense and hybrid models, distributed inference, CUDA graphs,
and quantized checkpoints. Weight quantization and activation projection are
separate concerns: packed weights and their scales are never edited.

## Reading order

1. [`docs/specification.md`](docs/specification.md) — mathematics, runtime
   semantics, distributed execution, graphs, and implementation phases.
2. [`docs/switching.md`](docs/switching.md) — three detailed architectures for
   switching profiles without re-prefill: cache-invariant readout projection,
   mixed-history soft switching, and dual-track state.
3. [`docs/calibration.md`](docs/calibration.md) — offline direction extraction
   and validation.
4. [`docs/artifact-format.md`](docs/artifact-format.md) — portable map format
   and compatibility rules.
5. [`docs/formats.md`](docs/formats.md) — BF16, FP16, FP8, INT8, NVFP4, EXL3,
   MXFP4, MXFP8, and GGUF integration requirements.
6. [`docs/testing.md`](docs/testing.md) — unit, distributed, format, and
   quality acceptance tests.
7. [`schema/projection-manifest.schema.json`](schema/projection-manifest.schema.json)
   — machine-readable manifest schema.

## Initial implementation scope

Version 1 intentionally uses:

- one projection basis per selected global layer;
- a fixed strength per server launch;
- an offline calibration step;
- explicit post-layer residual tap points;
- FP32 projection math for the correctness baseline;
- no automatic downloads and no executable artifact content.

Per-request strength, multiple conditioning modes, fused kernels, and automatic
cross-checkpoint transfer are later optimizations, not version-1 requirements.

## Implementation status

Specification version 1. A runtime implementation must pass the acceptance
criteria in `docs/testing.md` before claiming support for a model or format.
