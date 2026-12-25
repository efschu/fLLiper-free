# Acceptance tests

## 1. Math and artifact unit tests

- Strength zero returns the identical tensor and performs no projection.
- A small hand-computed example matches the equation in `specification.md`.
- At strength one, applying the same projection twice is idempotent within
  tolerance.
- Components orthogonal to every basis column are preserved within tolerance.
- Basis validation accepts orthonormal input and rejects dependent, non-finite,
  wrong-shaped, and wrong-dtype tensors.
- Manifest schema, hashes, duplicate layers, out-of-range layers, missing
  tensors, extra tensors, and model mismatches are rejected.
- CPU and GPU results agree within declared FP32 tolerances.
- Batched and unbatched inputs produce consistent per-token results.

## 2. Calibration tests

- Synthetic data with a known mean difference recovers the expected subspace.
- Neutral components are removed from the candidate direction.
- Reorthogonalization handles nearly dependent directions deterministically.
- Zero-norm and non-finite candidates are reported and rejected.
- Dataset order does not change results beyond declared floating-point
  tolerance.
- The writer produces an artifact that the loader accepts.
- Held-out validation is distinct from calibration data.

## 3. Eager and CUDA graph tests

- Eager output matches a standalone mathematical reference.
- Graph capture and replay match eager output within tolerance.
- Repeated replay does not accumulate correction unexpectedly.
- Multiple batch shapes use valid static buffers.
- Direction buffers remain valid for the full graph lifetime.
- Changing artifact or strength cannot reuse an incompatible cache namespace.

## 4. Distributed tests

- TP output matches a single-GPU reference within declared tolerance.
- Token-scattered execution preserves per-token equivalence.
- Partial all-reduce outputs are never selected as taps.
- PP sends projected values and global layer IDs select the correct basis.
- Dynamic layer assignment cannot select a rank-local wrong basis.
- MoE and expert-offload paths project only completed residuals.
- P/D layout changes preserve artifact hash, strength, and output behavior.
- Restore and hibernation reject missing or mismatched projection state.

## 5. Format matrix

Run the applicable eager, graph, distributed, and quality tests for every
claimed combination of:

```text
BF16, FP16, FP8, INT8, NVFP4, EXL3, MXFP4, MXFP8, GGUF
```

For each combination record checkpoint revision, backend, residual dtype,
active layers, directions, test commit, and measured result. A format is
supported only for the tested paths, not by implication for every model using
that format label.

## 6. Quality and regression tests

Use held-out target, control, and neutral datasets. Compare projected and
unprojected runs with fixed decoding parameters. Record behavior rates,
neutral-task metrics, output divergence, malformed outputs, and termination
behavior.

With speculative decoding, additionally record draft acceptance and target
output parity. Target-only projection is not considered validated until these
measurements are recorded.

## 7. Performance tests

Measure prefill and decode at fixed sequence and batch sizes. Report direction
memory, temporary memory, graph memory, latency, and throughput against the
unprojected baseline. Include distributed runs; single-GPU overhead is not a
sufficient predictor for TP/PP execution.

## Definition of done

An implementation claim requires passing math/artifact tests, eager/graph
parity, all claimed distributed paths, format-specific tests, held-out quality
validation, and recorded performance measurements. Unsupported paths must fail
startup explicitly.
