# Weight-format integration matrix

The projection always operates on materialized residual activations, never on
packed weights, quantization scales, or checkpoint bytes. The table states
required integration behavior; an implementation must inspect the actual model
path rather than assume a residual dtype from the checkpoint label.

| Weight format | Required tap and math | Required adaptation | Primary risk | Minimum format-specific proof |
|---|---|---|---|---|
| **BF16** | BF16 residual; FP32 projection baseline, cast back to BF16 | None beyond a valid post-layer tap | Accumulated error over many active layers | Eager parity, orthogonality, quality, overhead |
| **FP16** | FP16 residual; FP32 projection baseline | Range checks before cast | Overflow/underflow during cast | FP32 reference comparison and long-context run |
| **FP8 weights** | Normally higher-precision residual; if activations are FP8, dequantize at the tap | Insert outside packed linear kernels; requantize only when downstream requires it | Projecting scales or packed activations instead of values | FP8 linear path versus BF16 residual reference |
| **INT8 / W8A8** | Higher-precision residual after integer linear operations and residual addition | Keep integer quantization inside linear operators unchanged | Partial integer output or incomplete all-reduce at tap | INT8 path parity under TP and batching |
| **NVFP4** | Dequantized/materialized BF16, FP16, or FP32 residual | Place projection outside NVFP4 block-scaled kernels or extend fusion explicitly | Block scales, fused residual kernels, or incomplete values treated as residual | NVFP4 eager/graph parity on every supported GPU path |
| **EXL3** | Materialized residual after mixed-precision layer computation | Handle each EXL3 kernel and offload path; do not inspect packed weight layout | Heterogeneous kernels, CPU/GPU transfers, fused outputs | Every enabled EXL3 backend and offload mode |
| **MXFP4** | Materialized residual after block-scaled computation | Keep shared block scales unchanged; dequantize activations only if the tap itself is packed | Shared-scale activation buffers and fused residual operations | MXFP4 block-path parity and scale-invariance test |
| **MXFP8** | Materialized residual after block-scaled computation | Same separation as MXFP4; use FP32 baseline before any activation requantization | Requantization error and shared-scale mutation | MXFP8 parity plus neutral-quality measurement |
| **GGUF** | Residual produced by the architecture adapter after its load-time transforms | Validate adapter-specific residual semantics; artifact container remains JSON + safetensors | Adapter transform or normalization changes residual meaning | Each supported architecture adapter, not only the file container |
| **Other quantized formats** | Same contract: complete, materialized, full-hidden residual | Add a format row only after identifying its actual tap | Unknown fused or packed residual representation | Same acceptance suite before support is claimed |

## Cross-format rules

1. Weight format is not part of the mathematical projection equation.
2. Residual dtype, tap semantics, model architecture, and hidden layout are part
   of compatibility.
3. A map validated in BF16 is not automatically validated in NVFP4, EXL3,
   MXFP4, MXFP8, FP8, INT8, or GGUF.
4. Record each actually tested checkpoint/backend combination in
   `validated_formats` or an external validation report.
5. If a backend cannot expose a valid tap without unacceptable fusion changes,
   mark that backend unsupported instead of projecting an approximate value.

## Performance measurement

For every format, report separately:

- active layers and directions per layer;
- residual and compute dtypes;
- added direction memory;
- temporary activation memory;
- prefill and decode latency at fixed batch sizes;
- distributed communication changes;
- graph capture memory;
- quality metrics against the same unprojected checkpoint.

Do not infer runtime overhead from direction-file size alone.
