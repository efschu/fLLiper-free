# Runtime projection specification

## 1. Objective

Apply a small, configurable linear projection to selected residual streams
during inference. The model checkpoint remains unchanged. The same artifact
may be reused across weight formats only when the model identity and residual
semantics match.

Version 1 optimizes for correctness and auditability. Kernel fusion and
per-request control are explicit later work.

Dynamic alternatives are specified separately in `switching.md`. That design
proposal covers cache-invariant readout projection, mixed-history soft
switching, and dual-track state without changing the fixed-strength version-1
contract.

## 2. Mathematical contract

For token activation row vector $x\in\mathbb{R}^{1\times d}$, layer basis
$D\in\mathbb{R}^{d\times k}$, and strength $s\in[0,1]$:

$$
y = x - s(xD)D^\top.
$$

The columns of $D$ must be finite and orthonormal within the loader tolerance.
At $s=1$, this removes the subspace spanned by $D$. At $s=0$, the runtime must
return the original tensor without executing projection math.

For a batch $X\in\mathbb{R}^{T\times d}$:

```text
coefficients = X @ D             # [T, k]
correction   = coefficients @ D^T # [T, d]
Y            = X - strength * correction
```

The operation is token-local. It does not mix sequence positions. Its arithmetic
cost is $O(Tdk)$ per active layer and its direction storage is $O(dk)$.

### Numerical baseline

- Store directions as FP32.
- Perform calibration and orthonormalization in FP64.
- Perform the version-1 runtime projection in FP32, then cast to the residual
  dtype expected by the next operation.
- Do not use reduced-precision accumulation in the correctness baseline.
- Reject NaN or infinite directions and activations at validation boundaries;
  do not silently repair invalid artifacts.

A backend may later use BF16/FP16 matrix multiplication with FP32 accumulation
only after eager parity and quality tests pass for the relevant format.

## 3. Tap-point contract

Version 1 defines one tap semantics: `post_layer_residual_v1`.

A valid tap is a materialized residual tensor after:

1. attention and MLP/expert contributions for the layer are complete;
2. residual addition is complete;
3. every reduction required to make the hidden values complete is complete;
4. the last dimension is the full model hidden size $d$.

The projection runs before the result is sent to the next pipeline stage or
consumed by the next layer.

A tap is invalid when the tensor contains partial all-reduce sums, packed
weights, quantized linear-output fragments, expert-local partial results, or a
hidden-dimension shard. Token sharding is valid because projection is local to
each token; hidden sharding is not valid without a preceding hidden gather.

Layer numbers in artifacts and logs are always global model layer IDs, never
rank-local indices.

## 4. Runtime architecture

A reference implementation should separate four components:

```text
calibration CLI -> artifact writer -> artifact loader -> forward-pass operator
```

Suggested fLLiper module layout:

```text
python/flliper/srt/activation_projection/
    __init__.py
    artifact.py       # schema, hashes, compatibility, safetensors loading
    math.py           # basis validation and projection operator
    runtime.py        # per-rank state, layer selection, device buffers
    calibrate.py      # offline capture and basis construction
```

Model code calls the runtime operator at a valid tap. Generic Python forward
hooks are not the production integration mechanism because captured CUDA graphs
do not replay Python hook bodies.

### Initialization

1. Read and validate the manifest and tensor file.
2. Verify SHA-256 digests and all dimensions.
3. Verify architecture, hidden size, layer count, model digest, chat-template
   digest, and tap semantics against the loaded model.
4. Select only global layers owned by the current rank.
5. Copy their bases to the correct device before CUDA graph capture.
6. Record the artifact hash, strength, and tap version in runtime metadata.

Each rank needs only its owned active layers. Every participating group must
load the same artifact hash. Missing or incompatible state is a startup error,
not a silent no-op.

### Forward pass

- Skip the operator entirely when strength is zero or the layer is inactive.
- Use static device buffers for graph-captured shapes.
- Avoid CPU synchronization, `.item()`, host transfers, and per-forward file
  access.
- Preserve the residual dtype and device expected by downstream code.
- Do not mutate shared input buffers unless the model's buffer ownership rules
  explicitly permit it.

## 5. Distributed execution

### Tensor parallelism

Project only complete hidden values. If a linear operation returns partial
sums, place the tap after its all-reduce. If tokens are scattered, each rank may
project its local token rows independently because $d$ remains complete.

For fused all-reduce/residual kernels, either insert the projection at a
materialized boundary or extend the fusion deliberately. Never project a
partial contribution and assume later reduction fixes it.

### Pipeline parallelism

Apply the projection before the pipeline send. The receiving stage must get the
already-projected residual. Dynamic or “swing” layer assignment must resolve
the global layer ID before selecting a basis.

### Mixture of experts

Project the completed dense residual after expert contributions have been
reduced. Do not apply the full hidden basis independently to expert-local
partial outputs. Expert offload and host execution must return a materialized
residual at the tap.

### Prefill/decode layout changes

Both sides of a layout change must use identical artifact content and strength.
Projection state is runtime state, not checkpoint weight data; include it in
flip, restore, and hibernation validation. A restored process must prove that
its artifact hash matches the pre-suspend hash.

## 6. CUDA graphs and caching

Integrate the operator into eager model forward code before graph capture so
the operation is captured as tensor math. Direction buffers must remain alive
for at least the graph lifetime.

Version 1 keeps strength fixed per launch. If runtime strength changes are added
later, strength must be a device scalar updated according to graph-buffer rules;
a Python float read during capture is insufficient.

Prefix, prompt, disk, and cross-request cache identities must include:

- artifact content hash;
- strength;
- tap semantics version;
- active layer set.

Activations produced under different projection configurations must never share
a cache entry. Enabling projection for an already populated cache requires a
namespace change or cache flush.

## 7. Speculative decoding

Target and draft models have independent compatibility domains. Do not reuse a
target artifact for a draft merely because model names are similar.

Version 1 supports an explicit target-only configuration for experimentation.
A production configuration must measure draft acceptance and output parity.
Draft support requires its own calibrated and validated artifact or an
explicitly verified shared residual contract.

## 8. Configuration

Suggested server options:

```text
--activation-projection-manifest PATH
--activation-projection-strength FLOAT   # default: manifest value
--activation-projection-validation strict
```

The manifest path is local in version 1. Remote fetching, automatic family
matching, and implicit fallback to an unprojected model are outside version 1.

## 9. Implementation phases

1. **Math and artifact:** loader, schema validation, hashing, CPU/GPU operator,
   unit tests.
2. **Offline calibration:** capture CLI, basis construction, manifest writer.
3. **Single-model eager path:** one dense model, one GPU, fixed strength.
4. **Distributed path:** TP and PP parity, global layer ownership, MoE taps.
5. **Graph and state path:** capture/replay, flip, restore, hibernation, cache
   namespacing.
6. **Format matrix:** execute every applicable test in `formats.md` and
   `testing.md`; record measured support per checkpoint.
7. **Optimization:** only after parity, reduce allocations, fuse operations,
   and evaluate lower-precision projection math.

## 10. Non-goals for version 1

- Editing or requantizing model weights.
- Projecting packed weight or scale buffers.
- Implicit cross-model transfer based on a name slug.
- Per-request mutable projection state.
- Automatic remote artifact installation.
- Claiming quality or performance portability without measurements.
