# Switching projection profiles without re-prefill

## Status

Design proposal for dynamic operation. The normative version-1 runtime in
`specification.md` uses a fixed strength per launch and the
`post_layer_residual_v1` tap. This document defines three alternative switching
architectures; it does not silently change the version-1 contract.

The readout approach requires an artifact-schema extension before
implementation. The other two approaches use post-layer artifacts but add new
runtime state and scheduling semantics.

## 1. Definitions and correctness boundaries

A **profile** identifies the artifact hash, tap semantics, strength, active
layers, and state-switching policy. A **toggle** changes the profile associated
with a request or session.

**No re-prefill** means that the existing prefix is not recomputed when the
profile changes. Normal computation for newly processed tokens is still
required.

**Exact** always needs a scope:

- For a **fixed token history**, exact means that hidden states, cached state,
  and logits match a reference run of the same profile on that same token
  sequence, within declared numerical tolerances.
- It does not mean that two autonomous conversations remain identical after
  different toggle histories. If one profile emits token A and another emits
  token B, their subsequent contexts differ even when every cache operation is
  correct.

Quality portability is a separate question. A mathematically exact state switch
does not prove that the projection has the desired behavioral effect.

## 2. Comparison

| Approach | Toggle without re-prefill | Exact for a fixed token history | Additional persistent state | Ongoing cost | Main limitation |
|---|---:|---:|---:|---:|---|
| **A. Readout-only projection** | Yes | Yes, for `readout_hidden_v1` | No duplicate model state | One readout projection for new tokens | Different tap and calibration; not equivalent to mid-layer projection |
| **B. Mid-layer soft switch** | Yes | No | Profile tags on cached entries | Normal new-token computation | Toggle-history-dependent mixed state |
| **C. Dual-track state** | Yes | Yes, per track for a shared fixed token history | One complete state track per profile | All tracks must advance for arbitrary instant toggles | Memory and compute multiply with track count |

## 3. Approach A — cache-invariant readout-only projection

### 3.1 Core idea

Move the projection out of every path that produces persistent model state.
Apply it only to a detached readout copy of the final hidden state immediately
before the primary language-model head.

```mermaid
flowchart LR
    T[Transformer] -->|Unprojected K/V and recurrent updates| C[Persistent state]
    T --> H[Final normalized hidden state]
    H -->|Baseline copy| A[Auxiliary outputs remain unprojected]
    H -->|Strength zero| L[Primary LM head]
    H -->|Strength s| P[Readout projection]
    P --> L
```

For row vector $h$ and readout basis $D$:

$$
h_{readout}=h-s(hD)D^\top,
\qquad
logits=W_{lm}h_{readout}^\top.
$$

The residual value used by every cache-producing path remains $h$, not
$h_{readout}$.

### 3.2 Normative tap proposal: `readout_hidden_v1`

A conforming tap must satisfy all of the following:

1. All transformer layers, attention operations, expert reductions, and
   recurrent-state updates for the current token are complete.
2. The tensor is the final normalized hidden state immediately before the
   primary LM head.
3. Its last dimension is the complete hidden size.
4. Projection affects only a detached copy consumed by the primary LM head.
5. KV cache writes, recurrent-state writes, and auxiliary hidden-state captures
   use the unprojected value.
6. No projected value is fed back into a transformer layer or recurrent update.

The initial proposal covers the primary LM head only. Additional logits heads,
MTP heads, or draft heads require explicit tap declarations and separate
validation. Silently projecting only one of several equivalent heads would
create inconsistent behavior.

### 3.3 Why toggling needs no re-prefill

For any fixed input tokens, every cache-producing computation is independent of
the readout strength. A prefix processed with strength zero therefore has
bitwise-identical cache inputs to the same prefix processed with a nonzero
readout strength, assuming identical backend execution.

A toggle changes only the readout calculation for subsequent logits. Existing
KV entries and recurrent states remain valid because they never depended on the
old or new readout strength.

Generated tokens can still differ after a toggle. That is intended model
behavior, not cache inconsistency.

### 3.4 Toggle algorithm

1. Keep the request's existing KV and recurrent state.
2. Update its readout profile ID and strength.
3. For each new token, compute the baseline final hidden state as usual.
4. Apply the selected readout projection only to the LM-head copy.
5. Store all persistent state from the baseline path.
6. Return the applied profile ID in response metadata.

No prefix replay, cache flush, or recurrent-state reconstruction is part of the
toggle.

### 3.5 Runtime and graph integration

- Capture the readout projection in the graph before the primary LM head.
- Use a device-resident strength scalar or a `[tokens, 1]` strength vector for
  per-request values. A Python float read during capture is not dynamic.
- An exact zero-strength fast path may bypass the projection. If a single graph
  always executes it, zero strength still incurs the projection cost.
- Apply the operation on the last pipeline stage.
- If tensor parallelism shards the hidden dimension at the readout tap, gather
  the full hidden vector first or place the tap where the full vector already
  exists. Vocab parallelism in the LM head does not justify projecting hidden
  shards independently.
- Hybrid and recurrent models remain cache-invariant only if every recurrent
  write uses the baseline hidden path.

### 3.6 Cache identity

KV and recurrent prefix caches do not need the readout profile in their key,
because their contents are profile-independent.

Any cache containing final hidden states, readout hidden states, logits, or
other profile-dependent outputs must include the artifact hash, tap version,
strength, and readout profile ID. Sharing KV entries while isolating those
output caches is valid.

### 3.7 Calibration and artifact changes

Calibrate a new basis from final normalized, pre-LM-head hidden states. The
paired mean-difference, neutral-subspace removal, reorthogonalization, and
held-out validation procedure in `calibration.md` can be reused, but the capture
tap and layer-selection step change:

- capture `readout_hidden_v1` instead of post-layer residuals;
- construct one readout basis rather than selecting intermediate layers;
- validate behavior and neutral-task quality specifically for readout
  projection;
- do not reuse a post-layer artifact by merely changing its metadata label.

The current version-1 schema stores per-layer tensors and permits only
`post_layer_residual_v1`. Before implementing this approach:

1. Add `readout_hidden_v1` as a supported tap value.
2. Add a readout manifest entry and a `readout` tensor of shape
   `[hidden_size, directions]`.
3. Make the per-layer `layers` array optional or empty only for the readout tap.
4. Use schema conditionals to require exactly the layout appropriate to the
   selected tap.
5. Reject readout artifacts in loaders that do not implement the new tap.

Because `tap_point` carries its own version, this can be a backward-compatible
schema extension for existing post-layer artifacts. Old runtimes must still
reject artifacts whose tap they do not understand.

### 3.8 Limitations

- This is not mathematically equivalent to projecting intermediate residual
  streams.
- Its behavioral strength and side effects must be measured independently.
- Projecting only the primary head does not automatically configure draft
  models or auxiliary heads.
- A large LM-head projection may still have measurable latency cost, although
  no cache state is duplicated.

### 3.9 Acceptance tests

- Prefill once, toggle off/on/off, and assert that the prefill counter does not
  increase.
- Hash KV and recurrent state before and after toggles; they must remain
  unchanged for a fixed token history.
- Teacher-force a fixed token sequence and compare logits with single-profile
  reference runs.
- Verify that auxiliary hidden-state captures remain unprojected.
- Verify eager/graph parity for scalar and per-token strength buffers.
- Test last-stage PP execution and full-hidden TP layouts.
- Measure quality, latency, and draft acceptance independently.

## 4. Approach B — mid-layer soft switch with mixed history

### 4.1 Core idea

Keep the existing post-layer projection and retain the old cache. Change the
profile only for newly computed tokens.

```mermaid
sequenceDiagram
    participant R as Request
    participant C as Existing cache
    R->>C: Read old K/V entries tagged profile A
    R->>R: Compute new token using profile B
    R->>C: Append new K/V entries tagged profile B
    R->>C: Later attention reads entries from A and B
```

The attention operation intentionally consumes a mixture of states produced
under different profiles.

### 4.2 State semantics

Every cached token or block receives metadata such as:

```text
profile_id
artifact_hash
tap_version
strength
state_policy = mixed_history_v1
```

When the request changes from profile A to B:

- old entries remain tagged A;
- new entries are computed and tagged B;
- no old entry is rewritten;
- subsequent attention reads both generations.

The result depends on the complete toggle history. Switching off does not undo
projection already present in old KV entries. Switching on does not retrofit
projection into old entries.

### 4.3 Why it is not exact

Intermediate projection changes residual activations that feed later layers.
Those later layers produced some of the existing K/V entries. Retaining those
entries while changing current residuals creates a computational path that a
single-profile run would never produce.

Nonlinearities, normalization, RoPE, quantization, and expert routing prevent a
general post-hoc correction of old K/V entries from recovering the exact
single-profile state.

For hybrid models, recurrent state is an even stronger summary of prior
activations. A per-token profile tag cannot represent all historical influences
on one recurrent vector. Soft switching on hybrid models must therefore be
marked experimental or disabled until separately validated.

### 4.4 Toggle algorithm

1. Preserve all existing cache entries and recurrent state.
2. Change the request's current profile.
3. Schedule new token computation under that profile.
4. Allow attention to read existing entries according to the explicit
   `mixed_history_v1` policy.
5. Tag newly written state with the current profile.
6. Expose `state_mode=mixed_history` in response metadata and the agent UI.

### 4.5 Scheduling and graphs

Requests can still be grouped by their **current** profile for efficient graph
execution. Grouping current computation does not require separating the
historical KV entries they read.

A per-token strength vector is an alternative when requests with different
current profiles share one graph. Inactive rows must receive exactly zero
strength if the zero path is expected to preserve baseline numerics.

Cross-request prefix reuse needs an explicit policy:

- sharing is permitted only if mixed-history semantics are accepted for the new
  request;
- otherwise isolate entries by profile history, while still avoiding re-prefill
  inside the already-running session.

Silent sharing without a documented policy is not acceptable.

### 4.6 Calibration and validation

Validate with the same mixed-state patterns expected in production:

- off → on;
- on → off;
- off → on → off;
- several toggles at different context lengths;
- new requests reusing prefixes with different profile histories.

Calibration using only always-on and always-off sessions is insufficient. Record
toggle positions, context lengths, quality metrics, and divergence from both
single-profile references.

### 4.7 Limitations

- No exact fixed-history equivalence.
- Output depends on toggle history.
- Hybrid recurrent state is difficult to represent and validate.
- Speculative draft/target state compatibility needs separate measurements.
- Users must see that a soft switch occurred; presenting it as a clean profile
  replacement would be misleading.

### 4.8 Acceptance tests

- Assert zero additional prefill operations at every toggle.
- Verify old entries retain their original tags and new entries receive the new
  tag.
- Compare against always-off and always-on references and report the expected
  divergence rather than asserting equality.
- Repeat A/B/A sequences at multiple context lengths.
- Test dense and hybrid models separately; disable unsupported recurrent paths.
- Test scheduler batching, graph replay, prefix reuse, and speculative decoding.

## 5. Approach C — dual-track or multi-track state

### 5.1 Core idea

Maintain a complete independent state track for every profile between which the
request must switch instantly.

```mermaid
flowchart LR
    H[Shared token history] --> A[Track A: profile A state]
    H --> B[Track B: profile B state]
    A --> S[Active-track selector]
    B --> S
    S --> O[Logits from selected track]
```

Each track has its own residual computation, KV cache, recurrent state, and
profile metadata. Attention within a track reads only that track's history.

### 5.2 Shared token history and teacher forcing

Both tracks must represent the **same token sequence**. During prefill, process
the same prompt tokens in every track.

During decode:

1. The active track proposes or selects the next token.
2. Append that token to the shared conversation history.
3. Advance every track with that token, teacher-forcing inactive tracks.
4. Switch the active-track selector without recomputing the prefix.

If inactive tracks are not advanced, a later toggle lacks their state for tokens
generated since the previous toggle and requires catch-up computation.

Teacher forcing keeps the tracks comparable on a fixed history. It does not make
autonomous conversations with different generated tokens identical.

### 5.3 Toggle algorithm

1. Verify that every track is current for the shared token history.
2. Atomically change the active-track selector.
3. Read logits and subsequent state updates from the newly active track.
4. Continue advancing all tracks for arbitrary future instant toggles.

The selector change is a pointer/state-routed operation, not a prefix replay.

### 5.4 Memory and compute

For $N$ profiles, persistent KV and recurrent state grows approximately by a
factor of $N$, including associated scales and metadata. Two tracks therefore
require approximately twice the baseline persistent state.

For arbitrary instant toggles, every track must process every new token.
Divergent residual streams limit sharing, so ongoing compute can approach $N$
times the single-track cost. Batching tracks may improve utilization but does
not remove the asymptotic work.

Advancing only the active track reduces compute but reintroduces catch-up
prefill at the next toggle.

### 5.5 Runtime integration

- Assign a stable track ID to each request/profile pair.
- Route attention, recurrent updates, and output selection by track ID.
- Capture graphs per track or include track routing in static graph buffers.
- Keep track state alive across scheduler steps and layout changes.
- Include track ID and artifact hash in flip, restore, and hibernation manifests.
- Duplicate quantized KV scales and metadata together with their corresponding
  cache entries; do not share scales unless bitwise equivalence is proven.
- Define draft behavior explicitly. Independent target tracks do not
  automatically provide compatible draft tracks.

### 5.6 Correctness scope

For a fixed shared token history, each track can exactly match a reference run
of its profile on that history, within numerical tolerances.

The complete autonomous conversation still depends on which track generated
each token. Dual state solves state reconstruction, not token-history
divergence.

### 5.7 When this approach is justified

Use it only when all of these are true:

- mid-layer projection semantics are mandatory;
- exact fixed-history switching is mandatory;
- instant arbitrary toggles are mandatory;
- the additional persistent memory and continuous compute are acceptable.

For a simple dynamic coding-agent control, Approach A is normally substantially
cheaper.

### 5.8 Acceptance tests

- Teacher-force a fixed token sequence through both tracks and compare each
  track with its single-profile reference.
- Toggle repeatedly and assert that no track performs catch-up prefill.
- Verify that every track advanced through every shared token.
- Test stale-track detection; a stale track must not be selected silently.
- Measure persistent memory and ongoing compute for two and more tracks.
- Test quantized KV scales, recurrent state, distributed layouts, graphs,
  flips, restore, and hibernation.
- Verify that generated-token divergence is reported separately from state
  correctness.

## 6. Profile and agent metadata

A dynamic profile ID should resolve to server-side configuration rather than a
client-supplied artifact or raw activation vector. Response metadata should
include:

```json
{
  "projection_profile": "balanced-readout-v1",
  "artifact_hash": "sha256:...",
  "tap_point": "readout_hidden_v1",
  "state_mode": "cache_invariant",
  "strength": 0.5
}
```

Possible `state_mode` values are:

- `cache_invariant` for Approach A;
- `mixed_history` for Approach B;
- `dual_track` for Approach C.

The coding agent may map a slash command to a profile ID, but it must display
the returned state mode. In particular, a soft switch must not be presented as
a clean cache-invariant transition.

## 7. Recommended implementation order

1. **Implement Approach A first** for dynamic coding-agent control. Add the
   readout tap, artifact layout, device-strength buffer, calibration path, and
   cache-invariance tests.
2. **Keep static mid-layer projection** for use cases that need the original
   intermediate-layer semantics and can accept session-scoped configuration.
3. **Treat Approach B as experimental** unless mixed-history quality has been
   explicitly validated for the target model, including recurrent state.
4. **Reserve Approach C** for requirements that justify its multiplicative
   memory and compute cost.

## 8. Common acceptance requirements

Every implementation must test:

- no unexpected prefix recomputation at toggle time;
- explicit correctness scope for fixed versus autonomously generated histories;
- eager and CUDA-graph parity;
- TP/PP and dynamic layer ownership;
- dense, MoE, and hybrid state paths;
- quantized KV scales and metadata;
- prefix-cache reuse policy;
- flip, restore, and hibernation behavior;
- speculative draft/target compatibility;
- held-out behavioral and neutral-task quality;
- latency, memory, and ongoing compute overhead.

An approach may be documented as supported only for the model, backend, state
path, and quality criteria actually tested.
