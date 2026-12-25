# Offline calibration specification

## 1. Inputs

Calibration requires three versioned datasets supplied by the operator:

- **target:** examples exhibiting the behavior whose direction is to be
  measured;
- **control:** paired examples with the same format and position strategy but
  without that behavior;
- **neutral:** representative ordinary inputs used to identify general
  activation components that should be preserved.

Target and control examples should be paired by template, task type, and token
position policy. Dataset content is not included in this repository. Store a
SHA-256 digest of each canonical dataset in the manifest.

Use a held-out split for final validation. Do not select directions, layers, or
strength solely on the calibration split.

## 2. Capture procedure

1. Load the model with projection disabled.
2. Fix the chat template, tokenization, dtype, and inference configuration.
3. Run inference in evaluation mode with gradients disabled.
4. Capture `post_layer_residual_v1` activations for every candidate global
   layer.
5. For paired datasets, capture the same relative token positions in target and
   control runs. The final non-padding position is the default.
6. For neutral data, sample final and interior positions according to a fixed
   deterministic policy.
7. Move captured values to host memory as FP32 and record dataset row IDs so
   the extraction is reproducible.

Capture must use complete residual values as defined in `specification.md`.
Distributed calibration must gather full hidden vectors before computing basis
statistics. Do not calculate a basis from hidden shards.

## 3. Direction construction

All statistical calculations below use FP64.

For each candidate layer $l$:

1. Build target matrix $A_l$ and paired control matrix $B_l$, with one row per
   captured activation.
2. Compute the mean-difference direction:

   $$
   \delta_l = \operatorname{mean}(A_l)-\operatorname{mean}(B_l).
   $$

3. Build the neutral matrix $H_l$ and center each hidden column:

   $$
   H_c = H_l - \operatorname{mean}_{rows}(H_l).
   $$

4. Compute an SVD of $H_c$. Let $U_l$ contain the right singular vectors for the
   configured number of leading neutral components.
5. Remove the neutral subspace from the candidate direction:

   $$
   \tilde{\delta}_l = \delta_l-U_lU_l^\top\delta_l.
   $$

6. If multiple independent contrasts are configured, repeat steps 1–5 for each
   contrast and orthonormalize the resulting directions together.
7. Apply modified Gram–Schmidt twice (reorthogonalization), then normalize each
   surviving direction to unit length.

Reject a direction when its norm before normalization is at most `1e-12`, when
it is numerically dependent on an earlier direction, or when any value is
non-finite. Record rejected directions in the calibration report.

Store the resulting basis as an FP32 tensor of shape `[hidden_size, directions]`.
After casting, validate $D^TD\approx I$; the default maximum absolute entry
error is `1e-4`.

## 4. Layer selection

Selection uses global layer IDs. Recommended initial search configuration:

```yaml
layer_band: [0.25, 0.75]       # fraction of total layer count
max_active_layers: 12
max_directions_per_layer: 1
neutral_components: 8
default_strength: 0.5
```

These are conservative starting values for experimentation, not validated
quality defaults. Select evenly spaced candidates within the eligible band and
exclude invalid tap points. Record the complete candidate and selected sets.

A calibration run may evaluate several layer sets and strengths, but final
selection must use held-out data.

## 5. Validation and selection

Compare projected and unprojected runs using identical decoding settings.
Measure at least:

- target-behavior rate on held-out target examples;
- control-behavior rate on held-out control examples;
- neutral-task quality and output-distribution divergence;
- malformed-output and early-termination rates;
- prefill/decode latency and memory overhead;
- draft acceptance when speculative decoding is enabled.

Select the weakest configuration that meets the operator's written acceptance
target. If no configuration meets it, report failure rather than silently
shipping the strongest projection.

## 6. Reproducibility report

The calibration output should include:

- code and configuration versions;
- model and chat-template digests;
- dataset digests and split IDs;
- capture positions and tap semantics;
- candidate and selected global layers;
- direction norms and orthogonality errors;
- rejected directions;
- validation metrics for every candidate strength;
- artifact SHA-256.

No calibration report or dataset should be embedded in the runtime artifact.
