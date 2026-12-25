# Projection artifact format, version 1

## 1. Container

An artifact is a directory containing exactly two required files:

```text
manifest.json
directions.safetensors
```

Optional human-readable validation reports may sit beside them but are not
runtime inputs. The format uses JSON and safetensors; it requires no pickle and
contains no executable code.

The normative version-1 schema currently permits only
`post_layer_residual_v1`. The proposed `readout_hidden_v1` layout for dynamic
cache-invariant switching requires the schema extension described in
`switching.md`; existing post-layer maps must not be relabeled as readout maps.

## 2. Tensor encoding

Each selected layer has one FP32 tensor named `layer_NNNNNN`, where `NNNNNN` is
the zero-padded global layer ID. Its shape is:

```text
[model.hidden_size, layer_entry.directions]
```

Columns are orthonormal within the loader tolerance. Layers may have different
direction counts. Unselected layers have no tensor.

Example names: `layer_000012`, `layer_000024`.

## 3. Manifest

The normative machine-readable schema is
`schema/projection-manifest.schema.json`. A minimal structural example is:

```json
{
  "format_version": 1,
  "projection": {
    "tap_point": "post_layer_residual_v1",
    "compute_dtype": "float32",
    "default_strength": 0.5
  },
  "model": {
    "architecture": "example-architecture",
    "hidden_size": 4096,
    "layer_count": 64,
    "base_model_digest": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
    "chat_template_digest": "sha256:0000000000000000000000000000000000000000000000000000000000000000"
  },
  "calibration": {
    "method": "paired-mean-difference-neutral-pca-v1",
    "target_dataset_digest": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
    "control_dataset_digest": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
    "neutral_dataset_digest": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
    "neutral_components": 8
  },
  "layers": [
    {
      "layer": 12,
      "tensor": "layer_000012",
      "directions": 1,
      "validated_formats": ["bf16"]
    }
  ],
  "artifacts": {
    "tensor_file": "directions.safetensors",
    "tensor_sha256": "sha256:0000000000000000000000000000000000000000000000000000000000000000"
  }
}
```

The zero digests above are schema examples, not valid calibration identities.

## 4. Identity and digest rules

- `base_model_digest` identifies the immutable base checkpoint revision and
  architecture configuration using a canonical digest defined by the
  implementation.
- `chat_template_digest` covers the serialized chat template and relevant
  tokenizer configuration.
- Dataset digests cover canonical dataset content, not local file paths.
- `tensor_sha256` covers the exact safetensors byte stream.
- The artifact content hash covers the canonical manifest plus the tensor
  digest. Canonicalization rules must be versioned and implemented identically
  by writer and loader.

## 5. Loader validation

The loader must reject:

- unsupported format, method, compute dtype, or tap versions;
- schema violations or duplicate global layer IDs;
- layer IDs outside `[0, layer_count)`;
- missing, extra, or incorrectly named direction tensors;
- shape, dtype, finiteness, or orthogonality violations;
- tensor hash mismatches;
- model architecture, hidden size, layer count, base model, chat template, or
  tap mismatches;
- strength values outside `[0, 1]`.

`validated_formats` is informative test evidence, not a compatibility key and
not a guarantee for another checkpoint.

## 6. Cross-format and cross-checkpoint reuse

An artifact may be reused across weight formats only when all runtime compatibility
fields match and the residual tap has identical mathematical semantics.

A fine-tune, changed chat template, changed layer count, changed hidden size, or
changed residual normalization requires explicit revalidation. Name similarity
is never sufficient. Automatic family fallback is forbidden in version 1.

## 7. Size and resource limits

The loader should apply configurable limits to manifest bytes, tensor bytes,
layer count, direction count, and total direction elements before allocation.
These are engineering resource limits, not additional license terms.
