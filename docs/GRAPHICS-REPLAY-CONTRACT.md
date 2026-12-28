# Resolved graphics replay compatibility

`gpu/gfx_contract.rs::REVISION` replaces the hash of eleven whole source files.
Its initial value preserves the `8ffaa21e2ef051b8` engine token emitted for
5ffecf317. The ordinary GfxKey, shader translation hash and pipeline-binary
fingerprints are unchanged. Cache counters, scheduling, logs and UI do not
change this revision.

A replay still checks schema, translator, driver, cache UUID and its filename,
then recomputes and exactly compares the Vulkan creation Contract before any
pipeline lookup or creation. The revision does not replace these checks.

## Creation-input audit

Audited `GfxBuild` and `hal/vulkan_gpu.rs::graphics_impl` on 5ffecf317:

| Input or derived state | Retained or validated |
| --- | --- |
| Every stage's kind and original SPIR-V | Record stages; Contract hashes of the final `module_code` words |
| Stage diagnostic names | Record stages; names do not affect creation |
| Descriptor binding, type, count and stage flags | Record bindings; creation fingerprint includes resolved Vulkan bindings |
| Descriptor push request and device limit | Record push_mode; Contract layout_flags and creation fingerprint |
| Push constant ranges | Record push_constants; creation fingerprint includes resolved ranges |
| Primitive class and patches | Record topology_class and patches; Contract topology |
| Depth and viewport clamp requests | Record depth_clamp and viewport_clamp; Contract resolved depth_clamp and range_clamp |
| Polygon mode, samples, per-sample request | Record fill; Contract resolved polygon_mode and sample_count; per-sample shading's current derivation is a revisioned assumption below |
| Color/depth/stencil formats | Record formats; Contract resolved formats |
| Every blend factor, operation, mask and enable | Record blend; Contract resolved attachment states |
| Key and original code fingerprint | Record cache_key/code_fingerprint; recomputed creation fingerprint |
| Final pipeline creation flags | Contract create_flags and creation fingerprint |
| Required subgroup sizes | Contract stage_subgroups and creation fingerprint |
| Vertex bindings/attributes | Contract vertex_input counts (currently both zero) |
| Dynamic state list, including mesh-stage exclusions | Contract dynamic_states |
| Human-readable crash description | Recreated from key; does not affect creation |

The following fixed assumptions are not separately serialized in Contract.
Changing their meaning requires a revision bump (or adding an explicit validated
Contract field and changing its schema):

- Shader entry point `main`, stage ordering/flags, no specialization constants.
- Runtime descriptor-set layout construction and ordering; its presence is
  derived from the retained SPIR-V. Its unrecorded layout semantics are part of
  this revision. Device/profile checks remain independent.
- Three tessellation control points, one viewport and scissor, line width 1.
- Per-sample shading from fill bit 7, disabled at one sample; minimum sample
  shading is 1 when enabled and 0 otherwise.
- Default rasterization fields and the depth-clip extension's fixed enable;
  default depth/stencil state with the listed fields made dynamic.
- Default blend logic operation/state, multisample mask and alpha-coverage
  defaults, rendering view mask, pipeline library/base pipeline assumptions.
- Binary/cache creation wrapper flags and extension-chain semantics not already
  represented by the validated creation flags and driver binary key.

`graphics_key_layout_is_pinned_to_the_replay_revision` constructs every GfxKey
field explicitly with distinct nontrivial values. It pins hashes for ordinary
and rect-list keys, each with and without push descriptors. Adding a field
breaks the literal; changing field order, widths or hashing breaks the golden.
A semantic change that preserves all these bytes still needs a reviewed bump;
this test cannot infer the meaning of new pipeline creation code.

Keep the existing Record round-trip and Contract mismatch tests. No broad
source hash or automatic cache migration is substituted for exact input checks.
