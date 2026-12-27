# Partial compute waves

A guest compute workgroup can end inside a wave. Other hardware lanes start outside EXEC,
but scalar code can enable them and cross-lane instructions can read them. Host invocations
must remain available where the program needs those lanes.

The translator first proves whether scalar EXEC writes stay within the initial mask. It
follows saved masks and copies, AND/ANDN2, OR/XOR of subsets, conditional selects and joins
through relative control flow. Low and high mask halves are tracked separately. Unknown
writes and control flow remain conservative. A first-active read alone needs no padding;
constant raw lane reads within the initial group are also safe. Active-only DPP, permlane
and DS fetches reject initially absent sources identically while EXEC remains a subset.
Unproved widening and raw spare-lane reads keep padding.

Selected groups get a linear host group rounded to the guest wave width. The specialization
keeps the original shape; x/y/z IDs are reconstructed from its unchanged linear index.
Requested threads keep their IDs, group numbers, wave count and LDS capacity. Added
invocations start outside EXEC, execute scalar control and barriers, and can be enabled
later. Sized-dispatch bounds also exclude them initially. Exchange storage accounts for
the physical group.

Native lane plans remain available with an exact subgroup-width contract. The existing
wave64 capability covers 64 lanes; reserved `tr_set` bit8192 records the HAL's exact32
contract independently of `GIVEN`. The runtime sets that bit from the device, and it is
serialized and hashed. Folded reductions that assume initially active inputs still refuse
a padded initial mask; subgroup-wave execution remains their fallback where supported.
Known-active proofs start unknown in added invocations and can recover after EXEC widening.
Full groups and noncandidate programs retain their generated SPIR-V.

`DS_WHOLE_WAVES=0` diagnoses the unrounded geometry. With an explicit `tr_set`, bit4096
(`NO_WHOLE_WAVES`) controls that policy instead. It participates in the specialization hash.

`rdna::conformance::partial_wave_cases` supplies fourteen cases: wave32 and64, odd two- and
three-dimensional shapes, a partial last wave in a multiwave group, initial store canaries,
EXEC resurrection, last-lane reads, float minima and guest LDS/barriers. Two one-thread
save/restore plus first-active cases must remain unpadded. The interpreter uses the actual
shape. `prism5 --conformance` includes these on the SPIR-V path; direct-MSL cases remain
gated by `BEYOND_MSL`.

The isolated Vulkan test is `gpu::rundispatch::tests::partial_wave_lanes_remain_available`.
Run alone under the GPU lock with `DS_SECTIONS=1`. Both native and portable modes pass.
`partial_wave_shape_race` uses GPU timestamps, fresh pair inputs, cleared outputs and six
measured alternating pairs after warm-up. It retains own-lane and cross-lane results to
prevent dead-code removal. Incorrect unpadded controls are labelled, not accepted as faster
equivalent implementations. These are synthetic correctness and cost checks, not a title
visual or frame-rate result.
