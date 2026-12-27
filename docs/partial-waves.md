# Partial compute waves

A guest compute workgroup can end inside a wave. Its other hardware lanes start outside EXEC,
but scalar code can enable them and cross-lane instructions can read them. Host invocations
must remain available for those lanes.

The SPIR-V translator rounds the physical group to the guest wave width only for partial
compute groups with cross-lane instructions, DPP, or scalar EXEC writes. Selection includes
EXEC restores conservatively. Full groups and programs without those instructions retain
their generated SPIR-V.

The specialization keeps the original group shape. A padded host group is linear; guest
x/y/z IDs are reconstructed from its linear index and the original dimensions. Requested
threads keep their IDs, group numbers, wave count and LDS capacity. Added invocations start
outside EXEC, execute scalar control and barriers, and can be enabled later. Sized-dispatch
bounds also exclude them initially. Exchange storage accounts for the physical group.
Initially-full EXEC optimizations are disabled for padded groups. Pair-wave mode retains its
partial-group refusal; uniform wave64 exchanges can use workgroup memory on wave32 hosts.

`DS_WHOLE_WAVES=0` diagnoses the previous host geometry. With an explicit `tr_set`, bit4096
(`NO_WHOLE_WAVES`) controls that policy instead. The policy affects the specialization hash;
`tr_set` is already serialized with stored specializations.

`rdna::conformance::partial_wave_cases` supplies twelve cases: wave32 and64, odd two- and
three-dimensional shapes, a partial last wave in a multiwave group, initial store canaries,
EXEC resurrection, last-lane reads, a float minimum over every lane, and guest LDS/barriers.
The interpreter uses the actual guest shape. `prism5 --conformance` includes them on the
SPIR-V path; direct-MSL cases remain gated by `BEYOND_MSL`.

The isolated Vulkan test is `gpu::rundispatch::tests::partial_wave_lanes_remain_available`.
Run alone under the GPU lock with `DS_SECTIONS=1`. Disabling padding reproduces the missing-lane
failure. Enabled cases pass with native wave64 support and with `DS_WAVE_SG64=0` forcing its
portable fallback. These are synthetic correctness checks, not a title-specific visual or
performance result.
