# Isolated piece races

`DS_PIECE_RACE=1 prism5 --dispatch-bench` runs synthetic compute kernels without a
game. On Linux this mode initializes only logging and the Vulkan device before the
normal application-source requirement. Existing dispatch-bench modes are unchanged.
The entry point and runner are Vulkan-only; no Metal path is added.

The first piece is the page-span predicate. `Relative64` subtracts the page-span
base and compares the unsigned 64-bit offset. `High32` subtracts and compares the
address's high word. Both endpoints must be 4-GiB aligned, checked at compile time.
The CPU oracle uses separate endpoint comparisons, with boundary tests including
high-word underflow and the largest address.

The GPU runner supplies the iteration count, seed and address mask after compilation.
`DS_RACE_ITERS` sets1..16384 iterations (default4096); the run logs this parameter.
`DS_RACE_PIECE=directory` selects the directory limit check; the default is the primary
span check. The former preserves rejection of addresses that wrap a truncated block index.
One group of64 invocations runs four dependent pieces per iteration;64 groups run
four independent chains each. Every final chain value is stored. Each pair shares
fresh runtime inputs. Complete A/B output equality is checked every round; the first
pair has a complete CPU oracle, followed by boundary/scattered CPU checks. Both a
biased128-GiB address range and unrestricted64-bit input are used.

An empty kernel retains the common multiply/add/XOR recurrence using a runtime XOR
value, preventing the affine chain from collapsing. Each individual dispatch first
warms its own pipeline with a different seed and128 times the iteration count. A
transfer fill then resets output sentinels. An execution barrier drains all earlier
work before the start timestamp. The measured dispatch must replace every sentinel
with the expected result. Four warm-up pairs precede20 measured alternating A/B
pairs; the empty kernel is measured before each pair. Times come from Vulkan queries,
using the device's timestamp period. Report dependent time per chain piece and bulk
GPU time divided by all independent pieces separately; neither is an fps estimate.

The wrapper must hold the shared machine/GPU locks and establish an idle machine.
Observe clocks; never request or set them. Enable `DS_PIPELINE_STATS=1` and optionally
`DS_PIPELINE_ISA=all` for driver instruction/register counts and ISA. Preserve raw
rounds, clock observations and spreads outside the repository. A changed result is
not an optimization candidate. The acceptance rule also requires a gain greater
than noise, with at least five alternating pairs ahead throughout or a clearly
smaller spread than the gain. The normal run uses20 pairs.

`DS_RACE_COUNTER_DIR` may point at exactly three local saved compute fixtures, each
`<code-hash>.bin` plus `<code-hash>.spec` (only the serialized spec, excluding the
saved record's checksum). `DS_RACE_COUNTER_OUT` receives their translated SPIR-V.
`DS_RACE_COUNTER_ONLY=1` stops after compiling them and reporting driver statistics.
No fixture is embedded in the repository and no real program is dispatched.

The `cpu_race` and `cpu_word_race` examples isolate CPU covering-range scans and
page-word masks. They use runtime-seeded inputs, dependent/independent queries,
consumed results, an empty query and20 alternating pairs. One non-inlined timing
body receives opaque function pointers, avoiding baseline/candidate specialization.
The word-mask example also includes an identical-code control and an independent
per-bit oracle for every valid interval, including empty and full words. Treat tiny
empty-subtracted residuals cautiously; raw times and paired differences are retained.
Assembly inspection and the identical-code control are required before accepting a
small CPU difference. These examples do not themselves change runtime behavior.

Runtime/diagnostic kernel modules under `rdna/src/kernels/` do not affect the
translator source key, just as bodies in `kernels.rs` already do not. Constants in
`kernels.rs` that translations depend on remain included. Adding the track preserves
the base translator key; a production translation change must still change it.

The first accepted gfx1151 result replaces the primary page-span predicate with
high-word arithmetic. In the four-piece latency loop, driver instructions fall
101→89 with unchanged24 VGPRs; the independent loop falls104→92 with unchanged36
VGPRs. Both input masks lead in every one of20 alternating pairs per mode, with
matching outputs. Dependent net cost is about12.8→9.2ns/piece. The three heaviest
joined saved compute programs retain their allocated VGPR counts; two use fewer
spilled SGPRs. Their total instruction deltas are0,+12,-5, and one static throughput
estimate rises about0.12%, so the countercheck is not a real-program speed claim.
The gfx1201 counterpart and title-level measurements remain outside this result.

On the0.2.7 base16f8e15db,4096-iteration fresh runs confirm both bounds forms in all160
measured pairs. Span dependent cost is12.809→9.165ns/piece; directory cost is
5.539→2.939ns/piece. Directory driver instructions fall91→82 for dependent chains
and95→85 for independent chains; the latter uses36 rather than24 allocated VGPRs,
with no spills. The combined three-program countercheck retains all allocated
VGPR counts and reduces two existing SGPR spill counts94→93 and89→87. A static
throughput estimate rises0.12% in one program; no real-program execution time is
claimed. gfx1201 remains untested here.

`cpu_page_walk_race` places mask alternatives inside a relaxed mark-load and
population-count loop. Per-page oracle checks and an identical-code control
accompany short/long ranges and both query dependencies. The wide-mask alternative
loses every pair in these contexts, so the production mask stays unchanged.
