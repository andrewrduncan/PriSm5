# RDNA shaders to Metal

A plain Rust gfx10-to-MSL translator using the shared RDNA decoder. A wave32
uses one Metal SIMD group. A wave64 uses two SIMD groups of 32 in the same
threadgroup. VGPRs belong to individual lanes. SGPRs, SCC, EXEC and VCC are
uniform within a guest wave.

Wave64 ballots combine the two 32-bit masks through threadgroup memory.
Lane reads and DPP/permlane exchanges use threadgroup memory for wave64.
DS swizzle and bpermute operate within each 32-lane half, following the
emulator. For wave64 branches, structured blocks and the fallback dispatcher
coordinate collective operations for the threadgroup. Waves at other PCs
participate in collective operations and barriers with their guest state
and memory writes disabled.

Implemented instruction subsets include scalar moves, logic, arithmetic,
comparisons and EXEC saves, vector integer, f32 and 16-bit arithmetic and
comparisons, packed 16-bit arithmetic, raw dword buffer loads and stores
(including x2/x3/x4), formatted buffer loads and stores, scalar memory loads,
LDS transfers, lane reads/writes, swizzles, DPP16 and 2D image loads, stores
and sampling. Guest addresses resolve
through a sorted region table. Compilation disables fast math.

## Dispatch ABI

`translate_dispatch(code, &Launch)` accepts user SGPR count, RSRC1, RSRC2,
guest workgroup dimensions and wave width. The generated kernel takes the
following Metal bindings.

| Index | Contents |
| --- | --- |
| 2 | User SGPR words (up to 16) |
| 3 | Region table, a 64-bit entry count followed by sorted 24-byte entries (guest base, byte size, GPU address) |
| 4 | Zero-initialized scratch, `Msl::scratch_bytes_per_lane` bytes per padded grid thread |
| 5 | Image argument buffer, present when `Msl::images` is nonempty |

Region addresses are Metal 3 device pointers obtained from `MTLBuffer.gpuAddress`.
The encoder declares all referenced guest buffers resident. A binary search
resolves guest addresses, with out-of-range loads returning zero and writes
discarded.

Each entry in `Msl::images` describes one resource-using MIMG instruction,
including its PC and DIM, the T#/S# word provenance from
`rdna::analysis::Plan`, optional table layout and access. A direct or
statically indexed argument buffer entry consists of five
64-bit Metal resource IDs in order (float, uint, sint texture, mag sampler,
min sampler). Dynamically indexed V# tables instead reserve 64 texture IDs
for each numeric class, two sampler IDs, and a GPU address of a metadata
buffer containing a count and eight T# words per entry. The shader matches
its loaded T# against that list. The backend checks the V# bounds, accepts
up to 64 complete descriptors, and declares the textures and metadata
buffer resident. The backend supplies the texture matching the descriptor
format and sampler states derived from the S# words. The translated program
continues to execute scalar descriptor loads and uses its SGPRs for
format class, destination selectors, sampler LOD clamps and filter/mip
selection. The two sampler states use the S#'s point or bilinear min/mag
filters with nearest mip selection. MSL implements explicit level selection
and linear blending between levels, including unnormalized coordinates.
Integer textures use integer loads and stores. D16 packs/unpacks two
components per VGPR, and float16 image stores round toward zero.

Supported MIMG instructions are `image_load`, `image_load_mip`,
`image_store`, `image_store_mip`, `image_sample`, `image_sample_l`,
`image_sample_lz` and `image_sample_d` (except cube gradients) for 1D,
2D, 3D and array/cube forms. The 1D forms use height-one 2D textures.
Cube loads address individual faces as 2D array slices, and cube sampling
uses a cube array, with the guest face coordinate encoding eight values
per cube. The backend currently admits linear single-mip 3D surfaces and
supported thin array slice layouts. `image_get_resinfo` reads dimensions
and levels directly from the T# without binding a Metal texture. A16,
D16 sampling, TFE/LWE, MSAA and other opcodes remain unsupported.
Descriptor tables of unresolved provenance, non-V# layouts and dynamic
samplers remain unsupported.

Dispatch a one-dimensional Metal threadgroup of `Launch::metal_threads()`
threads (rounded up to whole guest waves) in a three-dimensional grid.
The kernel initializes local VGPR thread IDs and enabled workgroup SGPRs from
the guest dimensions and RSRC2. Padded lanes start with EXEC cleared.
The Metal SIMD width remains 32. Scratch dword accesses align down and
out-of-range accesses read zero or discard writes. For GPU-sourced indirect
group counts, `translate_indirect_dispatch` uses zero-initialized lane-private
scratch instead of a grid-sized allocation.

Run the shared cases on macOS with:

```sh
MSL_REQUIRE_GPU=1 cargo test -q --release -p shader-msl --test conformance -- --nocapture
```

Set `MSL_REQUIRE_GPU=1` to require a Metal device even in a sandbox or headless
environment. Without a device, the harness still enumerates and translates
all cases, reporting translated cases as unrun. `MSL_DUMP_DIR` can point at
an existing directory to inspect emitted Metal source.

## Graphics ABI

`translate_graphics(gs, ps, &Graphics)` returns the source and independent
mesh/fragment image binding lists. It uses the same RDNA instruction emitter,
region table and descriptor provenance as compute, generating native Metal
mesh and fragment entry points rather than SPIR-V.

| Binding | Mesh | Fragment |
| --- | --- | --- |
| 2 | GS user SGPRs copied starting at s8 | PS user SGPRs starting at s0 |
| 3 | Region table | Region table |
| 5 | Optional mesh image table | Optional fragment image table |
| 6 | Draw count, subgroup size, topology, index byte size, index guest address, base vertex | Unused |

The mesh entry launches whole guest wave32/wave64 groups, up to 256
threads. It initializes the merged wave counts in s2/s3 and the vertex and
instance inputs in v5/v8. Index loads resolve through the region table.
LDS and cross-half wave64 operations use threadgroup memory. The generated
entry collects position/parameter exports and packed primitive indices,
uses GS_ALLOC_REQ's M0 counts when present, and writes native mesh outputs.
Programs without a primitive export assemble the triangle list/strip from
the draw's input lanes.

The fragment entry lays out its VGPRs from SPI_PS_INPUT_ADDR and enables
values according to SPI_PS_INPUT_ENA. For the usual VINTRP p1/p2 pair, the
host rasterizer interpolates the attribute using the input's PARAM/default
and flat mode from SPI_PS_INPUT_CNTL and the linear/perspective barycentric
source of the VINTRP. Attributes used in both modes get two varyings.
When both sets of raw barycentrics are requested, the mesh carries the
three clip-space W values per primitive and the fragment derives linear
weights from the native perspective weights. Position, front-facing,
single-sample ancillary/coverage values and valid-mask discard are lowered
to their fragment counterparts. DPP quad permutations use quad shuffles.
Color exports support float, integer and compressed FP16/UNORM16/SNORM16/
UINT16/SINT16 outputs and CB component permutations. MRTZ supports depth.
Fragment implicit-LOD sampling uses coordinate derivatives.
A draw with no active pixel program uses an empty native fragment function.

The mesh supports the shared compute instruction subset except scratch and
unsupported graphics exports. For `v_interp_mov_f32`, the mesh writes a
flat per-primitive triple for each requested parameter component. The
fragment reads P0, P10 and P20 as raw vertex values for flat attributes
and differences relative to P0 for interpolated attributes. Custom
interpolation semantics supplied outside SPI_PS_INPUT_CNTL, pull-model
and line-stipple inputs, clip/cull exports, and unsupported compute/image
instructions remain out of scope. Oversized runtime mesh allocations emit
no primitives. The triangle NGG input packing needs title capture validation.

The backend's 50 real-GPU raster scenarios cover native mesh/fragment
translation, including both wave widths for lane-local cases, multiple
waves, LDS, explicit primitive export, interpolation, barycentrics,
quad derivatives, MRT/MRTZ, discard and texture sampling.
See backend-metal's README for the register sources and remaining
graphics coverage.

## Current results (2026-12-20)

57 passed, 0 failed, 0 unsupported of 57 on the Metal GPU. Backend-metal additionally
passes 157 image oracle cases using the emitted image resource table.

| Generated suite | Failing slots | Total slots |
| --- | ---: | ---: |
| VALU f32 | 0 | 375 |
| VALU f32 compares | 0 | 208 |
| VALU integer | 0 | 715 |
| VALU integer compares | 0 | 154 |
| VALU 16-bit | 0 | 711 |
| VALU 16-bit compares | 0 | 72 |
| VALU packed 16-bit | 0 | 288 |

All 20 generated mask cases pass, including wave32, wave64 and multiple
waves per workgroup. The scratch and formatted-store cases also pass.

## Remaining coverage

There are no remaining failures in the shared conformance cases. Formatted
loads and D16 formatted memory have implementation coverage but no dedicated
shared conformance case yet. DPP8, remaining SDWA forms, additional scalar/vector and memory
opcodes, swizzled buffer descriptors and the full range
of compute launch registers remain to be implemented.

Each emitted program declares its statically referenced SGPRs and VGPRs
as individual scalar locals; unused launch register initialization is
removed. Relative register reads retain an indexed bank, bounded by the
highest statically referenced VGPR when no relative write can target other
registers. Unbounded relative writes retain the full architectural bank.
Mask-half selection uses scalar conditional expressions.

Basic-block starts and back edges determine contiguous loop ranges using
the RDNA structured-loop rule. Nested or disjoint single-entry loops are
emitted in address order with guarded blocks and structured loops. Shared
wave execution gates each wave’s guest operations while all threads reach
the threadgroup collectives; loop repetition is decided across the group.
Overlapping or multi-entry loops and computed PC transfers retain the
dispatcher when supported.


## Local Demon's Souls frame coverage

The ignored `backend-metal` test `metal::draw::capture_coverage::des_capture`
reads `~/.cache/PriSm5/des-capture/capture-2600.txt` and its `shaders/`
directory when present. It compiles on the system Metal device using the
runtime's MSL 3.0 compile options and mesh/compute pipeline descriptors.
It prints only aggregate results, instruction feature names, compiler
diagnostic headers and event numbers. The capture and shader binaries
remain local.

```sh
cargo test -p backend-metal --lib des_capture -- --ignored --nocapture
```

The sample contains 702 distinct compute program/launch combinations,
549 mesh programs and 557 fragment programs (1,808 stage programs). The
harness also measures 572 distinct recorded mesh/fragment pipeline
combinations with both original programs. Individual graphics stage
probes use the first recorded use of each address and an empty companion
program so failures in the other stage do not obscure stage coverage.
The pair numbers are additional measurements and are excluded from the
1,808-program total.

The frame text records up to eight pixel interpolation controls and only
color targets enabled in the target mask. Those are the available inputs
to pipeline reconstruction. The shader coverage test omits surface
metadata checks and runtime draw admission checks such as stencil,
tessellation, and primitive topology restrictions. It uses the recorded
PS address even when the runtime would suppress pixel execution.

`MSL_CAPTURE_TRANSLATE_ONLY=1` produces a quick translation-only tally.
The default run compiles synchronously without a deadline. For a bounded
run, set `MSL_CAPTURE_TIMEOUT=5` (seconds per compiler worker, including
worker startup), and optionally run disjoint shards using
`MSL_CAPTURE_SHARD=0/6` through `5/6`. The sharded totals can be summed.
Timeouts are reported as a separate outcome; successful worker timing
excludes the process startup. The baseline used the original translator
with the same capture harness. Subsequent translation-only scans were
used to prioritize the next unsupported instruction while compiler
runs remained outstanding.

Implemented during this investigation:

- Instruction prefetch as a scheduling hint, consistent with the emulator.
- Scalar signed and unsigned bit-field extraction.
- SDWA source and destination selection, signed extension, preserving
  partial destination writes, selected integer/float arithmetic, compares
  and conditional selection.
- Global dword vector loads and stores with scalar or vector address forms.
- Packed f32-to-f16 round-toward-zero conversion and f32 class comparisons.
- Lane-local wave64 pixel M0 writes and uniform scalar loads through VCC.
  General wave64 EXEC and mask-dependent control flow remain unsupported.

Translation-only progression (counts of successful translations, before
Metal library/pipeline compilation):

| Changes through | Compute | Mesh | Fragment | Graphics pairs |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 3 | 0 | 175 | 0 |
| Prefetch | 29 | 0 | 175 | 0 |
| Scalar BFE | 29 | 43 | 175 | 19 |
| M0 | 29 | 43 | 175 | 19 |
| SDWA arithmetic/compare | 40 | 191 | 175 | 162 |
| Global dword memory | 40 | 191 | 175 | 162 |
| SDWA conditional select | 77 | 191 | 175 | 162 |
| Packed half RTZ | 77 | 437 | 175 | 162 |
| Class compare and SDWA truncation | 204 | 437 | 175 | 162 |
| Uniform VCC loads and scalar pointers | 204 | 437 | 175 | 162 |

A supported instruction may expose the next unsupported operation in the
same shader without immediately increasing the success count. Wave64
fragment coverage is now limited primarily by wave-wide scalar mask
operations. The image operations that remain unsupported include texture
dimensions, descriptor provenance, and addressing forms outside the
current 2D image implementation.

### Metal pipeline results

| Stage / distinct use | Total | Baseline compiled | Baseline unsupported | Final compiled | Final unsupported | Final timeout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compute | 702 | 3 | 699 | 168 | 498 | 36 |
| Mesh | 549 | 0 | 549 | 263 | 112 | 174 |
| Fragment | 557 | 175 | 382 | 175 | 382 | 0 |
| **Programs** | **1,808** | **178** | **1,630** | **606** | **992** | **210** |
| Paired graphics pipelines | 572 | 0 | 572 | 162 | 410 | 0 |

Both runs observed zero MSL compile errors and zero pipeline errors.
In the final run 816 stage programs translated successfully (45.1%),
with 606 demonstrably compiled (33.5%, up from 9.8%). The other 210
translations reached the five-second budget before their pipeline
outcome was available. An earlier unbounded run was stopped after
individual compilation attempts occupied the compiler for several
minutes. The final GPU measurement used six concurrent shards and
completed in 288 seconds of wall time.

| Cumulative time (including pair probes) | Baseline | Final |
| --- | ---: | ---: |
| Translation | 0.215 s | 0.674 s |
| Compilation / timeout wait | 0.187 s | 1,270.54 s |
| Slowest translation | 3.415 ms | 6.357 ms |
| Slowest compilation observation | 80.071 ms | 5.093 s (timeout) |

The ten slowest final translations were compute uses at events 3744,
10834, 10159, 1817, 1779, 1820, 10835, 1807, 2731 and 10847, taking
2.74–6.36 ms. The ten longest compilation observations were mesh
timeouts at events 8451, 10012, 8537, 8326, 9013, 8300, 8879, 6768,
8611 and 8287. Those times are lower bounds on compilation latency.

### Remaining top causes

Counts below include the additional graphics pair probes. Each probe
contributes its first failure, so a pair can share a cause with a
stage-only probe. The original three observed causes were
`s_inst_prefetch` (1,409), wave64 pixel `s_inst_prefetch` (776), and
dynamic image descriptor tables (17).

| Cause | Final count |
| --- | ---: |
| Unsupported wave64 pixel `s_mov_b64` | 742 |
| Unsupported `image_sample_lz` | 222 |
| Compiler timeout (5 s) | 210 |
| Unsupported `v_madak_f32` | 60 |
| Unsupported `image_load` | 46 |
| Unsupported `v_cvt_f32_u32` | 43 |
| Unsupported `v_cos_f32` | 41 |
| Unsupported `s_lshl4_add_u32` | 35 |
| Unsupported `v_sin_f32` | 35 |
| Unsupported `v_cvt_pk_u8_f32` | 33 |
| Unsupported wave64 pixel `s_mov_b32` | 24 |
| Unsupported `v_madmk_f32` | 23 |
| Unsupported `v_log_f32` | 21 |
| Dynamic image descriptor table | 17 |
| Unsupported `v_cvt_f32_f16` | 16 |
| Unsupported `image_get_resinfo` | 6 |
| Unsupported `exp` | 4 |
| Unsupported `v_max_u32` | 3 |
| Unsupported wave64 pixel `v_mul_f32` | 3 |
| Unsupported wave64 pixel `v_sub_f32` | 3 |
| Unsupported `buffer_load_ushort` | 2 |
| Unsupported `image_store` | 2 |
| Unsupported wave64 pixel `v_add_u32` | 2 |
| Unsupported `v_rcp_f32` | 2 |
| Unsupported `v_sqrt_f32` | 2 |

GPU regression validation with `MSL_REQUIRE_GPU=1` passed the original
57/57 shader-msl and 57/57 backend compute conformance cases, 145 image
oracle cases, the graphics scenarios, and the new hand-written
instruction checks. The crate-dependency script and
`aarch64-unknown-linux-musl` cargo check for both crates passed.

## Demon's Souls follow-up, mac/recorder

### Wave64 pixel execution

A fragment invocation now holds its own EXEC bit and its own compare/carry
mask bit in the physical position of the Metal SIMD lane (0–31). Scalar
moves, arithmetic and memory accesses continue to use ordinary SGPR values.
Uniform scalar values, including pointers temporarily stored in VCC, are
preserved. EXEC predicates vector writes and fragment exports. The following
are the operation-level guarantees and limitations of this model.

| Operation | Fragment behavior |
| --- | --- |
| Lane-local VALU, compare and carry generation, conditional selects and predicated writes | Exact for the invocation's represented lane bit. Compare/carry replaces both mask words, clearing the unrepresented upper word |
| EXEC and VCC moves, Boolean mask combinations and save/restore | Exact for the invocation's represented bit, including when kept in an ordinary SGPR pair. Masks used as whole numeric values are partial. |
| EXECZ/VCCZ branches and zero flag operands | SIMD-wide vote of the represented bits, so the other guest half is omitted |
| SaveEXEC SCC and SCC from writes to EXEC/VCC | SIMD-wide vote; the other guest half is omitted |
| Other scalar operations on mask values, including SCC, counts and scans | Operate on the locally held bits; mask-derived scalar values and SCC branches can differ across invocations |
| WQM | Quad votes expand the represented EXEC bits; its SCC vote covers the native SIMD group |
| DPP quad permutations, quad swizzle, fragment coordinate derivatives | Quad-local exchange or native derivatives, exact for intact participating quads. Divergent scalar control flow can exclude participating lanes. |
| Nonquad DPP, permlane, read/write lane, readfirstlane and mbcnt | Native 32-lane group only. Guest lane indices 32–63 and cross-half exchange are approximated. |

The harness counts static instruction uses of the approximated wave-wide
operations in successfully translated wave64 fragment probes. It includes
mask reductions, mask-dependent branches, wide scalar logic/arithmetic
and nonquad lane exchange; it conservatively counts wide operations even
when their operands happen to be ordinary uniform values. Each recorded
pair is counted again in the pair row. This is an instruction-use count,
not a count of dynamic executions or incorrectly rendered pixels.

The starting 742 `s_mov_b64` failures concealed further unsupported
instructions, primarily per-vertex interpolation MOV, WQM, and mixed
f16/f32 fused multiply-add. The follow-up added native per-primitive
parameter transport, WQM quad expansion, and mixed FMA with explicit
source half selection and modifiers. GPU raster checks exercise save/restore,
EXECZ, conditional selection, discard, WQM, DPP and quad swizzle in wave64
fragment programs, and raw/relative per-vertex parameters. Arithmetic and
image oracle checks cover the new literal MADs, integer conversions,
trigonometry, logarithm, shift-add, byte packing, half conversion, mixed
FMA, SDWA forms, scalar relative addressing, normalized packing, image
DIMs, resource queries and a dynamically selected V# entry.

### Translation coverage

| Change | Compute | Mesh | Fragment | Programs | Pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous round | 204 | 437 | 175 | 816 | 162 |
| Scalar registers and structured flow | 204 | 437 | 175 | 816 | 162 |
| Wave64 masks and per-vertex MOV, before WQM | 204 | 437 | 178 | 819 | 166 |
| WQM and initial image/ALU extensions | 590 | 538 | 191 | 1,319 | 193 |
| Mixed FMA and additional SDWA | 615 | 540 | 515 | 1,670 | 509 |
| Descriptor tables, gradients and further ALU | 615 | 548 | 515 | 1,678 | 517 |

The last scan has 130 unsupported stage programs and 55 unsupported pairs.
There are 2,343 approximated wave operation uses in successful fragment
translations and 2,344 in pairs. The largest first-failure causes including
pair probes are unsupported exports (69), comparison samples (35),
unresolved dynamic descriptor tables (27), and SDWA fract (18).

### Metal compiler timing

An unbounded run of the starting translator was attempted and had reached
146 successful stage compilations when stopped after more than 19 minutes.
The first structured-flow run was stopped while a compiler invocation had
been running for more than 17 minutes. A later unbounded run also had
multi-minute compiler calls. These are partial observations and cannot be
used as full-corpus distribution measurements.

| Unbounded observations, successful stage programs only | Samples | Median (s) | p90 (s) | Max completed (s) |
| --- | ---: | ---: | ---: | ---: |
| Starting translator | 146 | 0.163 | 6.095 | 454.645 |
| First scalar/structured flow | 9 | 0.410 | 4.637 | 4.637 |
| WQM, image/ALU and mixed FMA snapshot | 16 | 0.617 | 18.391 | 132.149 |

The following bounded measurements use five seconds per worker, including
worker startup. The reported median, p90 and maximum include successful
compilations only. They are censored by the deadline and exclude process
startup; a timeout is a lower bound on the slowest compile latency. The
one-second target has not been achieved.

| Stage | Previous compiled / unsupported / timeout | Item 1 | Item 2 intermediate (before WQM) |
| --- | ---: | ---: | ---: |
| Compute | 168 / 498 / 36 | 184 / 498 / 20 | 183 / 498 / 21 |
| Mesh | 263 / 112 / 174 | 328 / 112 / 109 | 329 / 112 / 108 |
| Fragment | 175 / 382 / 0 | 175 / 382 / 0 | 178 / 379 / 0 |
| **Programs** | **606 / 992 / 210** | **687 / 992 / 129** | **690 / 989 / 129** |
| Pairs | 162 / 410 / 0 | 162 / 410 / 0 | 166 / 406 / 0 |

| Stage | Item 1 median / p90 / max (s) | Item 2 intermediate median / p90 / max (s) |
| --- | ---: | ---: |
| Compute | 0.296 / 2.430 / 4.908 | 0.288 / 2.466 / 4.383 |
| Mesh | 0.002 / 3.184 / 4.942 | 0.002 / 3.321 / 4.918 |
| Fragment | 0.002 / 0.004 / 0.097 | 0.002 / 0.004 / 0.256 |
| Programs | 0.002 / 2.232 / 4.942 | 0.002 / 2.253 / 4.918 |
| Pairs | 0.002 / 0.004 / 1.746 | 0.002 / 0.210 / 4.322 |

The original baseline's bounded run did not record individual successful
compile durations. No median or p90 can be recovered from that run's
aggregate totals. All capture data and aggregate measurement logs remain
local under the existing capture cache and repository `target/`.

The later six-shard snapshot includes WQM, mixed FMA and the initial
DIM/ALU extensions. The final twelve-shard run includes the V# table ABI,
cube arrays, gradients, further ALU instructions and unused launch input
pruning. It overlapped the preceding run and has substantially more host
compiler contention, so its bounded timings are unsuitable for a direct
performance comparison. Both runs reached every recorded probe.

| Stage | Intermediate six-shard compiled / unsupported / timeout / pipeline error | Final twelve-shard compiled / unsupported / timeout / pipeline error |
| --- | ---: | ---: |
| Compute | 447 / 87 / 168 / 0 | 250 / 87 / 365 / 0 |
| Mesh | 330 / 9 / 210 / 0 | 299 / 1 / 249 / 0 |
| Fragment | 513 / 42 / 1 / 1 | 512 / 42 / 2 / 1 |
| **Programs** | **1,290 / 138 / 379 / 1** | **1,061 / 130 / 616 / 1** |
| Pairs | 289 / 63 / 219 / 1 | 258 / 55 / 258 / 1 |

| Stage | Intermediate median / p90 / max (s) | Final twelve-shard median / p90 / max (s) |
| --- | ---: | ---: |
| Compute | 1.082 / 4.429 / 4.934 | 0.460 / 1.187 / 3.546 |
| Mesh | 0.003 / 0.697 / 4.922 | 0.004 / 1.178 / 4.959 |
| Fragment | 0.219 / 1.921 / 4.181 | 0.212 / 1.491 / 4.768 |
| Programs | 0.257 / 3.670 / 4.934 | 0.194 / 1.426 / 4.959 |
| Pairs | 0.004 / 3.732 / 4.861 | 0.005 / 1.393 / 4.896 |

Both observed zero MSL compiler diagnostics. One fragment probe and its
pair were pipeline rejections for the recorded color target format 9/0.
The twelve-shard measurement compiled 924 stage programs in less than one
second. An experiment preventing inlining of the region resolver on four
slow probes gave mixed results (one compute improved from 4.78 to 3.79 s,
while two mesh and one paired probe slowed). The resolver retains normal
compiler inlining.

GPU regression validation with `MSL_REQUIRE_GPU=1` passed both 57-case
compute suites, 157 image oracle cases, 50 graphics scenarios, and the
hand-written instruction and structured-loop checks. The crate dependency
script and `aarch64-unknown-linux-musl` cargo checks of both crates passed.

### Shared formatted buffer operations

The later source-size scan showed that repeated dynamic MUBUF format
switches were dominating some programs. The translator now emits one
format metadata table and shared load/store functions per MSL source
containing dynamic formatted accesses. Typed accesses retain their
known-format specialization. Component loads resolve up to five bytes
instead of resolving each individual bit. A GPU oracle checks dynamically
formatted loads and stores across unsigned, signed, normalized, float,
multicomponent and D16 cases against `rdna::emu`.

| Stage | Source bytes before sharing, median / p90 / max | After sharing, median / p90 / max |
| --- | ---: | ---: |
| Compute | 162,498 / 446,062 / 3,105,123 | 111,119 / 367,442 / 1,762,878 |
| Mesh | 102,524 / 293,773 / 1,133,056 | 29,107 / 66,672 / 271,046 |
| Fragment | 26,202 / 122,049 / 260,155 | 26,264 / 121,991 / 200,804 |
| Graphics pairs | 127,029 / 383,262 / 1,273,620 | 46,559 / 180,961 / 353,542 |

All 1,678 translated stage programs and 517 pairs used structured control
flow in both scans. The fallback remains for irreducible/overlapping
loops. The harness prints these source-size statistics without writing or
printing generated shader text.

Four selected slow probes with the same compiler options gave the
following unbounded successful compile times (seconds). These individual
measurements were made during other compiler activity.

| Stage / event | Before shared format functions | After |
| --- | ---: | ---: |
| Compute 3116 | 4.776 | 3.538 |
| Mesh 7052 | 4.706 | 0.961 |
| Mesh 9068 | 12.457 | 2.025 |
| Graphics pair 8564 | 12.352 | 1.575 |

The pre-compaction isolated rerun was stopped when the source-size scan
identified this opportunity. The final isolated measurement is made with
the shared format functions and complete wave64 mask-word writes.

| Stage | Final compact six-shard compiled / unsupported / timeout / pipeline error | Median / p90 / max successful compile (s) |
| --- | ---: | ---: |
| Compute | 605 / 87 / 10 / 0 | 1.080 / 2.900 / 4.154 |
| Mesh | 548 / 1 / 0 / 0 | 0.002 / 0.428 / 1.592 |
| Fragment | 514 / 42 / 0 / 1 | 0.134 / 0.719 / 1.218 |
| **Programs** | **1,667 / 130 / 10 / 1** | **0.173 / 2.021 / 4.154** |
| Pairs | 516 / 55 / 0 / 1 | 0.196 / 1.051 / 2.353 |

Of the successfully compiled stage programs, 1,332 took less than one
second in this bounded run. The ten timeouts were all compute probes.
There were no Metal source compilation errors. Relative to the previous
round's bounded scan, the final compact run compiled 1,061 additional
programs and recorded 200 fewer timeouts despite the increased translation
coverage. The single pipeline-format rejection is the recorded target
format 9/0, also seen in its pair probe.

The compact unbounded six-shard run completed the full corpus in 224.54 s
of wall clock time. Its successful compiler distribution, without the
five-second deadline, was:

| Stage | Compiled / unsupported / timeout / pipeline error | Median / p90 / max (s) |
| --- | ---: | ---: |
| Compute | 615 / 87 / 0 / 0 | 0.636 / 2.820 / 28.411 |
| Mesh | 548 / 1 / 0 / 0 | 0.0002 / 0.337 / 1.556 |
| Fragment | 514 / 42 / 0 / 1 | 0.0002 / 0.547 / 1.197 |
| **Programs** | **1,677 / 130 / 0 / 1** | **0.090 / 1.647 / 28.411** |
| Pairs | 516 / 55 / 0 / 1 | 0.0003 / 0.705 / 2.270 |

A further control-flow refinement groups consecutive lane-local vector
operations with one stable EXEC guard. Instructions that observe/change
EXEC, write scalar masks or use lane exchange break those groups. This
also removes repeated predication in the very large ALU-heavy compute
programs (one probe has 8,164 decoded instructions). Its source shrank
from 1,762,878 to 1,374,602 bytes and its measured compile from 28.41 to
13.20 s. During this change, changing call-site register allocation
exposed incorrect D16 writes when the shared formatted functions were
explicitly marked `noinline`. The final implementation allows normal
compiler inlining for both format functions; the emulator-oracle checks
and both complete GPU suites pass with this configuration.

| Stage | Final grouped source bytes median / p90 / max |
| --- | ---: |
| Compute | 98,232 / 301,575 / 1,374,879 |
| Mesh | 27,522 / 57,461 / 218,586 |
| Fragment | 24,967 / 107,357 / 172,635 |
| Graphics pairs | 44,244 / 155,198 / 292,911 |

The grouped translation tally remains 1,678 programs and 517 pairs with
zero dispatcher translations. The approximation counts remain 2,343
fragment instruction uses and 2,344 paired uses.

| Stage | Final grouped unbounded compiled / unsupported / timeout / pipeline error | Median / p90 / max (s) |
| --- | ---: | ---: |
| Compute | 615 / 87 / 0 / 0 | 1.270 / 3.163 / 14.632 |
| Mesh | 548 / 1 / 0 / 0 | 0.0003 / 0.448 / 1.603 |
| Fragment | 514 / 42 / 0 / 1 | 0.144 / 0.698 / 1.241 |
| **Programs** | **1,677 / 130 / 0 / 1** | **0.250 / 2.292 / 14.632** |
| Pairs | 516 / 55 / 0 / 1 | 0.172 / 0.909 / 2.321 |

The final grouped run compiled 1,318 stage programs under one second;
359 successful compilations exceeded one second, including ten compute
compilations exceeding five seconds. It ran without deadlines and
concurrently with the remaining unbounded original-translator shards,
so its median and p90 include that host compiler contention. The final
maximum nevertheless fell from 28.41 s in the preceding unbounded run
to 14.63 s. No source compilation errors were observed. The shader-msl
suite now passes all 13 test functions, including the 57/57 shared cases;
backend-metal passes 57/57, 157 image oracle cases and 50 graphics
scenarios with `MSL_REQUIRE_GPU=1`.

### Original translator, recovered unbounded baseline

The original translator was rerun as six unbounded shards. Five finished.
The sixth stopped making progress at compute event 3744. An exact
translation-only event list of that shard matched the 32 previously
finished probes and identified 152 later translated probes, all of which
were compiled independently with no deadlines. This recovered the rest of
the shard without waiting behind the pathological call. Event 3744 still
had no compiler outcome after more than 18 minutes in that invocation
(the original shard's Metal compiler process had consumed 20 minutes 42 s
of CPU time), so it was stopped. The same event compiled in 1.263 s with
the final grouped translator. Thus the original maximum remains censored;
its complete unbounded distribution could not be measured.

| Stage | Original unbounded compiled / unsupported / unresolved / pipeline error | Median / p90 / max completed (s) |
| --- | ---: | ---: |
| Compute | 202 / 498 / 1 / 1 | 0.461 / 5.227 / 502.628 |
| Mesh | 437 / 112 / 0 / 0 | 0.001 / 16.983 / 67.260 |
| Fragment | 175 / 382 / 0 / 0 | 0.0001 / 0.002 / 0.040 |
| **Programs** | **814 / 992 / 1 / 1** | **0.002 / 7.737 / 502.628** |
| Pairs | 162 / 410 / 0 / 0 | 0.0003 / 0.002 / 0.309 |

The original compute pipeline rejection had only Metal's diagnostic
header available. The timings exclude that error and event 3744. Some
baseline shards overlapped the final grouped measurement and independent
recovery workers may have benefited from Metal's compiler cache; the
completed-sample statistics should be interpreted with those conditions
in mind. The original maximum is at least 18 minutes, compared with the
final full-corpus grouped maximum of 14.63 s. The final unbounded scan
compiled 92.75% of the distinct recorded stage programs and 90.21% of the
paired pipelines. The remaining unsupported and rejected programs are
still coverage gaps, and the target of every successful compilation
under one second remains unmet.

## Ahead-of-time follow-up (mac/recorder, 2026-12-21)

The translator ABI version is 12. The backend binds the guest program's
base address as a `constant ulong` at index 7 in each stage. `s_getpc_b64`
returns this address plus the next instruction's byte offset. The address
is a runtime binding, so relocations share pipeline cache entries.

Additional instruction checks exercise SDWA fract, ceil, reciprocal square
root and f32-to-f16 conversion, the four cube-coordinate operations (all
six faces and dominant-axis ties), scalar bit set/clear, paired LDS reads
and writes with both element sizes and ST64 offsets, LDS addition,
unsigned 16-bit buffer loads, buffer OR and unsigned maximum atomics with
returned old values, and the program counter address. The checks use
hand-written programs and exact output words. The graphics stencil test
writes an exported stencil reference with high bits set into a native
Stencil8 attachment and verifies every pixel using a second pass with
stencil comparison. The reference is truncated to eight bits. Backend
stencil surface and test state admission remain separate work.

Comparison samples (`image_sample_c_lz`) evaluate the S# comparison
function for each point tap before interpolation. The image oracle adds
point and bilinear samples, a 2D-array comparison, gather4 LZ with the
RDNA tap order, signed offsets for LZ sampling, and a pointer-based
image descriptor table whose byte extent is inferred from constant
loads by RDNA analysis. Pointer tables still require a finite proven
extent, and the backend checks every entry against guest mappings.

### Capture results

All scans use the local capture and print aggregate measurements only.
The original and final counts use 1,808 distinct stage probes and 572
additional original graphics pairs. Compilation uses MSL 3.0 with fast
math disabled. The expanded scan before trap support completed in six unbounded
shards, with 177.59 seconds for the longest shard. The final warm scan
added the previously unsupported trap program and took 119.80 seconds
for the longest shard. All shards in both scans reported zero source
and pipeline compilation errors.

| Stage | Previous compiled | Final compiled | Final unsupported | Final warm median / p90 / max (s) |
| --- | ---: | ---: | ---: | ---: |
| Compute | 615 | 686 | 16 | 0.212 / 1.020 / 6.617 |
| Mesh | 548 | 548 | 1 | <0.001 / 0.118 / 0.867 |
| Fragment | 514 | 556 | 1 | <0.001 / 0.247 / 0.665 |
| **Programs** | **1,677** | **1,790** | **18** | **0.021 / 0.631 / 6.617** |
| Graphics pairs | 516 | 559 | 13 | <0.001 / 0.287 / 0.994 |

The one recorded pipeline format rejection (9/0) now compiles and has
an exact RGB10A2 raster/writeback check. Stage coverage is 99.00% and
pair coverage is 97.73%. Successful wave64 fragment translations still
contain 2,869 approximated wave-operation uses (2,931 in pairs).

The remaining first-failure counts, including pairs, are listed below.
Pair failures may repeat a stage failure.

| Cause | Previous major counts | Final |
| --- | ---: | ---: |
| Unbounded pointer descriptor tables | 27 | 16 |
| Exports | 69 | 5 |
| `v_interp_mov_f32` | – | 4 |
| `v_interp_p1_f32` | – | 4 |
| `ds_write_addtid_b32` | – | 2 |
| `s_trap` | – | 0 |
| Comparison samples | 35 | 0 |
| SDWA fract | 18 | 0 |

All 16 remaining table failures are two-word pointer tables for which
analysis has no extent, known entry count or record selection. Guessing
a table length would risk binding unrelated memory. The remaining mesh
export probe is POS1, enable mask 4, with miscellaneous outputs enabled
and no clip/cull distances. The capture provides only eight interpolation
controls; pair reconstruction can fail when more controls are required.
Fragment LDS writes remain unsupported. Trap handling follows the RDNA
emulator's no-op behavior and is checked in the smoke program.

### Source compiler investigation

The ten slowest probes in the matched pre-optimization run (events
3138, 3144, 3142, 2344, 2349, 2351, 3146, 2354, 2335 and 3133) contain
5,813–8,170 instructions and 0.98–1.38 MB of emitted MSL. They are
ALU-heavy programs with 1,857–2,284 vector multiplies and hundreds of
fraction, multiply-accumulate and FMA operations. They have zero PC
dispatcher switches, at most one structured guest loop and hundreds
of guest memory loads. Repeated inlining of the region-table binary
search and loop optimization increased native code generation work.
The region resolver is now explicitly `noinline`, and structured guest
loops carry a Clang unroll-disable directive. The GPU conformance suites
and exact raster and image oracles pass with these choices.

| Source compilation scan | Programs | Median / p90 / max (s) |
| --- | ---: | ---: |
| Previous grouped translator | 1,677 | 0.250 / 2.292 / 14.632 |
| Matched coverage before optimization | 1,689 | 0.220 / 1.910 / 21.620 |
| Matched coverage after optimization | 1,689 | 0.158 / 1.223 / 9.245 |
| Expanded coverage before trap support | 1,789 | 0.169 / 1.066 / 8.810 |
| Final warm scan | 1,790 | 0.021 / 0.631 / 6.617 |

The two matched measurements overlapped other Metal compilation work,
including the first archive build. Compiler cache warmth and contention
can affect timing. The final maximum remains above one second. The
final ten slowest probes include eight newly supported programs with
3,064–3,308 instructions, 0.57–0.62 MB of source, three to seven structured
guest loops and 38–44 small switches (including helper and image-format
switches). The other two are the large ALU programs at events 3133 and
3138. No translated capture program uses the PC dispatcher. Pipeline
archive hits remove the native compilation cost from subsequent play.

The initial version-12 title pack built 980 distinct supported capture
pipeline keys in 422.63 seconds, with a 271,374,704-byte binary archive
and 980/980 strict hits after reopening. The incremental update for the
trap program added one pipeline in 6.37 s and the reserialized archive
occupied 1,006,911,536 bytes. All 981 final indexed pipelines reopen
with strict hits, including state-key hashing and resource provenance
analysis in 0.231 ms median, 0.630 ms p90 and 3.657 ms maximum.
A repeat verification measured 0.224, 0.610 and 3.489 ms. See
backend-metal's README for the archive path, preparation command,
function library storage and test results.

Final GPU validation passed all 17 shader-msl test functions (including
57/57 shared cases) and the backend suites with 57/57 compute cases,
164 image oracle cases and 52 graphics scenarios. The backend's two
work-list archive round trips and compute/mesh strict archive tests
passed as well. Both crate checks for `aarch64-unknown-linux-musl` and
`tools/check-crate-deps.py` passed.

### Presentation and compact archive follow-up (mac/recorder)

The Metal backend's presentation compute kernel uses gfx10 layout tables
and an independent format conversion shader, with MetalFX spatial scaling
and an offscreen pixel oracle. The translator version remains 12.
The existing DeS archive build compacted the binary archive from
1,006,911,536 bytes to 271,507,360 bytes, with 981/981 indexed pipelines
passing strict archive reopening. See backend-metal/README.md for the
presentation checks and archive measurements. The 18 remaining unsupported
programs and 13 pairs listed above remain open.
The final GPU-required suite passed all 17 shader-msl test functions
and all 19 backend-metal test functions, with the ignored DeS capture
test passing separately. The dependency check and Linux-target check
of both crates also passed.
