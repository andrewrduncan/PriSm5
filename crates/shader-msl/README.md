# RDNA shaders to Metal

A plain Rust gfx10-to-MSL translator using the shared RDNA decoder. A wave32
uses one Metal SIMD group. A wave64 uses two SIMD groups of 32 in the same
threadgroup. VGPRs belong to individual lanes. SGPRs, SCC, EXEC and VCC are
uniform within a guest wave.

Wave64 ballots combine the two 32-bit masks through threadgroup memory.
Lane reads and DPP/permlane exchanges use threadgroup memory for wave64.
DS swizzle and bpermute operate within each 32-lane half, following the
emulator. For wave64 branches, the dispatcher selects a common instruction
for the threadgroup. Waves at other PCs participate in collective operations
and barriers with their guest state and memory writes disabled.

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

Each entry in `Msl::images` describes one MIMG instruction, including its PC,
the T#/S# word provenance from `rdna::analysis::Plan`, optional static table
layout and access. The corresponding argument buffer entry consists of five
64-bit Metal resource IDs in order (float, uint, sint texture, mag sampler,
min sampler). The backend supplies the texture matching the descriptor
format and sampler states derived from the S# words. The translated program
continues to execute scalar descriptor loads and uses its SGPRs for
format class, destination selectors, sampler LOD clamps and filter/mip
selection. The two sampler states use the S#'s point or bilinear min/mag
filters with nearest mip selection. MSL implements explicit level selection
and linear blending between levels, including unnormalized coordinates.
Integer textures use integer loads and stores. D16 packs/unpacks two
components per VGPR, and float16 image stores round toward zero.

Supported MIMG instructions are `image_load`, `image_load_mip`,
`image_store`, `image_store_mip`, `image_sample`, `image_sample_l` and
`image_sample_lz` with DIM=2D. A16, D16 sampling, TFE/LWE, other
dimensions/opcodes and dynamically indexed descriptor tables remain
unsupported. See backend-metal's README for supported physical formats,
layouts, filters and the emulator-oracle test coverage.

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
unsupported graphics exports. General wave64 fragment execution is not yet
implemented. Straight-line lane-local wave64 pixel programs can run as
independent SIMD groups; wave-wide observations and mask-dependent scalar
control flow are refused. Custom per-vertex interpolation, pull-model and
line-stipple inputs, clip/cull exports, and the unsupported compute/image
instructions remain out of scope. Oversized runtime mesh allocations emit
no primitives. The triangle NGG input packing needs title capture validation.

The backend's 43 real-GPU raster scenarios cover native mesh/fragment
translation, including both wave widths for lane-local cases, multiple
waves, LDS, explicit primitive export, interpolation, barycentrics,
quad derivatives, MRT/MRTZ, discard and texture sampling.
See backend-metal's README for the register sources and remaining
graphics coverage.

## Current results (2026-12-20)

57 passed, 0 failed, 0 unsupported of 57 on the Metal GPU. Backend-metal additionally
passes 145 image oracle cases using the emitted image resource table.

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

Register pressure is not yet measured. Every thread keeps 128 SGPR and
256 VGPR copies in arrays. Future work should allocate the registers the
program uses and measure the cost of the wave64 dispatcher and exchanges.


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
