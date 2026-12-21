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
shared conformance case yet. DPP8, SDWA, additional scalar/vector and memory
opcodes, swizzled buffer descriptors and the full range
of compute launch registers remain to be implemented.

Register pressure is not yet measured. Every thread keeps 128 SGPR and
256 VGPR copies in arrays. Future work should allocate the registers the
program uses and measure the cost of the wave64 dispatcher and exchanges.
