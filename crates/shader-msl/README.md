# RDNA compute to Metal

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
LDS transfers, lane reads/writes, swizzles and DPP16. Guest addresses resolve
against two device buffers with a table of 64-bit bases and sizes. Compilation
disables fast math.

Dispatch whole guest waves in a one-dimensional threadgroup.
The Metal SIMD width remains 32. Scratch instructions use a device buffer
at index 4 with a zero-initialized region of `Msl::scratch_bytes_per_lane`
bytes per grid thread. Scratch dword accesses align down and out-of-range
accesses read zero or discard writes.

Run the shared cases on macOS with:

```sh
MSL_REQUIRE_GPU=1 cargo test -q --release -p shader-msl --test conformance -- --nocapture
```

Set `MSL_REQUIRE_GPU=1` to require a Metal device even in a sandbox or headless
environment. Without a device, the harness still enumerates and translates
all cases, reporting translated cases as unrun. `MSL_DUMP_DIR` can point at
an existing directory to inspect emitted Metal source.

## Current results (2026-12-20)

57 passed, 0 failed, 0 unsupported of 57 on the Metal GPU.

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
opcodes, swizzled buffer descriptors, partial workgroups and the full range
of compute launch registers remain to be implemented.

Register pressure is not yet measured. Every thread keeps 128 SGPR and
256 VGPR copies in arrays. Future work should allocate the registers the
program uses and measure the cost of the wave64 dispatcher and exchanges.
