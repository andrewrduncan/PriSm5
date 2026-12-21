# RDNA compute to Metal

A plain Rust gfx10-to-MSL translator using the shared RDNA decoder. A wave32
uses one Metal SIMD group, with per-thread VGPRs and uniform SGPRs, SCC and
EXEC. Comparisons and carry outputs use SIMD ballots. Relative branches use
a program counter dispatcher.

Implemented instruction subsets include scalar moves, logic, arithmetic,
comparisons and EXEC saves, vector integer and f32 arithmetic and comparisons,
raw dword buffer loads and stores (including x2/x3/x4), scalar memory loads,
LDS dword transfers, lane reads/writes and swizzles, packed f16 add/multiply
and min/max. Guest addresses resolve against two device buffers with a table
of 64-bit bases and sizes. Compilation disables fast math.

Run the shared cases on macOS with:

```sh
cargo test -p shader-msl --release -- --nocapture conformance
```

Set `MSL_REQUIRE_GPU=1` to require a Metal device even in a sandbox or headless
environment. Without a device, the harness still enumerates and translates
all cases, reporting translated cases as unrun. `MSL_DUMP_DIR` can point at
an existing directory to inspect emitted Metal source.

## Current results (2026-12-20, Apple M4 Max)

24 passed, 0 failed, 33 unsupported of 57: every wave32 case the translator takes passes on the
GPU. Unsupported: 31 wave64 (among them the generated per-instruction suites `valu f32`,
`valu integer`, `valu 16-bit` and their compares, which hold most of the instruction coverage),
one scratch memory case, one formatted buffer store.

Not yet measured: register pressure. Every thread keeps 128 SGPR and 256 VGPR copies in arrays;
fine for correctness, to become the registers the program uses before titles run on it.

## Next

Wave64 (two SIMD groups through threadgroup memory: it unlocks the generated suites). Extend scalar and vector opcode coverage,
DPP/SDWA/permlane, scratch, formatted memory, packed operations and wave64.
Swizzled buffer descriptors, partial workgroups and the full range of compute
launch registers also remain to be implemented.
