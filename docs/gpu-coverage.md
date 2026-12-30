# PS5 GPU coverage

[Back to the main page](../README.md)

How much of the PS5's GPU PriSm5 handles. The GPU is an AMD RDNA design that AMD's tools call gfx1013. The first part counts shader instructions. The second lists hardware features.

This page says nothing about how well a game runs. For that, see [compatibility](compatibility.md).

Measured 2026-12-16. To measure again, run `cargo test --release -p rdna coverage_report -- --ignored --nocapture` with `RDNACOV_TSV=<file>`, then `tools/update-coverage-docs.py <file>` to refresh the table and the map.

## Shader instructions

![One square for each gfx1013 shader instruction, grouped by encoding and coloured by level. The table below has the same numbers.](rdna-coverage.svg)

The reference has 1561 rows, one for each pair of encoding and opcode. It is made from AMD's machine-readable RDNA1 and RDNA2 instruction lists, plus gfx10 instructions from Mesa's tables. For each row a tool builds a tiny program with just that instruction and tests it at four levels:

| Level | What it means |
|---|---|
| **Decoded** | The decoder reads the instruction back as that encoding and opcode, with a name. |
| **Translated** | The translator turns it into SPIR-V without an error or a warning that the instruction was left out. |
| **Emulated** | PriSm5's own interpreter, used for checking, runs it. Compute only: pixel-stage rows are not counted. |
| **Conformance-tested** | A conformance case checks it against a reference model. |

**Translated is not proof of a correct translation.** Only a conformance test checks the result, and most instructions don't have one yet. The other levels only say where to look first.

| Encoding | What it holds | Rows | Decoded | Translated | Emulated | Conformance-tested |
|---|---|---:|---:|---:|---:|---:|
| sop2 | Scalar, two inputs | 51 | 51 | 51 | 51 | 0 |
| sopk | Scalar with a constant | 27 | 27 | 25 | 26 | 0 |
| sop1 | Scalar, one input | 66 | 66 | 63 | 52 | 1 |
| sopc | Scalar compare | 18 | 18 | 18 | 18 | 1 |
| sopp | Program control | 37 | 37 | 33 | 28 | 3 |
| smem | Scalar memory | 84 | 84 | 20 | 15 | 0 |
| vop2 | Vector, two inputs | 48 | 48 | 47 | 36 | 27 |
| vop1 | Vector, one input | 81 | 81 | 73 | 39 | 26 |
| vopc | Vector compare | 190 | 190 | 154 | 122 | 38 |
| vop3 | Vector, long form | 429 | 429 | 367 | 255 | 65 |
| vop3p | Packed 16-bit vector | 22 | 22 | 22 | 3 | 8 |
| vintrp | Pixel interpolation | 3 | 3 | 3 | n/a | 0 |
| ds | Shared memory (LDS, GDS) | 154 | 154 | 78 | 58 | 1 |
| mubuf | Buffers | 74 | 74 | 69 | 63 | 2 |
| mtbuf | Typed buffers | 16 | 16 | 16 | 16 | 1 |
| mimg | Images | 130 | 130 | 105 | 1 | 0 |
| exp | Exports | 1 | 1 | 1 | n/a | 0 |
| flat | Flat memory | 54 | 54 | 32 | 0 | 0 |
| global | Global memory | 54 | 54 | 49 | 8 | 0 |
| scratch | Scratch memory | 22 | 22 | 22 | 22 | 7 |
| **Total** | | **1561** | **1561** | **1248** | **813 of 1557** | **180** |

Every translated program also passed `spirv-val`, the SPIR-V validator. That shows the SPIR-V is well formed, not that it does the right thing.

Keep in mind:

- **The count assumes a graphics card with the optional features the translator can use**, such as 64-bit float math and 64-bit image atomics. Without them, those instructions are left out.
- **The two ray tracing instructions** are translated as a shader function, not run on the graphics card's ray units (see below).
- **64 image sampling rows translate without their minimum-level clamp.** The translator warns and ignores it.
- **Conformance is counted by use.** Every instruction in a conformance case's program counts, its helper instructions too. All cases pass in the interpreter. They were not run on a GPU for this page.

What is missing, by size:

- 64-bit float math: 85 rows, mostly compares.
- The other shared memory rows: 68, mostly the forms that take their value from shared memory, the less common 64-bit atomics and global wave sync.
- Scalar memory stores and atomics, and scalar scratch access: 64.
- Packed and byte-sized image loads and stores: most of the 25 image rows.
- Flat memory: 22 rows, its 64-bit atomics and 16-bit loads.

## Hardware features

- **Done**: the code handles it and no gap is known.
- **Partial**: it works for what the tested games use, with the gaps named.
- **Missing**: not there, or only answered so that a game can go on.

| Feature | Status | Notes | Where |
|---|---|---|---|
| Wave32 compute | Done | Conformance cases run in waves of 32. | [conformance](../crates/rdna/src/conformance/mod.rs) |
| Wave64 compute | Partial | Conformance cases run in waves of 64 too. Where the host runs 32 lanes at a time, some lane reads in branching code see only half of the wave. The translator warns. | [translate](../crates/rdna/src/translate/mod.rs) |
| Wave64 in vertex and pixel shaders | Partial | Pixel shaders that read other lanes ask the host for groups of 64. Some loops that depend on the whole wave still go wrong. | [translate](../crates/rdna/src/translate/mod.rs), test `wave64_pixel_lane_reads_ask_for_wave_subgroups` |
| NGG vertex shaders | Done | Run as ordinary vertex shaders. | [shaders](../crates/runtime/src/gpu/shaders.rs) |
| NGG shaders that make their own primitives (mesh) | Partial | Run as mesh shaders, for point lists without indices only. Needs `VK_EXT_mesh_shader` on Vulkan; on Metal, an Apple7 GPU or later. | [mesh](../crates/rdna/src/translate/mesh.rs) |
| Hardware tessellation | Partial | The hull stage runs as a compute pass, the domain stage as a mesh shader. Needs `VK_EXT_mesh_shader`. Indirect draws and isolines are skipped; on Metal all draws of patches are. `DS_TESS=0` turns it off. | [tess](../crates/rdna/src/translate/tess.rs), [draw](../crates/runtime/src/gpu/cp.rs) (`draw_tess`) |
| Geometry shaders joined with their vertex shader | Partial | Run as one mesh shader; one compiled as a single program does so for line lists. Needs `VK_EXT_mesh_shader`; without it the vertex half runs alone. `DS_GS_MESH=0` turns it off; on Metal it is off unless `DS_GS_MESH=1` is set, as some games' settings do. | [shaders](../crates/runtime/src/gpu/shaders.rs) (`geometry_stage`) |
| Ray tracing | Partial | Box and triangle tests run as ordinary shader code on the game's own tree. Shaders that call a material function through an address they load from memory skip the call, so those hits come back empty. | [bvh](../crates/rdna/src/translate/bvh.rs) |
| Async compute queues | Partial | Each queue has its own command processor. By default their work shares one host queue with graphics, so it does not overlap as on the console. A second host queue is off by default. | [design](design/async-compute.md) |
| DCC fast clears | Partial | Known clear codes are applied to the image. Other codes are reported and skipped. | [exec](../crates/runtime/src/gpu/exec.rs) (`dcc_clear_color`) |
| CMASK fast clears | Partial | Full clears work. Other codes are reported and skipped. | [images](../crates/runtime/src/gpu/images.rs), test `a_clear_takes_the_words_of_the_target_that_uses_it` |
| HTILE | Partial | Depth and stencil fast clears work, by layout. Other values are reported and not used. | [images](../crates/runtime/src/gpu/images.rs), test `htile_clear_words_by_layout` |
| Tiling modes, 2D | Partial | Linear, and the standard, display, depth and render-target modes listed in the code. The other modes have no layout yet. | [tiling](../crates/runtime/src/gpu/tiling.rs) (`pattern_table`) |
| Tiling modes, 3D | Partial | Linear, standard and thin (display and render-target) layouts, with mips. | [tiling](../crates/runtime/src/gpu/tiling.rs), test `thick_3d_mip_chain` |
| Multisampling (MSAA) | Partial | Drawn with one sample. A resolve is a copy. | [draw](../crates/runtime/src/gpu/exec/draw.rs) (`resolve_msaa`) |
| Occlusion queries | Partial | Always answer "visible", so nothing is hidden by mistake and nothing is saved. | [cp](../crates/runtime/src/gpu/cp.rs) (`Cp::zpass_dump`) |
| Predicated draws | Partial | Values in memory work. Occlusion results always draw. | [cp](../crates/runtime/src/gpu/cp.rs) (`pred_value`) |
| Global data share (GDS) | Partial | Counters, appends and ordered appends work. Global wave sync is ignored. | [mem](../crates/rdna/src/translate/mem.rs) (`gds`) |
| Partly resident textures | Partial | Pages without memory read as zero. Shaders that ask whether a texel was there get no answer. | [ampr](../crates/runtime/src/hle/libs/ampr.rs), [mem](../crates/rdna/src/translate/mem.rs) |
| 64-bit image atomics | Partial | Needs `VK_EXT_shader_image_atomic_int64`. Not on Metal, which has only 64-bit min and max and which SPIRV-Cross writes none of: there they act on the texel's low 32 bits, and 64-bit buffer atomics are a read and a write that other waves can come between. | [mem](../crates/rdna/src/translate/mem.rs), test `image_atomics_64bit_translate` |
| Clip and cull distances | Done | The exports PA_CL_VS_OUT_CNTL names, in vertex and mesh stages. Metal has no cull distance, so there they clip: a triangle that crosses one is cut at the crossing instead of drawn whole. | [export](../crates/rdna/src/translate/mem/export.rs), tests `exported_distances_clip_and_cull`, `clip_distances_in_both_routes` |
| Per-vertex pixel inputs | Done | From the host's barycentrics, or a generated geometry or mesh stage. | [translate](../crates/rdna/src/translate/mod.rs), test `per_vertex_attributes` |

Features that are not in this table have not been checked for this page.
