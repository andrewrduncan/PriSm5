# backend-metal

The Metal backend: `gpu_backend::Backend` on Apple GPUs. Plan and order of work:
docs/design/backend-metal.md. A workspace member like `backend-amd`: its Metal parts build on
macOS only; on other hosts the crate holds the platform-neutral parts (`cp`, `queue`, `engine`),
which its tests run.

## Layout

| Path | What |
|---|---|
| `src/engine.rs` | `MetalBackend`: the trait; queues by guest queue id; tickets; mappings; status. `MetalHost`: what it asks of the runtime |
| `src/queue.rs` | a thread per guest queue running its work lists in order: GPU spans to a `Gpu`, the command processor's operations between them, waits on memory, completion items |
| `src/cp.rs` | the command processor's own operations (RELEASE_MEM, WRITE_DATA, COPY_DATA, DMA_DATA, GDS, WAIT_REG_MEM), the Vulkan engine's rules |
| `src/metal.rs` | the device, shared guest buffers, compute pipelines and command encoders (macOS) |
| `src/metal/draw.rs` | NGG mesh and pixel pipelines, render pass recording, target transfers and graphics state |
| `src/metal/image.rs` | CPU image/sampler descriptor resolution, resource-ID tables, linear views and private texture transfers |
| `src/tiling.rs`, `src/swizzle_tables.rs` | gfx10 thin 2D layouts and Mesa addrlib swizzle patterns, copied from the runtime |
| `tests/queues.rs` | work lists end to end: labels, items, cross-queue waits, data writes and RDNA compute conformance, image and raster oracles on the real device |
| `legacy/` | the pre-restructuring code (against the Vulkan-shaped `gpu::hal`), not built: parts for present, MetalFX, formats, the argument buffer layout |

## State (2026-12-20)

Buffer-only compute dispatches are recorded through `shader-msl` in one compute encoder per GPU span.
Direct and indirect dispatches use the shader register state of each work node.
Pipelines are cached by program contents, launch configuration and translator version.
Guest mappings are shared no-copy Metal buffers (16 KiB aligned), with a sorted region
table rebuilt on mapping changes. Submitted work retains the resources until the
queue sequence completes. Unaligned mappings and skipped dispatches are counted in status.

The 57 RDNA conformance cases pass end to end through the backend on an Apple M4 Max.
The image oracle in `tests/queues.rs` compares 145 hand-written compute cases
against `rdna::emu` over the same guest addresses and initial arena contents.
These cover:

- 2D loads and stores for R/RG/RGB/RGBA 32-bit uint, sint and float, and R/RG/RGBA
  8-bit unorm, 16-bit unorm and 16-bit float. RGB32 uses an expanded RGBA32
  private texture with the oracle's implicit alpha and a linear 96-bit guest layout.
- D16 loads/stores, destination selectors, out-of-range loads, descriptor
  words in user SGPRs and in pointer/V# tables at nonzero offsets.
- Point/bilinear sampling, repeat, mirrored repeat, edge clamp, normalized
  and unnormalized coordinates, separate min/mag filters, LOD clamps, nearest and linear
  mip selection, mip loads/stores and nonzero base-level views.
- Linear swizzle 0 and thin gfx10 swizzles 1, 2, 5, 6, 9, 10, 17, 18, 21,
  22, 24, 25, 26 and 27 (including cross-block coordinates and a mip tail).
- Image-store writeback and a following buffer-only dispatch reading the
  same guest texel in the same work list. Repeated dispatches refresh
  images after host writes.

Point samples, loads, stores and guest-memory bytes compare exactly.
Bilinear samples of values in [0, 1] allow absolute error at most 1/256
for Metal's fractional filter precision. The emulator environment uses the
shared gfx10 layout address calculation for raw texel reads and writes.

Each image dispatch ends the preceding buffer span before resolving image
descriptors on the CPU. The pipeline reports per-instruction descriptor
provenance from RDNA analysis. The backend resolves the words against
the mapped regions and user SGPRs, caches textures by T# words and mapping
generation and sampler pairs by S# words, and binds a resource-ID argument
buffer at index 5. A single-level linear surface aliases the region's
no-copy Metal buffer when row and offset alignment permit. Other surfaces
use a private texture with a shared staging texture. Before each image
dispatch the CPU detiles guest bytes into staging and Metal blits to the
private texture. Changed texels are copied back immediately after the
dispatch, before subsequent buffer work or ticket completion. This eager
refresh covers host writes without separate dirty-range tracking.
`make_current` synchronizes with active image dispatches and their writeback.

Unsupported image opcodes, dimensions, formats, dynamic descriptor tables,
unresolvable provenance, compressed images, sampler border modes and
anisotropic filters are reported in skipped-dispatch status. Tiled RGB32
and overlapping private image views in one dispatch with writes are also
unsupported. Within-dispatch image/buffer alias coherence and read-after-write
through different texture access bindings are not covered. XOR layout pipe
count follows the runtime's `DS_GPU_PIPES_LOG2` convention (default 4);
the PS5 pipe count remains unverified. The staging transfers are CPU
detile/retile loops and synchronize each image dispatch; GPU layout copies
and range-based staleness/writeback remain optimization work. No title
compute captures have been replayed yet.

The command processor's operations, tickets and waits run in queue order. Running a
title needs the runtime to choose this backend (docs/design/mac-requests.md §1, §6).

## Graphics (step 5a)

The recorder translates the merged ES/GS (NGG) program into a native Metal mesh
function and the PS program into a native fragment function. Mesh threadgroups
contain whole guest waves (32 or 64 lanes, up to 256 threads in a subgroup), with
threadgroup LDS and a common-PC dispatcher for multiple waves. Triangle lists
and strips support direct draws, including index offsets, 16/32-bit index loads
through the region table, base vertex and instancing.

Render passes load and store the guest targets. Linear color attachments use
no-copy buffer texture views when the alignment permits. Other color layouts
and D32F/D16 depth use private textures with CPU staging, including retile and
writeback at pass completion. Metal does not allow buffer-backed depth
textures, including for linear guest depth. The render area is the intersection
of the attachment extents. Consecutive draws to the same physical attachments
share an encoder until a target change, dispatch, CP operation or list end.
Direct read-only image descriptors whose textures are linear views can also
stay inside the pass. Memory-sourced image descriptors, private image uploads
and shader image writes end the pass for synchronization. Image/target feedback
and conflicting cross-stage image writes are refused.

Render pipeline keys include program hashes (with exact program equality on
collisions), export/interpolation specialization, attachment formats, blend
registers and write masks. Depth test/write and comparison states are cached by
DB_DEPTH_CONTROL. The encoder reuses the bound pipeline and depth state, uses
register group identity for unchanged mesh/fragment SGPR bindings, and updates
viewport, scissors, cull, winding, depth bias, clip mode and blend constant
individually when their values change. Region residency and the region table
are bound once per mapping version within the pass. Program bytes are still
decoded and hashed per draw, and pipeline-relevant registers are read per draw.

### Register sources

These rules come from the read-only runtime and guest IR:

| Source | Register rules |
|---|---|
| `runtime/src/gpu/shaders.rs` (`prepare_ngg`, `ngg_spec`, `ps_spec`, `ps_runs`) | ES_PGM_LO/HI for the fused NGG program, GS_RSRC2 and GS_USER_DATA (SGPR 8+), VGT_SHADER_STAGES_EN, PS_PGM_LO/HI and PS_RSRC2/USER_DATA, SPI_PS_IN_CONTROL, INPUT_ADDR, INPUT_CNTL and COL_FORMAT |
| `runtime/src/gpu/exec/draw.rs` (`color_surface`, `depth_surface`, `scissor_of`, `window_transform`, `pos_xform`, `draw_inner`) | CB_COLORn_BASE/INFO/VIEW and ATTRIB2/3 size, depth bases and Z_INFO, primitive types 4 and 6, GE_CNTL subgroup count, target and shader masks, blend functions/factors, depth comparison/test/write, face/cull, viewport transforms, window offsets, scissors and polygon offset |
| `runtime/src/gpu/images.rs` (`cb_host`, `cb_layout`, `comp_swap`) | color format, number type, component swaps and host write masks |
| `runtime/src/gpu/cp.rs` (`direct_args`) and `guest-gpu/src/{ir,registers,worklist}.rs` | draw kind, 16/32-bit index type, index base/count, instance count, and the state version of each work node |
| `rdna/src/translate/{mesh,alu,mem/inputs,mem/export,mem/interp}.rs` | merged wave inputs, GS_ALLOC_REQ M0 counts, packed primitive export, pixel VGPR layout, export and interpolation semantics. The new translator emits MSL directly from the decoder. |

### GPU raster oracles

`tests/queues.rs::mesh_triangle` runs 43 scenarios through real work lists.
All supported cases compare every pixel against the expected triangle/strip
coverage at pixel centers (.5, .5) with D3D top-left fill. Interpolation and
blending allow one UNORM8 LSB for rasterizer rounding. Cases cover wave32 and
wave64 mesh execution, multiple waves, LDS, explicit NGG allocation and
primitive exports, flat/linear/perspective and mixed interpolation, raw
barycentrics, indexed strips and index offsets, instances, screen/clip
positions, depth ordering/writeback (D16, D32F and MRTZ), depth-only draws,
blending, culling and winding, scissor, two and eight MRTs, different extents,
integer targets, compressed exports, masks/load preservation, fragment
position/face/coverage, quad derivatives, image load/sample, discard and tiled
writeback before a following buffer dispatch. The boundary case covers
attachment changes, dispatch and CP ordering. Rectangle lists, MSAA,
tessellation, streamout and legacy VS are checked as counted skips.

Run both crates with `MSL_REQUIRE_GPU=1 cargo test -p shader-msl -p backend-metal`.

### Unsupported and known graphics gaps

- Nontriangle topologies (including rectangles), tessellation, legacy VS,
  streamout, MSAA and alpha-to-coverage, stencil surfaces/exports, primitive
  restart, indirect and multi-draw packets, depth bounds/clear controls, and
  polygon modes outside fill are refused by name in draw status.
- Single-slice, single-level uncompressed CB targets are supported for
  R/RG/RGBA 32-bit uint/sint/float, R/RG/RGBA 8/16-bit UNORM and 16-bit float.
  RGB32 image loading is supported by the image oracle, but the runtime CB
  format table supplies no RGB32 color target. DCC/CMASK/HTILE, array/mip
  views, separate depth read/write bases, and reordered-alpha or
  constant-color blending with software component permutations remain
  unsupported. Metal format or pipeline compilation errors are counted.
- Wave64 fragment shaders that need wave-wide lane exchange or mask-dependent
  scalar flow are unsupported. The supported subset is straight-line
  lane-local execution. Graphics scratch, full custom/16-bit per-vertex
  interpolation, additional position exports (clip/cull distances), and
  unsupported MIMG/opcode subsets are refused.
- The point-list NGG reference in the runtime gives the merged wave counts
  and vertex/instance VGPR rules. Triangle subgroup partitioning and the
  packed initial primitive VGPRs have synthetic raster coverage and still
  need validation against title captures. Mesh allocations above the declared
  output capacity produce no primitives on the GPU, with no per-draw
  diagnostic readback yet.
- Early depth-test side effects, draw-time buffer/attachment aliasing within
  one pass, and the full hardware viewport/clamp and two-sided bias behavior
  remain unverified. The active-render lock currently serializes render spans across queues so
  make_current can wait for their writebacks. Private target transfers eagerly synchronize at encoder
  completion; render passes with CPU descriptor reads or graphics image
  staging may split even with the same targets. No title frames have been
  replayed yet.
- Cached submissions, GPU-side CP ordering and parallel recording remain
  later design steps. See the persistent pipeline archive follow-up below.

## The legacy code: where it came from (runtime/src/...)

| Here | Was |
|---|---|
| legacy/hal_metal/** | gpu/hal/metal/** (`gpu::hal::metal`: backend, capture, device, format, framegen, present, shader, state, store, uiscale, upcomp, upmerge, upscale) |
| legacy/off/* | gpu/off/* (Metal builds' stand-ins for pcache, reconv, pstats, framegen, uiscale, upcomp, upmerge) |
| legacy/present_metal.rs | gpu/present_metal.rs (`gpu::present`'s door to `hal::metal::present`) |
| legacy/defer_metal.rs | the `cfg(gpu_metal) mod metal` of gpu/defer.rs (the recorder's "never claimed" entry points) |

Not moved: `gpu/vk/hostmem/metal.rs` is the Vulkan engine's MoltenVK import path, and `platform/macos/*` belongs to the platform layer (R3, M3).

## What it used from the runtime

These are the `crate::` items its files name. Each must come from a shared crate (`gpu-hal`, `prism-util`, `platform`, `guest-gpu`) or become a parameter of the Backend trait:

- `gpu::hal` types and traits (about 70 uses: Backend, AsRaw, Format, DrawState, BlendState, sampler/state enums, MemoryStats, Translation...) → `gpu-hal`.
- Logging: `info!`, `warn!`, `error!`, `log::thread_name` → `prism-util`.
- `gpu::timeline::{on, host_span}`, `gpu::tune::async_compute`, `gpu::FRAMES`, `jitter` → `prism-util` / front end.
- `gpu::window::{metal_layer_now, OCCLUDED, CLIENT_W, CLIENT_H}` (the window's CAMetalLayer, from platform/unix/window.rs).
- `gpu::upscale::{Tex, status_line, last_eval_ok}`, `gpu::framegen::{present, enabled}`, `gpu::present::SHARPEN`, `dispmode::upscale_output`, `pcsettings::ui_size`, `overlay::layers`.
- `gpu::compile::{driver_permit, big_permit}`, `gpu::shaders::{program_hash, CULL_AS_CLIP, CLIP_DISTANCES}`, `gpu::title_va`, `gpu::images::Target`, `gpu::cp::guest_readable`.
- `platform::sys::physical_memory`, `platform::os::QueryPerformanceCounter`, `thread::movie_playing`.

## What the runtime called in it (removed with the move)

The runtime calls none of this any more, and its `cfg(gpu_metal)` regions are deleted:
- `gpu::present` → `present_metal` (init, active, image, pixels, stats_line, reset_stats, shot_next);
- the exit-time `hal::metal::store::flush_if_open`;
- the control commands `gpucapture`, `mfxsharpen` and `mfxflags`, and the MSL store's stats;
- `resident.rs`'s sparse-mirror functions on Metal;
- `images.rs`'s `create_top_out` (placement-sparse textures), `upscale_tex` and `test_memory`;
- `exec/draw.rs`'s `emit_state` variant;
- `window.rs`'s CAMetalLayer;
- the `FrameGeneration` row in pcsettings;
- `--scatter-check`'s Metal arm;
- the Metal tune defaults: `homes` 0 on Metal (`pre_max` 0 is the default everywhere).

Their last state is commit `ce545baa` on main.

## Recording costs

The recorder binds the cached region table and declares its resources once per
encoder. Compute and graphics caches hash the guest program and compare its
words on a hash match. Mapped immediate CP writes use Metal blits, and interrupt
labels publish from a completion handler. Guest queues can commit successive
buffers without waiting for retirement. Memory-sourced descriptors and the
remaining CPU staging paths still synchronize before reading GPU results.
Status reports those waits, GPU span time, CPU recording and staging costs,
and the label waits in the runtime's packet front end.

## Persistent pipeline archives (mac/recorder, 2026-12-21)

A host can supply `MetalHost::metal_cache_dir()`, or implement
`metal_title_id()` to use `~/Library/Caches/PriSm5/metal/<title>/`.
The backend opens a translator-version subdirectory at startup. The
in-memory caches coalesce concurrent requests for the same pipeline.
Persistent cache keys use SHA-256 over the translator version, program
contents, and launch or graphics pipeline specialization. Changes to
the translator or binding ABI increment `shader_msl::VERSION`. The function
library filename additionally incorporates the emitted source digest.
Graphics state includes both shader programs, interpolation and export
specialization, target formats, blend controls and write masks. The
function library filename is derived from the key. `index.tsv` records
its function names and pipeline descriptor state. Runtime descriptors
are reconstructed from the key's state and resource provenance from
translation. Guest program-base addresses are bound separately.

A title archive holds the Metal binary pipelines. Its individual
`.metallib` files provide the functions necessary to recreate descriptors
without compiling source. The offline Metal toolchain produces these
libraries with MSL 3.0 and disabled fast math. The cache looks for the
installed `metallib` tool and uses its sibling `metal` compiler. Source
and AIR intermediates live in the title cache and are removed after
compilation. The library and archive are both required for a fully
source-free hit. Every pipeline first attempts creation with
`MTLPipelineOptionFailOnBinaryArchiveMiss`. A missing or invalid archive
is replaced by an empty archive. A library that cannot be opened is
rebuilt, with the system's runtime source compiler available as a
fallback when the offline toolchain is unavailable.

On an in-memory cache miss a worker thread translates and creates the
pipeline. The queue waits for it because there is no semantically correct
fallback pipeline for arbitrary guest programs. Skips on actual failures
are counted using the existing draw/dispatch status. The archive is
updated after new compilations, written every 32 additions and flushed
on backend shutdown or drop. The cache uses an exclusive writer lock and
atomic file replacement. An unavailable or locked cache uses the runtime
compiler. Archive mutation is serialized, including across the compiler
workers. Status includes archive hits, misses, addition errors and save
errors when a cache is active.

### Prepare a captured title

Run the local-only ignored capture test with the archive directory set.
The harness enumerates compute launch variants and original paired
graphics pipelines, deduplicates by the persistent key, and excludes
synthetic companion-stage probes. Offline library workers use all
available CPU cores, then native pipeline insertion into the single
archive is serialized. A second pass reopens the archive and requires
binary hits, with library source compilation disabled.

```sh
MSL_REQUIRE_GPU=1 MSL_CAPTURE_ARCHIVE="$HOME/Library/Caches/PriSm5/metal/des" \
  cargo test -p backend-metal --lib des_capture -- --ignored --nocapture
```

The first end-to-end archive trial (translator version 4) built 869
unique pipelines, with all 869 subsequently created from the reopened
archive. Parallel offline library generation took 41.77 s and the full
build took 648.08 s. The binary archive was 365,607,136 bytes. Reopen
creation, including library loading and descriptor construction, took
0.386 ms median, 0.873 ms p90 and 3.068 ms maximum. The original reported
source compilation distribution was 250 ms median, 2,292 ms p90 and
14,632 ms maximum (stage probes). The expanded source scan before trap support compiled
1,789 stage probes with 169 ms median, 1,066 ms p90 and 8,810 ms maximum.
The subsequent warm scan of all 1,790 supported stage probes measured
21 ms median, 631 ms p90 and 6,617 ms maximum.
These populations differ because the archive deduplicates actual
pipelines and excludes synthetic stage probes.

The compute and mesh archive tests use a persisted library and binary
archive and require `FailOnBinaryArchiveMiss` on reopen. The compute test
also verifies the effect of translator-version and specialization changes,
exclusive writers, a missing archive and a corrupt archive. The shader
coverage report in `shader-msl/README.md` lists the remaining translation
limitations. The runtime crate has not been changed to provide title IDs
or to enable stencil surface admission.

### Version-12 archive measurement

The full initial version-12 capture build yielded 980 distinct supported pipeline keys. Offline
library compilation succeeded for all 980 in 46.45 s. The complete
build and serialization took 422.63 s. The binary archive occupies
271,374,704 bytes (259 MiB); with the per-key Metal function libraries
and index, the title-version directory occupies approximately 365 MiB.
Every pipeline passed strict archive reopening. The second, warm build also verified those 980 entries in 2.96 s
before the strict reopen pass. Trap handling subsequently added one
previously unsupported pipeline without changing existing MSL. The
incremental update took 6.37 s. Metal reserialized the reopened archive
to 1,006,911,536 bytes (960 MiB); the title-version directory is about
1.0 GiB. All 981 final indexed descriptors were verified in the warm
preparation run, with 1.41 s for the preparation pass.

| Measurement | Count | Median (ms) | p90 (ms) | Max (ms) |
| --- | ---: | ---: | ---: | ---: |
| Previous source compilation | 1,677 | 250 | 2,292 | 14,632 |
| Expanded source compilation | 1,789 | 169 | 1,066 | 8,810 |
| Final source compilation (warm compiler cache) | 1,790 | 21 | 631 | 6,617 |
| First v4 archive reopen | 869 | 0.386 | 0.873 | 3.068 |
| Initial v12 archive reopen | 980 | 0.312 | 0.647 | 2.894 |
| Final indexed v12 archive reopen | 981 | 0.231 | 0.630 | 3.657 |
| Final indexed v12 repeat verification | 981 | 0.224 | 0.610 | 3.489 |

Reopen timings include library load, function lookup and native
pipeline descriptor construction. The final indexed timing also includes
state-key hashing and resource provenance analysis. The initial opening
of the title archive is outside the per-pipeline timing. Native Metal pipeline insertion
is still serialized after parallel function library generation.

Final `MSL_REQUIRE_GPU=1` validation passed shader-msl's 17 test
functions (57/57 shared conformance cases), backend-metal's 6 unit tests
and 10 integration tests (57/57 shared compute cases, 164 image oracle
cases, 52 raster scenarios, and two work-list archive round trips).
The direct compute and graphics work-list archive checks each verified a
miss on their initial backend instance and an indexed hit on reopening, with
exact guest output in both instances. The crate dependency rules and
`aarch64-unknown-linux-musl` check of both crates passed.

## Presentation (step 6)

`FlipItem` carries the guest address and the registered attribute-set ID.
The host resolves that ID through `MetalHost::metal_display` into a
`DisplaySurface` (format, extent, row pitch and gfx10 swizzle mode).
`MetalHost::metal_layer` supplies its retained CAMetalLayer. The host owns
the window, drawable size and display synchronization setting. The backend
sets the Metal device and switches between BGRA8Unorm/sRGB for SDR and
RGB10A2Unorm/BT.2020 PQ with extended dynamic range for HDR10.
`metal_present_target` accepts a renderable texture for offscreen callers.
Hosts that supply no display attributes retain the original present callback.

A dedicated Metal command queue encodes a shared-event wait for the flip's
ticket. The guest queue signals its event after executing the list, including
any CPU command-processor operations and private render-target writebacks.
The presentation compute kernel reads the mapped guest buffer directly,
using the existing gfx10 layout and swizzle pattern tables to calculate each
texel address. It converts RGBA8/BGRA8 sRGB, B10G11R11 float, and both
A2R10G10B10 and A2B10G10R10 packed HDR10 formats to RGBA16Float.
Display-encoded SDR and PQ values are preserved. The input is spatially
scaled with MetalFX when supported and when the fitted extent grows.
The final draw uses bilinear sampling and preserves aspect ratio with
black bars as needed. The render pipelines and the spatial scaler for the
current extent are cached. Temporal scaling requires the title's motion,
depth and jitter inputs, which the flip interface does not carry.

Drawable acquisition runs on a worker because CAMetalLayer can wait for
a drawable. A busy worker returns Deferred, and Presented indicates an
accepted asynchronous frame. If the layer runs out of drawables after
acceptance, that frame is dropped. The GPU command buffer waits on the
dependency event without a CPU wait on the submitting thread. The
presentation queue is drained during backend shutdown.

### Offscreen GPU checks

- 75 format/layout combinations (five formats across linear and all 14
  supported gfx10 thin tiled modes). Each uses a padded pitch and a
  coordinate-varying pattern. The CPU layout and format reference compares
  every output channel to within one 8-bit UNORM step.
- Packed HDR10 to a shared RGB10A2Unorm target preserves the tested ten-bit
  channel values and two-bit alpha exactly.
- MetalFX spatial scaling of a 64×32 gradient to 128×64 uses the spatial
  scaler and preserves the gradient endpoints and monotonicity within four
  UNORM8 steps.
- A real work list held behind a guest label proves Backend::present
  returns while the ticket is pending. After the label is released, the GPU
  output contains the subsequent guest buffer write.

These tests use texture targets and create no windows. The runtime still
needs to select the backend and supply the registered video-out attributes
and layer. Title gameplay and actual display pacing have not been verified
with the new recorder.

### Compact binary archives

The index now stores the translator/key version on each entry. Existing
unversioned indexes migrate within their version directory. Entries with
stale explicit key versions are discarded. When a previously saved
archive grows or its index is migrated, the saver creates a fresh
MTLBinaryArchive and adds the current indexed compute and mesh descriptors,
using the current archive as the source of native pipeline binaries.
The fresh archive is serialized to a temporary file and atomically renamed
into place before the index is replaced. The existing exclusive writer
lock covers compaction and index updates. Checkpointing remains every
32 additions, with a final save at shutdown.

The local DeS v12 capture build above was rerun with the existing build
step. It compacted the incrementally serialized archive in about four
seconds with all offline libraries reused.

| DeS v12 binary archive | Bytes | MiB | Indexed reopen |
| --- | ---: | ---: | ---: |
| Before compaction | 1,006,911,536 | 960.27 | 981/981 |
| After compaction | 271,507,360 | 258.93 | 981/981 |

The binary archive is approximately 73% smaller. Strict reopening
requires a binary hit for every one of the 981 indexed pipelines. A repeat
build verified the same count and size, with median reopen 0.234 ms,
p90 0.619 ms and maximum 3.473 ms. The incremental archive unit test adds
a second native pipeline, discards a stale-version index entry and verifies
both current entries on strict reopen.

Final validation on Apple M4 Max passed with `MSL_REQUIRE_GPU=1`.
Backend-metal passed nine unit tests and ten integration tests, and
shader-msl passed all 17 conformance test functions (including 57/57
shared RDNA cases). The ignored local capture test passed separately.
The crate dependency rules and the locked `aarch64-unknown-linux-musl`
check of both crates passed.
