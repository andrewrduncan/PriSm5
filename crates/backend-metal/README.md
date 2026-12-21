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
| `src/metal/image.rs` | CPU image/sampler descriptor resolution, resource-ID tables, linear views and private texture transfers |
| `src/tiling.rs`, `src/swizzle_tables.rs` | gfx10 thin 2D layouts and Mesa addrlib swizzle patterns, copied from the runtime |
| `tests/queues.rs` | work lists end to end: labels, items, cross-queue waits, data writes and RDNA compute conformance on the real device |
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

The command processor's operations, tickets and waits run in queue order. Draws are
counted but remain unrecorded. Next: graphics and present. Running a title needs the
runtime to choose this backend (docs/design/mac-requests.md §1, §6).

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
- the Metal tune defaults: `pre_max` 0 and `homes` 0 on Metal.

Their last state is commit `ce545baa` on main.

## Known costs to remove (step 1 is correctness first)

- Every compute encoder marks every mapped region resident (`useResource` per region per
  dispatch): a residency set made once per mapping change instead.
- The pipeline cache keys on the program's words: key on its hash.
- The command processor's operations still run on the queue thread between GPU spans, each span
  waited for (`waitUntilCompleted`): labels and waits on the GPU (design 3.4).
