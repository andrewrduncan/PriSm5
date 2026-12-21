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
| `tests/queues.rs` | work lists end to end: labels, items, cross-queue waits, data writes and RDNA compute conformance on the real device |
| `legacy/` | the pre-restructuring code (against the Vulkan-shaped `gpu::hal`), not built: parts for present, MetalFX, formats, the argument buffer layout |

## State (2026-12-20)

Compute dispatches are recorded through `shader-msl` in one compute encoder per GPU span.
Direct and indirect dispatches use the shader register state of each work node.
Pipelines are cached by program contents, launch configuration and translator version.
Guest mappings are shared no-copy Metal buffers (16 KiB aligned), with a sorted region
table rebuilt on mapping changes. Submitted work retains the resources until the
queue sequence completes. Unaligned mappings and skipped dispatches are counted in status.

The 57 RDNA conformance cases pass end to end through the backend on an Apple M4 Max.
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
