# backend-metal

The Metal backend for macOS, moved out of `crates/runtime` on 2026-12-20 (ARCH-SPEC.md, step M1 "Metal out"). The workspace excludes this crate (root Cargo.toml), so it is **not built**. The Mac agent owns it from here.

## Where the files came from (runtime/src/...)

| Here | Was |
|---|---|
| src/hal_metal/** | gpu/hal/metal/** (`gpu::hal::metal`: backend, capture, device, format, framegen, present, shader, state, store, uiscale, upcomp, upmerge, upscale) |
| src/off/* | gpu/off/* (Metal builds' stand-ins for pcache, reconv, pstats, framegen, uiscale, upcomp, upmerge) |
| src/present_metal.rs | gpu/present_metal.rs (`gpu::present`'s door to `hal::metal::present`) |
| src/defer_metal.rs | the `cfg(gpu_metal) mod metal` of gpu/defer.rs (the recorder's "never claimed" entry points) |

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
