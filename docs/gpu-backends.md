# GPU backends: a neutral GPU layer with Vulkan and Metal behind it

Status: design, not yet implemented (branch `metal`). Last MoltenVK-based macOS state: tag
`macos-moltenvk-final`.

## Why

The runtime calls Vulkan directly from about 60 files (around 3,700 `vk::` references, about 130
distinct entry points). On Linux and Windows that is the native interface. On macOS it meant running
through MoltenVK, which re-translates every call and every shader into Metal. Most macOS rendering
faults came from gaps in that translation, not from Metal:

| Need | MoltenVK | Metal 4 (macOS 26) |
|---|---|---|
| Per-vertex pixel inputs (`PerVertexKHR`; the game interpolates packed attributes itself) | unsupported, approximated | Apple7+: generated mesh shader passing the three vertices' values as per-primitive data, + `[[barycentric_coord]]` (verified exact on M4 Max). Apple10 (M5): `vertex_value<T>` |
| Out-of-range buffer accesses read 0 / drop | no robustBufferAccess2 | bounds in our own shaders (done: `rdna` soft bounds) |
| Large binding tables | 128 textures with push descriptors | argument tables / GPU addresses |
| Partially resident textures and the FE2 sparse buffer mirror | no sparse resources | `MTL4UpdateSparseTextureMappingOperation`, `MTL4UpdateSparseBufferMappingOperation` |
| Explicit hazards (the runtime already records them) | inferred | Metal 4 explicit stage barriers |
| Sampler LOD bias, mirror-clamp, border colours | partial | mirror-clamp and border colours native; LOD bias native on Apple10 only (Apple7-9: applied in the shader) |

The fix is to give the runtime a neutral GPU interface and implement it natively per platform.

## Shape

```
PS5 command processors / exec / images / draw / fe2 / resident ...   (backend-neutral core)
                         │  gpu::hal
           ┌─────────────┴─────────────┐
     hal::vulkan                   hal::metal
   (Linux, Windows)            (macOS 26+, Metal 4)
```

- **Compile-time selection.** `gpu::hal::backend` is `vulkan` on Linux/Windows and `metal` on macOS.
  No trait objects, no runtime dispatch. During bring-up a `moltenvk` cargo feature keeps the Vulkan
  backend buildable on macOS as a reference.
- **The core names no backend types.** Handles, formats, fixed-function enums, bindings, barriers and
  commands are `hal` types. The Vulkan backend's handles are transparent newtypes over `vk` handles,
  so the Linux/Windows build stays byte-for-byte equivalent in what it asks the driver.
- **Persisted keys do not change.** Pipeline keys, the precompile store and pipeline-cache
  fingerprints keep hashing the Vulkan numbering (`hal::Format::to_vk().as_raw()` and so on), so
  existing on-disk caches stay valid on Linux/Windows.
- **Shaders.** The `rdna` translator keeps producing SPIR-V. The Vulkan backend uses it as is. The
  Metal backend converts it to MSL 4 with SPIRV-Cross (in process) and remaps bindings to its own
  table. Where SPIRV-Cross lacks a mapping (per-vertex inputs to `vertex_value`), the translator emits
  a Metal-specific form or the backend rewrites the generated MSL. A direct MSL emitter in `rdna`
  stays an option for later. Measured: 429 of the 430 SPIR-V modules from a title-screen run convert
  and compile under `-std=metal3.2`; the one failure is a generated geometry shader.

## How the runtime uses the GPU (what `hal` must cover)

Summarised from a survey of the current code; line references are to commit `c1ac694`.

**Submission.**
- One serial main queue. Optional copy-only and compute-only queues, already treated as absent when
  missing.
- Timelines: `batches`, `cpu_done` (signalled by the host), `copied`, compute `batches`, `g_progress`.
- Every submit is `vkQueueSubmit2` with timeline waits/signals.
- Batches live in a per-`Exec` slot ring. A completion thread waits on the batch timeline, then
  resets the slot's command pools, descriptor pool and queries.
- One-shot uploads are fenced and waited synchronously.
- Present goes to the main queue after the batch, with binary semaphores around acquire and present.

**Binding.**
- One set per pipeline. It is pushed when it fits `maxPushDescriptors`, otherwise allocated from the
  slot's pool.
- Kinds: storage buffer (most), uniform buffer (SGPR ring), sampled image, storage image, separate
  sampler. Arrays: 64 sampled images, 16 storage-image mips; both use non-uniform indexing.
- Binding numbers are sequential from the translator: vertex/compute stages from 0, pixel stages from
  32.
- `Address` bindings go through buffer device addresses.
- Push constants carry SGPR base offsets: 4 bytes for compute, 8 bytes for VS|FS; internal kernels
  use up to about 40 bytes.

**Pipelines.**
- Compute: one module, entry point `main`, optional 32-wide subgroups.
- Graphics:
  - Stages: VS, an optional generated GS (rect lists, per-vertex) or TCS/TES, an optional FS.
  - No vertex input state; vertices are fetched in the shader.
  - Baked into the pipeline: topology class, depth clamp, attachment formats, blend.
  - 20 dynamic states.
  - Dynamic rendering, no render passes.
- No specialization constants; specialization happens at translation time.
- Caching: `pcache` keeps one `VkPipelineCache` per pipeline plus pipeline binaries. The Metal
  equivalent is `MTLBinaryArchive` / `MTL4Archive`.

**Resources.**
- Buffer memory kinds:
  - device-local, optionally with a GPU address
  - host-visible coherent, persistently mapped
  - BAR
  - upload
  - guest memory imported in place (`hostmem`: udmabuf on Linux, no-copy `MTLBuffer` on macOS)
  - sparse mirror (FE2)
- Images: optimal tiling, 1 sample, 2D/3D, mips/layers, cube-compatible, mutable format.
  - Kept in GENERAL layout apart from transfer and present.
  - Views carry swizzle, aspect, level/layer range, sRGB→UNORM storage remap, optional min LOD.
- Samplers are built straight from S# bits.

**Barriers.**
- 137 call sites: no buffer barriers, no queue-family transfers. Image barriers are used only for
  layout changes.
- Every site is one of a dozen hazard kinds: full, before/after transfer, transfer→transfer, to host,
  compute↔compute/transfer, indirect args, layout change.

**Commands.** The deferred recorder `gpu/vk/defer.rs` (`enum Op`) already lists every command the
runtime records:
- draws, including indirect and indirect-count
- dispatches: plain, base, indirect
- copies, fills, updates, blits and clears
- rendering begin/end and the dynamic state
- timestamps, labels and checkpoints

## The `hal` surface

```rust
// handles (Copy newtypes; Vulkan: transparent over vk handles)
Buffer, Image, ImageView, Sampler, Pipeline, BindLayout, CmdBuf, Timeline, QueryPool

// own enums, with to_vk() tables in the Vulkan backend and to_mtl() in the Metal one
Format, Topology {Point, Line, LineStrip, Tri, TriStrip, TriFan, Patch3}, BlendFactor, BlendOp,
CompareOp, StencilOp, CullMode, FrontFace, Swizzle, AddressMode, Filter, BorderColor,
DescKind {StorageBuf, UniformBuf, SampledImage, StorageImage, Sampler},
MemKind {Device, DeviceAddressed, Host, HostCached, Bar, Upload, GuestImport},
BufUsage, ImageUsage, Stages, Access, Aspects, Layout {Undefined, General, TransferSrc, TransferDst, Present}

// device
caps() -> Caps                      // push_max, subgroup32, per_vertex, sparse_*, device_addresses, ...
create_buffer(size, usage, MemKind) -> (Buffer, Option<*mut u8>, gpu_addr)
import_guest(ptr, size, usage)
create_image / create_view / create_sampler / create_bind_layout
create_compute(&ComputeDesc, &Cache) / create_graphics(&GfxDesc, &Cache)
Timeline: value, wait(v, timeout), host_signal(v)
submit(Queue, &[CmdBuf], waits, signals, fence)
command pools per slot; one_shot(f)

// CmdBuf: the defer::Op set
barrier(src: Stages, dst: Stages, &[MemoryBarrier], &[ImageBarrier]), bind_pipeline, push_bindings, bind_set, push_constants,
begin_rendering / end_rendering, the dynamic-state setters, bind_index_buffer, draw*, dispatch*,
copy_buffer, fill_buffer, update_buffer, copy_buffer_to_image, copy_image_to_buffer, copy_image,
blit_image, clear_color_image, clear_ds_image, clear_attachments, timestamps, labels, checkpoint

// presentation
Presenter::frame(Source { image, format, w, h, hdr })   // swapchain / CAMetalLayer
```

Barriers keep the stage/access form the runtime already writes, over neutral flag sets that hold
exactly the stages and accesses it uses (10 stages, 12 access kinds). Grouping them into named hazard
kinds was considered and rejected: the masks are chosen per site, and a lossy grouping could change
Vulkan behaviour. The Vulkan backend maps each flag one for one. Metal 4 maps stages onto `MTLStages`
for `barrierAfterQueueStages`/`barrierAfterEncoderStages`, or closes an encoder. `Layout` is
meaningful to Vulkan and a no-op on Metal.

## Metal backend design

- **API level:** Metal 4 (argument tables, command allocators and barriers need Apple7; placement
  sparse resources Apple8). `MTL4CommandQueue`, `MTL4CommandBuffer` with `MTL4CommandAllocator` per slot,
  `MTL4ComputeCommandEncoder` (compute and blit), `MTL4RenderCommandEncoder`, `MTL4ArgumentTable`,
  residency sets, `MTL4Compiler`. Minimum: Apple silicon on macOS 26. The game already requires
  Apple silicon (it runs under Rosetta 2).
- **Recording:** `hal::CmdList` (today's `defer::Op` made neutral) is replayed into encoders at submit
  time. Seeing the whole list first lets the backend place encoder boundaries and barriers exactly,
  and avoids encoding on the game's threads.
- **Bindings:** one argument buffer per stage per draw (`gpu::hal::metal::shader`), written
  directly by the CPU: buffers as GPU addresses, textures and samplers as `gpuResourceID`s, 8
  bytes per descriptor. Written that way the members sit in declaration order, not at their
  `[[id]]` (measured), so the layout is the stage's set-0 bindings in binding order, given to
  SPIRV-Cross as ids in that order with every declared resource kept. A vertex/mesh stage and a
  pixel stage declare different resources, hence one buffer each. Push constants go in
  `[[buffer(1)]]` (`setBytes`). Checked against Metal's reflection for every captured stage.
- **Memory:** guest memory is imported as no-copy shared `MTLBuffer`s (unified memory: the GPU uses
  the game's pages in place). Device-local, host and BAR kinds are all shared or private
  `MTLBuffer`s, since Apple silicon has one memory pool.
- **Timelines:** `MTLSharedEvent` (GPU wait/signal, host signal, host wait with timeout).
- **Sparse:** textures and the FE2 mirror use placement heaps with `MTL4UpdateSparse*MappingOperation`
  on the queue. Until then, FE2 runs off (`DS_FE2=0` path).
- **Per-vertex inputs:** `vertex_value<T>` (MSL 4.0) works only on Apple10 GPUs (M5, A19; Metal
  Feature Set Tables, "Access to pre-raster per-vertex values"). On an M4 Max (Apple9) it compiles
  and links but reads zeros. For Apple7-9 the translator generates a mesh shader in place of the
  geometry shader it generates for Vulkan devices without barycentrics: each triangle is emitted
  with its three vertices' values as per-primitive data, and the pixel shader reads those with
  `[[barycentric_coord]]`. Measured on an M4 Max: equal to the hardware's own interpolation within
  1.1e-5 over every covered pixel (the vertex order and the barycentric weights agree).
  SPIRV-Cross already converts `MeshEXT` and `PerPrimitiveEXT` to MSL.
  The mesh stage costs far more than a vertex stage. Where the pixel stage only interpolates what it
  makes of the three vertices' values, triangle lists are drawn by a vertex pipeline whose vertex
  stage gives those results instead (`rdna::translate::corners`; NBA 2K27's crowd). It is made in the
  background once a pipeline has drawn many vertices (`tune metal_quiet`, off by default;
  `DS_METAL_CORNERS=0` keeps the mesh stage). Pixel stages that can't be shown to do only that, strips
  and fans keep the mesh stage.
- **Vertex stages that write memory** run far slower on Apple GPUs, even when the write is never
  reached. The emulator's own page reports are such writes, so the same second pipeline leaves them
  out, and one draw in `tune metal_quiet` still reports.
- **Rect lists:** the generated geometry shader is replaced by expansion in the vertex stage (6
  vertices per rect, the corner derived from `vertex_id`).
- **Triangle fans:** index rewriting at draw time.
- **Present:** `CAMetalLayer` from the SDL3 window (`SDL_Metal_CreateView`).
- **Not available, handled explicitly:**
  - depth bounds test: shader discard (native on Apple10 only)
  - sampler LOD bias: applied in the shader (native on Apple10 only)
  - D24S8: D32S8
  - `NV_shader_subgroup_partitioned`: already optional
  - Apple GPUs time only at encoder boundaries, so per-dispatch timestamps become per-encoder
- **Compiled out at first** (Vulkan-only, stubbed on macOS):
  - upscaling and frame generation (`upscale*`, `upmerge`, `upcomp`)
  - optional user features: `sharpen`, `uiscale`
  - diagnostics and benchmarks: `framewatch`, `pstats`, `nan_probe`, `scatter_check`, `dispbench`,
    `compbench`
  - `reconv`
  - `zk`, which goes with FE2

## Migration order

Every step keeps Linux and Windows building and behaving identically.

Each Vulkan-side step is checked two ways before it lands:
1. Run the same title and gameplay sequence on the rig with the validation layer.
2. Diff the driver-call trace from the deferred recorder against the previous build.

| Step | Change | Notes |
|---|---|---|
| 1 | `gpu/hal/{mod,vulkan}.rs` skeleton | Handle types; renames only |
| 2 | Barriers | The core's barrier sites go through `hal::Cmd::barrier` with neutral stages, accesses and layouts. Optional Vulkan-only modules keep raw Vulkan |
| 3 | Formats and fixed-function enums | `vk_format`, `cb_format`, `ImageKey`, `Target`, topology, blend, compare, sampler and swizzle decoders return `hal` types; persisted keys stay on Vulkan numbering |
| 4 | Bindings | `Bound`/`PushedDesc` hold `hal::Desc`; layout building moves into the backend |
| 5 | `CmdBuf` newtype | Port `exec`, `exec/draw`, `images`, `fe2`, `resident`, `pagetable`, `homes`, `slab` |
| 6 | Resources and memory | Buffer constructors, guest import, images, views, samplers, slab, budget |
| 7 | Submission | Queue, timeline and one-shot work through `hal` |
| 8 | Pipelines and pipeline cache | `GfxDesc`/`ComputeDesc`; `pcache` gets a backend-specific cache context |
| 9 | Presentation | `vk/present.rs` behind `hal::Presenter`; window code leaves `gpu::vk` |
| 10 | Metal backend | Title screen first, then gameplay |

## Branches

- `metal`: this work.
- `linux-perf`: Linux performance work on the current (pre-refactor) structure. It stays separate and
  is ported onto the refactored core once the refactor has caught up.
- `macos`: the MoltenVK bring-up, frozen at `macos-moltenvk-final`.
