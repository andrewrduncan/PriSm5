# backend-metal: the Metal engine behind gpu-backend's trait

Status: plan (2026-12-20), M5 on main, M6 pending. Replaces the old Metal code in
`crates/backend-metal/src/hal_metal` (written against the Vulkan-shaped `gpu::hal`, kept for
reference until each part has a successor). Measurements behind the choices:
docs/design/metal-native-frontend.md.

## 1. What the trait asks, and how Metal answers

| Trait | Metal |
|---|---|
| `submit(q, WorkList) -> Ticket` | the list recorded into one `MTLCommandBuffer` per list (or per run of lists), committed in queue order; the ticket is the queue's sequence number, signalled on an `MTLSharedEvent` per queue |
| `satisfied(q, Wait)` | reads guest memory (unified memory: the label is where the guest put it); no CPU-side copy to make current |
| `done` / `wait` | the queue's shared event value; `wait` uses `waitUntilSignaledValue` with the timeout |
| `gpu_wrote` / `pending_writer` | ranges written by recorded work, with the ticket that writes them, until done |
| `host_wrote` | marks resources made from that range stale (textures re-uploaded or re-aliased) |
| `mapped` / `unmapping` | guest memory mapped as `MTLBuffer`s with `newBufferWithBytesNoCopy` over the guest's own pages: one address space, no copies |
| `make_current` | nothing for buffers (shared memory); a texture kept in a private layout is written back to guest memory |
| `present(flip, after)` | the display buffer's texture, MetalFX upscale, the `CAMetalLayer` drawable, after `after`'s event |
| `prepare(ProgramRef)` | shader translation ahead of first use, from the Metal shader cache (section 2) |

Unified memory is the Mac's advantage: guest memory and GPU buffers are the same pages, so the
copy machinery a discrete-GPU backend needs (homes, write-backs, mirrors) mostly disappears.

## 2. Shaders: RDNA straight to MSL (new crate `shader-msl`)

Built on the shared `rdna` crate's decoder and analyses, not on its SPIR-V translator (which is
Vulkan's). The main difference from that translator:

- **A wave32 is a SIMD group.** Apple GPUs run 32-wide SIMD groups in lockstep, as RDNA runs a
  wave32. The SPIR-V translator emulates each lane as a wave of one (scalar registers copied per
  lane, cross-lane operations approximated, barriers added around LDS); in MSL a wave maps onto a
  SIMD group: EXEC is a `simd_vote`/ballot mask, scalar registers are uniform values,
  `v_readlane` is `simd_shuffle`, DPP and permlane are `simd_shuffle_*`, LDS is threadgroup memory
  and lanes exchange through it without extra barriers, as on the hardware.
- **wave64** runs as two SIMD groups of 32 with the cross-half operations through threadgroup
  memory (the titles' wave64 programs are the minority; counted per title first).
- Control flow: the program's blocks structured where the analysis proves loops nest; others in a
  dispatcher loop, as today.

Test oracle, in order:
1. `rdna::conformance` cases (hand-written and generated per instruction, with the hardware's
   expected outputs): run on Metal from a test harness (`shader-msl` test binary: compile the MSL,
   dispatch one workgroup, compare with `conformance::check`). Pass count is the progress measure.
2. `rdna::emu` on the titles' own programs (captured dispatches), compared output for output.
3. A title's frames, compared by replay digest with the Vulkan engine's (M0's tools).

## 3. Recording: work lists to command encoders

- One recorder thread per guest queue, as the front end has one walker per queue; lists from
  different queues record in parallel.
- State: a list's nodes carry state versions; the recorder keeps the last pipeline, bindings and
  render pass and diffs versions by group id (`worklist` guarantees an unchanged group keeps its
  id), so an unchanged state costs nothing.
- Render passes: consecutive draws to the same targets stay in one render command encoder; a
  target change, a compute dispatch that reads a target, or a copy ends it.
- Waits: a wait on a label written by recorded work becomes an `MTLEvent` wait between command
  buffers (GPU side), not a CPU stop (mac-requests §5 asks the IR to let the front end walk past
  them).
- Resources: guest buffers are `MTLBuffer` views of guest memory; images are textures created
  per (address, format, size, tiling) and aliased onto guest memory where the layout allows
  (linear), else kept private and detiled on use.

## 4. Order of work

1. **shader-msl, compute**: ALU, scalar ALU, buffer loads and stores, LDS, branches; the
   conformance harness. Measure: conformance cases passing.
2. **backend-metal skeleton**: a `Backend` that takes work lists and completes them (records
   nothing) with real tickets and events. Testable only once the runtime can choose it
   (mac-requests §6); until then by a harness that walks captured command buffers with
   `guest_gpu::walk`.
3. Compute dispatches recorded (first real work); images and samplers in shader-msl.
4. Graphics: vertex/pixel (and primitive/mesh) stages, render passes, blending, depth.
5. Present with MetalFX (from the old `hal_metal::present`/`upscale`).
6. Demon's Souls to gameplay, then frame rate (metal-native-frontend.md's targets).

The old `hal_metal` code is a parts bin for 3-5 (formats, MetalFX, present, the argument buffer
layout measurements), not a base.
