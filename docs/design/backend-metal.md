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
| `make_current` | serializes with active CPU staging. Writable private textures materialize their results before the queue publishes subsequent labels or retires its ticket |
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

The Demon's Souls measurements (metal-native-frontend.md) decide the shape: the GPU does ~10.4 ms
of work a frame and waits the rest; the CPU's recording is the limit (~2600 draws and ~2000
dispatches at 6-7 us each, ~26 MB of copies, shader preparation ~25% of a draw). The recorder is
built so that most of that cost does not exist, rather than made faster.

### 3.1 Guest memory bound directly

- Every guest mapping is a no-copy `MTLBuffer` over the guest's own pages (unified memory). A
  region table (guest base, size, GPU address), versioned when mappings change, is the only
  binding a program needs: translated programs resolve guest addresses through it, as the
  console's programs use guest addresses.
- No snapshots: the title orders its CPU writes against the GPU with labels, as it must on the
  console. Mappings are released only once the work submitted before their unmapping is done.
- Programs read their own buffer descriptors (V#) from registers and memory on the GPU. The CPU
  touches descriptors only for images and samplers (`MTLTexture`/`MTLSamplerState` by descriptor
  words, cached; written into a per-draw table of resource ids).

### 3.2 State by group id

A work list's state versions share unchanged register groups by id (`guest_gpu::worklist`). The
recorder keeps, per encoder, the group ids it last bound; a draw whose groups are unchanged binds
nothing. Pipelines are cached by (program hashes, the pipeline-relevant register groups' contents
hash), looked up once per group change, not per draw.

### 3.3 Cached submissions (replay)

A title builds nearly the same frame every frame (Demon's Souls: three gameplay frames nearly
identical, ~22 submissions each). With 3.1 and 3.2 a draw's Metal commands do not depend on the
frame's data, only on the list's shape (programs, group ids' contents, draw kinds, targets).
- A run of draws to the same targets is recorded once into an `MTLIndirectCommandBuffer`,
  keyed by a hash of its shape; the next frame's run with the same key replays it
  (`executeCommandsInBuffer`) instead of being re-encoded.
- Anything the title changes between frames stays in guest memory for the GPU to read (counts and
  arguments of indirect draws, constants, descriptors), never baked into the cached commands.
- A key mismatch records normally and replaces the entry; a wrong replay is never chosen.
- Later: a compute pass that writes the indirect command buffers from the guest's packets on the
  GPU (a GPU-side command processor), once the CPU form is measured.

### 3.4 Waits and labels on the GPU

The recorder batches adjacent lists on the guest queue and commits at CPU read boundaries,
completion items, or when the batch ends. Mapped immediate CP writes use staged Metal blits,
ordered with the surrounding encoders. Releases with interrupts publish their value from the
command buffer completion handler. The next buffer waits on a shared event that the handler
signals after publishing the value. Tickets retire in list order, after GPU work, host writes,
and earlier completion items.

Unresolved memory waits use an `MTLSharedEvent` gate. A label observer evaluates the packet's
masked predicate on the guest word after preceding work completes. This also handles labels
written by shaders or the guest CPU, for which the recorder cannot substitute a producer's
ticket. The front end still stops at waits while parsing guest command buffers. GDS, copies
and clock releases continue through the CPU command processor. Memory-sourced descriptors,
CPU metadata expansion, and unsupported GPU layout transfers can still require a CPU barrier.

### 3.5 Submissions in parallel

One recording thread per guest submission (Metal 4 command buffers encode on any thread), committed
in submission order; the state a submission inherits is checked at its turn.

### 3.6 Programs ahead of time

Every program and pipeline a title uses is recorded while it runs; they are translated and
compiled ahead into `MTLBinaryArchive`s kept per title (the title pack), so a run compiles
nothing. Builds of the archives by the OS app's shader step at install.

## 4. Order of work

1. **shader-msl, compute**: done 2026-12-20 (rdna conformance 57 of 57 on the M4 Max).
2. **backend-metal skeleton**: done 2026-12-20 (the trait without drawing: queues, tickets, the
   command processor's operations, waits, completion items).
3. **Recorder step 1** (in progress): compute dispatches with guest memory bound directly (3.1);
   the conformance cases end to end through the backend as work lists.
4. Images and samplers in shader-msl; the titles' own compute programs against `rdna::emu`.
5. Graphics: vertex/pixel (and primitive/mesh) stages, render passes, blending, depth; state by
   group id (3.2).
6. Present with MetalFX (from `legacy/hal_metal/present`, `upscale`).
7. Demon's Souls to gameplay (needs mac-requests.md §1, §2, §6), then frame rate: labels and
   waits on the GPU (3.4), submissions in parallel (3.5), cached submissions (3.3), programs
   ahead of time (3.6), measured one at a time.

The old `hal_metal` code (`legacy/`) is a parts bin for 4-6 (formats, MetalFX, present, the argument buffer
layout measurements), not a base.

## DeS bring-up diagnostics and compression model

Metal records completed and skipped draw and dispatch counts separately. Each skip
increments its first refusal reason. GPU submission failures and mapping errors
have their own counters. The macOS runtime emits the backend status at each
heartbeat and on exit. Compiler failures are counted without reporting generated
shader source.

The ignored local DeS capture test still measures per-program translation and
pipeline compilation. It also checks the recorded targets, texture descriptors,
samplers and overlapping ranges for each draw or dispatch, including repeated uses
of a program. Set `MSL_CAPTURE_ADMISSION_ONLY=1` to run just those checks. A capture
can report several independent reasons for an event. It supplies descriptors and
some registers but lacks live mappings, complete register images, descriptor
provenance for every instruction and metadata contents. Metadata-dependent
events are reported as such. Runtime skip counts remain first-reason counts.

Metal uses native uncompressed color and depth textures for attachments. Guest
memory retains the gfx10 tiled payload. Vulkan's translated path provides the
clear-code semantics in `gpu/exec.rs` and `gpu/images.rs`. The Metal path
materializes a qualified whole-subresource clear in the guest payload before the
texture is uploaded. DCC constant codes specify the clear color directly, and the
register codes require the matching color attachment. HTILE clear words select the
depth and stencil values from the DB registers. After a materialization, Metal
publishes the expanded metadata encoding so a later guest fill of the same value
can be recognized. Ordinary render passes do not recompress or generate HTILE
summaries. Supported single-sample eliminate and decompress packets resolve
pending clears without drawing their packet's geometry.

Whole-subresource expansion supports SW_64KB_R_X DCC mip chains with one
array slice and pipe-aligned SW_64KB_Z_X HTILE with mips and slices. HTILE
uses one metadata block for the mip tail, then stores the remaining mips
from smallest to largest within each slice. A uniform clear of the tail
expands all its mips before marking the shared metadata block expanded.
The resolver checks the live bytes and uses an exact range when the
compatible layouts agree or a matching fill witness identifies the range.
Fill witnesses come from CP DMA fills and the verified flattened-index
buffer-store kernel. They expire with the mapping generation. An expanded
marker across every candidate range also qualifies a read. When one
candidate slice stride divides a verified base fill, its metadata block
size can qualify other HTILE views. Expanded bytes preserve the witness,
and conflicting witnesses disable the inferred block size. [gfx10 AddrLib HTILE layout](https://raw.githubusercontent.com/GPUOpen-Drivers/pal/dev/src/core/imported/addrlib/src/gfx10/gfx10addrlib.cpp)

Matching DCC attachment bindings supply the clear registers and format for
views that reinterpret the same texels. Without a binding, a witnessed
whole-surface fill or a uniform inline clear can still supply the texels.
Read-only views can stage a uniform inline clear directly. A writable view
can materialize the clear when its extent and ownership are established.
For shader-only images with no tracked metadata fill, the resolver uses
the tiled guest payload when metadata is missing or nonuniform. That is
the initial backing upload. A recorded DCC attachment write is tracked against the
data mapping's generation, even after a metadata rebind displaces the
binding. Such allocations still require a matching binding, known clear,
or expanded metadata. Register-coded clears need the corresponding clear
registers. Array DCC, mixed fast-clear states in an attachment,
CMASK/FMASK expansion, MSAA resolves, and guest-visible hierarchical depth
summaries remain unsupported.

Staged read-only image feedback can sample the attachment's contents at a pass
boundary. Direct and writable feedback still require explicit alias handling.
Descriptors that differ only in component selection or minimum LOD share the
same Metal resource when their other view fields agree. Thick SW_64KB_S 3D
textures currently support one mip.

Presentation and screenshots use the last completed color attachment's
packing and swizzle when it matches the display buffer's address, dimensions
and mapping generation. VideoOut still selects the output color space and
supplies the source fallback for buffers without a matching draw. Demon's
Souls registers an 8-bit SDR display and writes packed RGB10A2 in SW_64KB_R_X.

Partially resident read-only texture arrays zero-fill missing planes when
their residency changes. A GPU detile dispatch per mip reads the resident
slice addresses and packs them for Metal blits. Repeated bindings in one
dispatch share the upload. Synchronized descriptor preparation can reuse
the private texture after checking the resident planes, while device-only
preparation records the upload in queue order. In Demon's Souls, one resident layer of a 64-layer
BC1 sRGB array was enough for the Vulkan path, while the recorder's previous
whole-image mapping requirement refused the dispatch.

The image argument table uses integer textures for R8 and RG8 integer
descriptors. Integer stores saturate to the channel width, and ordinary
point-sampled integer textures preserve the integer texel values and T#
component selection. Bink's R8 integer gathers use four nearest taps. Color
gather programs have an updated pipeline index key, so the other pipelines
remain reusable. GPU oracles cover display packing and swizzle, narrow integer
image operations and partially resident BC arrays.

Writable private views compare the coordinates of mips packed in the same tail
block when their addressing matches. Disjoint mip rectangles can run together
while intersecting views still require alias handling. An unbound DCC storage
view can materialize a uniform inline clear when the metadata extent is unique
and no other attachment claims the range.

Staged images use per-queue private textures keyed by the backing mapping
generation and the guest descriptor's format, size, swizzle, mip and slice
selection. Attachments and GPU transfer scratch also reuse bounded caches.
Writable storage images with supported formats can detile and retile on the
GPU even for small views. GPU writeback copies changed texels into the guest
layout. CPU staging handles depth, stencil and formats without a GPU transfer.

On native macOS arm64, the runtime write watch arms the host pages behind
staged read-only views. A write fault opens the 16 KiB page and assigns a
new generation. Protected pages stay readable. Each queue's texture cache
checks the generations of the selected subresources independently.
Kernel reads bracket their destination with a host-write guard so the
kernel can copy into it and the recorder can see the resulting change.
Adjacent selected subresources share a snapshot. After two consecutive
changes, a frequently rewritten texture uploads for eight uses before
trying the watch again. Mapping changes disarm affected pages.
Section-backed ranges with multiple
writable guest views conservatively upload again. Rosetta also uses eager
uploads. Set `DS_METAL_CHECK_WRITE_WATCH=1` to compare full content hashes
on residency hits for diagnosis. Device-only preparation still encodes
detiles in queue order, and known CP, image and attachment writes
invalidate read residency. Writes via shader buffer aliases that the
backend cannot identify remain a separate ownership problem.
Full lazy GPU ownership still requires ways to make private contents
visible to arbitrary guest CPU reads and to order views and buffers over
the same allocation.

Aligned CP memory copies, constant writes and DMA fills are GPU-ordered.
Timestamp release labels use a shared-event signal at the packet position.
The listener publishes the guest word and signals an event that orders
subsequent GPU work. Constant release labels normally use GPU writes, including when their
packets retire an interrupt. Scalar labels embedded in the same page as
their producer packet use the event listener and publish into the CPU
mapping the front end polls. The front end wakes on GPU progress
and polls for direct CPU stores. The runtime front end waits for possible earlier writes on the same queue
before it evaluates a label. It latches the comparison there, and the recorder
consumes that result once even if another writer has already recycled the word.
Work-list clients that send unresolved waits use the recorder's observer and
event. Present items
flush immediately. Interrupt retirement can share a command buffer with
later lists that are ready to record.

Graphics queue 0 writes Demon's Souls' cross-queue words at
`0x7041757e00` and `0x7041757e20` with two-dword `WRITE_DATA` packets
to memory destination 2. The Metal front end checks indirect buffers and
register loads against its own queue's possible shader writes and every
queue's explicit CP writes. Cross-queue shader ordering follows the
guest's synchronization packets. Set `DS_METAL_TRACE_LABEL=7041757e00`
to log both words, the guest submission, front-end waits, encoding,
commit, GPU completion and CPU observation.

Set `DS_METAL_AUDIT_LABELS=1` to look up a stalled wait's address in a bounded
history of queued and encoded CP writes and resolved store ranges from
skipped shaders. A range match identifies a candidate. Shader control
flow, GPU-resolved addresses and CPU stores can require a separate trace.
`DS_METAL_CPU_LABELS=1` uses CPU publication for the remaining short CP writes
to diagnose label visibility.

Single-record indirect draws read the guest record after preceding queue
work completes. They apply the packet's shader register writes and pass the
instance and index ranges to the mesh draw. Render passes bind the parent color, depth, or stencil texture and set the
Metal attachment level and slice or a depth plane for supported 3D color textures. Staging uses the guest layout of the
selected plane, including its position in a shared mip tail. Upload and
writeback touch only that plane. Shader views can stage from a mapping
that covers their selected planes of a larger image. The fragment path
uses native stencil export for supported MRTZ formats.

Dynamic image operations compare the descriptor loaded by the shader with
the descriptors represented in the Metal argument buffer. Pointer tables
use a shader-inferred extent when present and the remaining live mapping
otherwise. The recorder compacts duplicate descriptors and omits entries
with invalid texture types. For a mapping-bounded scan it also ignores other texture dimensions. Bounds are 8,192 candidate records and 64
distinct texture arguments per instruction.


The immutable region table and its resource list are cached by mapping
version. Compute and render encoders can bind the regions with one
`useResources` call. Static image argument tables reuse their resource-ID
contents. Compute and graphics pipeline keys use a program hash and check
the exact words for equality. Status includes cumulative CPU recording
time excluding command buffer waits, pipeline and region table time,
mapping updates, image preparation, staging writeback, and front-end
label waits by queue and guest address. Status reports command-buffer waits
by reason, recorder label waits, and the number and time of image content
checks. Device GPU span times are summed across queues, so overlapping
command buffers can contribute more than once.


### Demon's Souls label measurement

The first `…7e20` wait for value 1 on queue 48, in milliseconds from
queue 0's guest submission. The GPU blit publishes the word, with CPU
observation bounding when the waiting front end could see it.

| Event | b571879e with tracing | Updated recorder |
| --- | ---: | ---: |
| Queue 0 submission entered the runtime | 0 | 0 |
| Queue 48 stopped | 22.349 | 42.407 |
| Queue 0 sealed the producer list | 555.408 | 483.153 |
| Metal commit | 555.645 | 483.888 |
| GPU command buffer end | by 555.776 | 483.959 |
| Queue 48 observed the word | by 555.855 | 485.412 |
| Queue 48 resumed | 555.855 | 485.704 |

Across the first 40 publications per address, the median queue 48
stop-to-resume times went from 705 to 581 ms for `…7e00` and from 644
to 549 ms for `…7e20`. Median commit-to-completion-callback time stayed
around 0.17 ms. The producer still spends most of its time in the
front end on preceding memory and label dependencies.


On the M4 Max, the 15–45 s logo window measured 1.63 flips/s on the
baseline and 1.60 with the updates. The 60–95 s movie window measured
1.29 and 1.43 flips/s, respectively. In that movie window, command
buffers dropped from 312 to 303 per flip and recorder label wait time
dropped from 27.8 to 17.3 ms per flip. Image preparation rose from 99
to 125 ms per flip. Write watching averaged 14,775 faults, 13.8 ms
inside the fault handler and 20.2 ms in snapshots per movie flip.

The normal startup run completed the PlayStation Studios movie and
rendered Bluepoint's logo. A separate run using the title's existing
skip-splash setting passed through Continue Offline and loaded the save.
The HUD rendered over a black scene. That gameplay run presented 13
flips over 60 seconds and then stopped progressing with graphics
queue 0 waiting for `0x721d200230` to become 1. The CPU observed 0.
During the measurement interval the recorder skipped 832 dispatches
and 1,262 draws. Those counts include unsupported dynamic image
descriptor tables and indirect draws, along with depth, stencil,
and render-target cases.

### Demon's Souls follow-up

The recorder audit found a graphics-queue command stream that wrote zero to
an embedded label, issued `RELEASE_MEM` with value one and waited for that
value. The word still read zero after the blit-backed writes. The ordered
CPU publication path now handles embedded scalar labels. A later run using
CPU publication for all scalar writes still stopped with a producer write
submitted to the recorder and waiting to be encoded. The runtime front end
now evaluates each memory wait once in queue order. The final run produced
27 flips in 65 seconds of measurement and was still flipping when the tool
took its final screenshot. The HUD rendered over a black scene.

Counts below are the title's first refusal reason for each work item. The
earlier window covered 60 seconds and 13 flips. The latest covered 65
seconds and 27 flips. Admitting earlier checks can expose later refusals.

| Dispatches | Before | After |
| --- | ---: | ---: |
| **Total** | **832** | **1,487** |
| dynamic image descriptor table | 420 | 783 |
| unmapped image | 162 | 321 |
| DCC image without a color binding or full fill | 109 | 246 |
| mipmapped unmapped DCC metadata | 24 | 54 |
| DCC image clear registers unavailable | 13 | 28 |
| image descriptor table size | 13 | 28 |
| unsupported anisotropic point-tap sampler | 12 | 27 |
| unsupported or unmapped descriptor provenance | 79 | 0 |

| Draws | Before | After |
| --- | ---: | ---: |
| **Total** | **1,262** | **3,157** |
| depth/stencil mip or slice | 0 | 1,175 |
| render target mip or array view | 252 | 852 |
| DCC image without a color binding or full fill | 27 | 518 |
| unmapped graphics program | 84 | 327 |
| unmapped image | 116 | 189 |
| HTILE metadata extent ambiguous | 17 | 80 |
| dynamic image descriptor table | 4 | 12 |
| unmapped DCC metadata | 2 | 4 |
| stencil shader export | 276 | 0 |
| indirect draw | 218 | 0 |
| depth mip or slice | 186 | 0 |
| deferred graphics shader registers | 58 | 0 |
| unsupported or unmapped descriptor provenance | 22 | 0 |

Capture admission counts were identical before and after. Of 4,837
dispatches, 4,750 passed all recorded checks, 87 required DCC metadata and
one had overlapping private image views. Of 6,440 draws, 33 passed all
recorded checks, 6,271 required HTILE metadata, 362 required DCC attachment
metadata and 230 required DCC image metadata. Those categories can overlap.
The capture contains descriptor and register snapshots. It lacks the live
compression metadata needed to establish admission for those events.

The next Metal capture from the pristine save measured 37 flips in 65
seconds, up from 27. Its screenshot still showed the HUD over black. The
reference build rendered the player, the courtyard, and the fire at 26.6
flips/s over its 65-second window. The reference and Metal runs used the
same title settings. The slower Metal run needed additional long presses
to exit the movies. The HUD's souls count differed between screenshots,
so the two frames were taken at different points in the game's simulation.

| First refusal in the 65-second gameplay window | Previous | Attachment and descriptor changes |
| --- | ---: | ---: |
| Draws skipped | 3,157 | 2,814 |
| Depth/stencil mip or slice | 1,175 | 0 |
| Render target mip or array view | 852 | 0 |
| Render target subresource bounds | 0 | 747 |
| DCC image without a color binding or full fill | 518 | 0 |
| Unmapped graphics program | 327 | 311 |
| Unmapped image (draw) | 189 | 67 |
| HTILE metadata extent ambiguous | 80 | 1,253 |
| Dispatches skipped | 1,487 | 2,102 |
| Dynamic image descriptor table | 783 | 0 |
| Image descriptor table span | 0 | 720 |
| Unsupported or unmapped descriptor provenance (dispatch) | 0 | 909 |
| Unmapped image (dispatch) | 321 | 342 |
| DCC image without a color binding or full fill (dispatch) | 246 | 12 |

The G-buffer's color views name a slice even when CB_COLOR_ATTRIB3 reports
one layer. The layer count now grows to include the selected slice.
`DS_METAL_TRACE_PROGRAMS=1` reported four missing NGG program addresses
with runtime shader registrations. A runtime memory probe later read one of
those addresses and an image address missing from Metal. This establishes
live CPU mappings for both addresses at probe time. The source of the gap
in the recorder's mappings needs a map-event trace from the same run.

With the G-buffer layer count corrected, a second 65-second window also
presented 37 flips. The subresource-bounds refusals fell from 747 to zero.
Draw refusals totaled 2,781 and dispatch refusals totaled 1,738. HTILE
extent ambiguity became the main draw refusal at 2,009. The screenshot
still showed a black scene behind the HUD.

An HTILE trace showed a 288 KiB base fill on the 2560×1440 depth surface.
Only the 32 KiB metadata block geometry could account for that extent.
After the resolver expanded the surface, its live bytes no longer matched
the original clear word, and the next pass lost its evidence for the
range. The resolver now accepts the expanded marker as confirmation of
a tracked fill and can reuse a uniquely identified HTILE block size on
later views.

When a registered graphics program is missing from Metal's region table,
the recorder can take a bounded copy of its code through the runtime's
guest-mapping table. Read-only images can also take a guest snapshot for
staging when their selected payload fits within 8 MiB and is currently
CPU-readable. Snapshot textures always upload fresh bytes. Writes still
require a Metal-backed mapping.

The HTILE and snapshot run recorded 66 draw refusals and 350 dispatch
refusals in 65 seconds. No gameplay draw was refused for HTILE extent or an
unmapped program. The sky-colored background and some equipment rendered,
while courtyard geometry remained missing. The title presented 18 flips
in that window.

The mapping trace showed a live batched direct mapping covering the
registered shaders. Older, smaller imports inside the batch were still
present in Metal's index. A lookup after the end of a smaller import
stopped at that import and missed the encompassing batch. A new batch
now removes the imports it covers. Unmapping matches an exact installed
extent because the event carries the current VM epoch.

The remap fix and DCC write-history change left 88 draw refusals and 593
dispatch refusals in the final 60-second window. The window contained 23
flips (0.38 flips/s). A prior run with the remap fix alone recorded 363
draw refusals, including 264 for nonuniform DCC metadata. The final run
had two nonuniform DCC draw refusals. It still showed the player mesh
in a bind pose against a sky-colored background. The courtyard and
animations remained missing.

| First-refusal reason | Previous 65 seconds | Final 60 seconds |
| --- | ---: | ---: |
| Draws skipped | 3,157 | 88 |
| Depth/stencil mip or slice | 1,175 | 0 |
| Render target mip or array view | 852 | 0 |
| DCC image without a color binding or full fill (draw) | 518 | 0 |
| Unmapped graphics program | 327 | 0 |
| Unmapped image (draw) | 189 | 66 |
| HTILE metadata extent ambiguous | 80 | 0 |
| Dispatches skipped | 1,487 | 593 |
| Dynamic image descriptor table | 783 | 0 |
| Image descriptor table span (dispatch) | 0 | 450 |
| Unmapped image (dispatch) | 321 | 44 |
| DCC image without a color binding or full fill (dispatch) | 246 | 0 |

The final run averaged 1.40 flips/s in the logos, 1.45 in the attract
movie and 1.05 in the intro movie over the complete heartbeat intervals
within each phase. Write watch recorded about 11,125 faults per gameplay
flip. The remaining dispatch table refusals lack a usable table bound
within the recorder's scan budget. Ordered label publication and
front-end wait latching still pass their stall regression tests.
