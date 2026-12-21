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

### Demon's Souls whole-process Time Profiler

The baseline is commit `b12856ce`. A 30-second Time Profiler attach started
after the first image-table span refusals. The game ran from the pristine
save with the title's splash skip and attract timeout launch arguments.
The earlier successful run with the ordinary logo path measured roughly
1.4 flips/s in logos and 1.05–1.45 flips/s in movies. The baseline rerun
measured 23 flips in 65 seconds, including transition into the courtyard.
Its screenshot showed the HUD, equipment and player mesh in bind pose
against a flat sky. The reference replay rendered the courtyard masonry,
props, fire and posed player at 31.2 flips/s on this run. The two screenshots
differed in simulation time.

Time Profiler reported 232.36 s of sample weight on game threads (90.6%),
20.32 s on Metal recorders and GPU front ends (7.9%), and 3.90 s elsewhere
(1.5%). Samples are per thread. Annotation of wait syscalls and sums across
queues cannot be used to reconstruct a serial critical path. The graphics
recorder alone accounted for 12.49 s of sample weight. The dominant game
samples were in a small cluster of instructions on the BPE job workers.
The local translation PC map placed sites accounting for 64.14% of game
leaf weight in the worker job-take routine. Site labels below number distinct PCs by sample weight in each
trace.

| Rank | Game threads, leaf sample | Weight | GPU queue threads, leaf sample | Weight |
| ---: | --- | ---: | --- | ---: |
| 1 | Guest site 1 | 13.89% | `CopyImage::transfer` | 34.29% |
| 2 | Guest site 2 | 10.17% | `__psynch_cvwait` | 27.56% |
| 3 | Guest site 3 | 8.13% | Deduplicated symbol | 4.23% |
| 4 | Guest site 4 | 5.97% | AGX compressed-region transfer, format 16 | 2.99% |
| 5 | Guest site 5 | 5.42% | `__psynch_mutexwait` | 2.63% |
| 6 | Guest site 6 | 4.63% | `_platform_memmove` | 2.45% |
| 7 | Guest site 7 | 4.31% | `mach_msg2_trap` | 1.85% |
| 8 | Guest site 8 | 4.02% | `ioGPUResourceListAddHashValue` | 1.64% |
| 9 | Guest site 9 | 4.01% | AGX compressed-region transfer, format 0 | 1.58% |
| 10 | `recomp::interp::exec` | 2.86% | `_sigtramp` | 1.32% |
| 11 | Guest site 10 | 1.97% | `__mprotect` | 1.01% |
| 12 | Guest site 11 | 1.34% | AGX compressed-region transfer, format 16, second specialization | 0.98% |
| 13 | Guest site 12 | 1.25% | `__bzero` | 0.81% |
| 14 | Guest site 13 | 1.22% | `AGX::ContextCommon::useResourcesCommon` | 0.80% |
| 15 | Guest site 14 | 1.12% | `mach_absolute_time` | 0.72% |

The other-thread group was chiefly the Metal driver's command queue submit
work loop. Its top leaf percentages were `iokit_user_client_trap` (62.97%),
`__open` (5.28%), `start_wqthread` (4.97%), `__semwait_signal` (3.64%),
`mach_msg2_trap` (3.25%), `objc_release` (2.26%), `__psynch_cvbroad` (2.15%),
`stat` (1.56%), `semaphore_wait_trap` (0.90%), `kevent_id` (0.77%),
`__kdebug_trace64` (0.36%), `close` (0.28%), `__psynch_cvwait` (0.26%),
`objc_msgSend` (0.23%), and `fstat` (0.23%).

The nearest complete 30-second heartbeat window had eight flips. Per flip,
the recorder accumulated 2,536 ms outside command-buffer waits, including
827 ms in image preparation, 806 ms in CPU staging writeback, 299 ms in
pipeline work, 0.12 ms in region tables, and less than 0.13 ms each in
mapping updates and the render lock. Command buffers reported 1,086
aggregate GPU ms per flip. Recorder command-buffer waits added 817 ms per
flip across queues, led by attachment CPU writeback (656 ms), compute
descriptor preparation (63 ms), DCC color resolve (49 ms), HTILE resolve
(32 ms), metadata fills (9.5 ms), cold DCC validation (6.1 ms), draw
image writeback (0.9 ms), and indirect arguments (0.4 ms). Front-end waits
totaled 277 waits and 26,036 aggregate ms per flip. Write watch recorded
11,610 faults per flip and spent 45 ms arming pages and 31 ms recovering
faults per flip.

The recorder's largest sampled hotspot came from depth and stencil
attachments using CPU detile and writeback at render pass boundaries. The
same GPU detile, buffer-to-texture blit and selective writeback used for
color can preserve these standalone depth and stencil formats. This
removes their CPU transfer and its command-buffer wait.

Dynamic image tables now use descriptor snapshots keyed by their resolved
range, layout, image dimension and guest mapping generation. Explicitly
sized tables use their descriptor or shader-inferred extent. Pointer-only
lists use the contiguous valid T# prefix used by the reference resolver.
Write watch checks a cached snapshot before reuse. The scan arms pages
before reading and only publishes a snapshot when those generations
predate the scan. Remapping and known memory writes invalidate snapshots.
Metal descriptor metadata buffers and argument buffers are reused.

When image backing without DCC spans several mappings or has holes inside a
plane, the detile and retile shader resolves each tiled element through a
mapping table. Unmapped elements read zero and writes affect only resident
elements. A GPU oracle checks both halves of this transfer. Fully unmapped
images and unresolved DCC compression still fail preparation.

The first modified run collected 13 flips in 65 seconds. Its screenshot
still showed the bind pose, equipment, background and HUD. The freeze
sample showed a queue joining a compiler worker, including
`Archive::compute` inside Metal's compute pipeline creation and
`Archive::libraries` waiting for the compiler tools. The 30-second
Time Profiler window fell in that pause, when guest workers contributed
96.4% of sample weight and GPU queue threads contributed 3.3%. The
attachment CPU writeback counter stayed at zero during this run. The
pipeline timer gained about 52 seconds after the title reached its
courtyard workload, so the cold run's flip rate includes pipeline
creation that the warmed baseline had already cached.

The reference startup log showed the title pack's translated worker sleep
patches active. This Metal build had translated the title without applying
the pack. The macOS Arm64 Metal runtime now activates its verified idle
and work sites and routes them through the existing idle-worker policy.
The patch configuration participates in the translation cache key. The
reference also loads additional title hooks, including CPU waits before
reading GPU-produced visibility masks. Those waits target the reference
backend's global ticket. The Metal recorder tracks independent queue
tickets, so the presence of those reference hooks is a separate variable
in the scene comparison.

A follow-up with the first pipelines warmed reached 25 flips in the first
steady 60 seconds of gameplay, before later cold pipelines interrupted
it. The equivalent baseline window had 20 flips. These are the recorder
changes before enabling translated worker backoff.

| 60-second window | Baseline | Recorder changes |
| --- | ---: | ---: |
| Flips/s | 0.333 | 0.417 |
| Draw skips | 75 | 93 |
| Dispatch skips | 533 | 161 |
| Image table scan-budget skips, draws / dispatches | 4 / 444 | 0 / 0 |
| Unmapped image skips, draws / dispatches | 61 / 0 | 77 / 0 |
| Recorder elapsed ms/flip excluding command-buffer waits | 1,934 | 886 |
| Pipeline ms/flip | 256 | 216 |
| Image preparation ms/flip | 616 | 233 |
| CPU staging writeback ms/flip | 566 | 0 |
| Command-buffer waits / flip | 124 | 134 |
| Command-buffer wait ms/flip | 586 | 441 |
| Attachment CPU writeback wait ms/flip | 440 | 0 |
| Aggregate GPU command-buffer ms/flip | 915 | 1,162 |
| Front-end label waits / flip | 271 | 281 |
| Aggregate front-end label wait ms/flip | 21,185 | 15,987 |
| Write-watch faults / flip | 11,363 | 11,319 |

The follow-up's largest recorder waits per flip were compute descriptor
preparation (189 ms), HTILE expansion (126 ms), DCC color resolve
(103 ms), metadata fills (15.7 ms), indirect arguments (4.2 ms), cold
descriptor validation (2.0 ms), and CPU image writeback (0.9 ms).
Mipmapped DCC storage clears without a verified metadata fill accounted
for 75 of its dispatch skips.

### After GPU attachment transfers and worker backoff

A second 30-second Time Profiler attach after the recorder and worker
changes captured the title in gameplay. Game threads contributed 31.37 s
of sample weight (72.4%), GPU queue threads 7.63 s (17.6%), and other
threads 4.36 s (10.1%). The workers' baseline job-take cluster no longer
dominated individual samples. The run entered a higher-cost scene phase
during the trace, so this is a profile of that phase rather than a
steady-state throughput comparison.

| Rank | Game threads, leaf sample | Weight | GPU queue threads, leaf sample | Weight |
| ---: | --- | ---: | --- | ---: |
| 1 | Guest site 1 | 14.85% | `__psynch_cvwait` | 40.55% |
| 2 | Guest site 2 | 4.47% | `mach_msg2_trap` | 10.36% |
| 3 | Guest site 3 | 4.31% | `__psynch_mutexwait` | 6.78% |
| 4 | Guest site 4 | 4.24% | `mach_absolute_time` | 4.46% |
| 5 | `__semwait_signal` | 3.54% | `_platform_memmove` | 2.45% |
| 6 | `mach_msg2_trap` | 1.80% | `__psynch_mutexdrop` | 1.69% |
| 7 | Guest site 5 | 1.04% | `AGX::ResourceGroupUsage::setAndBindResource` | 1.53% |
| 8 | `spatial::Renderer::render` | 0.96% | `AGX::PassiveResourceGroupUsage::bindPassiveResource` | 1.42% |
| 9 | Guest site 6 | 0.95% | `agxsTwiddleAddressCommon` | 1.23% |
| 10 | Guest site 7 | 0.75% | `iokit_user_client_trap` | 1.22% |
| 11 | Guest site 8 | 0.72% | `IOGPUResourceListAddResource` | 1.21% |
| 12 | Guest site 9 | 0.65% | `ioGPUResourceListAddHashValue` | 1.10% |
| 13 | Guest site 10 | 0.55% | AGX compressed-region transfer, format 16 | 1.08% |
| 14 | Guest site 11 | 0.53% | `Condvar::wait_timeout` | 0.98% |
| 15 | Guest site 12 | 0.51% | `__mprotect` | 0.97% |

Other-thread leaf percentages were `iokit_user_client_trap` (71.65%),
`objc_release` (4.36%), `__open` (3.03%), `start_wqthread` (2.06%),
`miniz_oxide::deflate::core::compress_inner` (2.00%), `__posix_spawn`
(1.63%), `__semwait_signal` (1.51%), `__psynch_cvbroad` (1.01%), `stat`
(0.94%), `mach_msg2_trap` (0.89%), `_platform_memmove` (0.48%),
`semaphore_wait_trap` (0.39%), `kevent_id` (0.39%),
`MTLResourceListChunkFreeEntries` (0.25%), and
`HUF_decompress4X1_usingDTable_internal` (0.25%).

The corresponding heartbeat window had three flips. Per flip there were
4,354 ms of recording outside command-buffer waits, including 3,254 ms
in pipeline work, 460 ms in image preparation, 56 ms in mapping updates,
0.67 ms in region tables, and zero staging writeback. Metal command
buffers reported 5,686 aggregate GPU ms per flip. The CPU waited 558 times
per flip, for 3,742 ms across recorders. The leading reasons were DCC color
resolve (1,910 ms/flip), HTILE resolve (1,150), compute descriptor
preparation (457), indirect arguments (192), initial descriptor
validation (20), and metadata fills (13). Front ends accumulated 355
label waits and 47,060 ms/flip across queues. Write watch recorded 13,230
faults/flip, 58 ms in snapshots and 35 ms recovering faults per flip.

Earlier in that run, the first 25-second settled gameplay window reached
0.68 flips/s with 333 ms/flip of recording and 307 ms/flip of recorder
command-buffer waits. A 60-second window that included the start of the
more expensive phase averaged 0.467 flips/s with 119 draw skips and 175
dispatch skips. Unmapped images accounted for 109 draw skips and zero
dispatch skips. There were zero table span refusals. The subsequent
65-second harness window included prolonged shader compilation and
recorded four flips (0.062 flips/s). The resulting short-window gains
do not represent a sustained speedup at the courtyard.

The player rendered in a posed stance with the shield and axe in hand.
Some other characters still appeared in bind pose. The courtyard
structures and fire visible in the reference were still missing. Newly
encountered refusal reasons in the 30-second trace window included
indirect multi-draw packets and a group of compute shaders using
`buffer_atomic_sub`. The title's overall appearance also depends on
how its CPU consumes visibility results written by the graphics queue.

A separate trial connected the reference title pack's three visibility-mask
hooks to Metal graphics-queue tickets. It rendered the same posed player
against the empty scene at the matching simulation point. Its later shot
included dark sections of a wall and stairway after additional flips.
Because the earlier run stopped progressing before that point, the later
shot does not isolate the effect of the visibility hook. The experiment
was removed. The retained MSL changes additionally implement unsigned
`buffer_atomic_sub` with the same bounds and return-value semantics as
the existing buffer atomics. The GPU test covers both returning and
non-returning variants, including wraparound.

### Retained build, steady gameplay profile

The final 30-second attach began during the earlier courtyard phase, with
18 flips in the corresponding heartbeat window. Game threads contributed
33.94 s of sample weight (60.6%), GPU queue threads 11.97 s (21.4%), and
other threads 10.09 s (18.0%).

| Rank | Game threads, leaf sample | Weight | GPU queue threads, leaf sample | Weight |
| ---: | --- | ---: | --- | ---: |
| 1 | Guest site 1 | 13.96% | `__psynch_cvwait` | 30.27% |
| 2 | Guest site 2 | 4.36% | `_platform_memmove` | 7.00% |
| 3 | Guest site 3 | 4.21% | `__psynch_mutexwait` | 6.59% |
| 4 | Guest site 4 | 4.12% | `mach_msg2_trap` | 5.11% |
| 5 | `__semwait_signal` | 3.28% | `_sigtramp` | 4.20% |
| 6 | `mach_msg2_trap` | 1.93% | `mach_absolute_time` | 3.58% |
| 7 | `recomp::interp::exec` | 1.40% | `__mprotect` | 3.27% |
| 8 | `spatial::Renderer::render` | 1.26% | AGX compressed-region transfer, format 16 | 2.11% |
| 9 | Guest site 5 | 1.00% | `DYLD-STUB$$memcpy` | 1.93% |
| 10 | Guest site 6 | 0.91% | `__psynch_mutexdrop` | 1.70% |
| 11 | Guest site 7 | 0.68% | `AGX::ResourceGroupUsage::setAndBindResource` | 1.60% |
| 12 | Guest site 8 | 0.57% | `BTreeMap` region lookup, leaf-edge search | 1.52% |
| 13 | Guest site 9 | 0.53% | `AGX::PassiveResourceGroupUsage::bindPassiveResource` | 1.41% |
| 14 | Guest site 10 | 0.52% | `ioGPUResourceListAddHashValue` | 1.21% |
| 15 | Guest site 11 | 0.52% | `agxsTwiddleAddressCommon` | 1.15% |

Other-thread leaf percentages were `iokit_user_client_trap` (69.66%),
`ZSTD_decompressSequences` (5.39%),
`HUF_decompress4X1_usingDTable_internal` (4.63%), `objc_release` (3.88%),
`start_wqthread` (2.57%), `__open` (1.75%), `__psynch_cvbroad` (1.34%),
`pread` (0.79%), `ZSTD_buildFSETable` (0.55%), `__semwait_signal` (0.54%),
`semaphore_wait_trap` (0.54%), `HUF_decompress4X2_usingDTable_internal`
(0.52%), `mach_msg2_trap` (0.51%), `kevent_id` (0.43%), and `stat` (0.42%).

Per flip the recorder spent 378 ms outside command-buffer waits.
Image preparation accounted for 109 ms, pipeline work 38 ms, mapping
updates 17 ms, region tables 0.56 ms, and render lock 0.06 ms. Attachment
CPU staging writeback remained at zero. Metal ran 696 command buffers
per flip and reported an aggregate 1,188 GPU ms/flip. The CPU waited
138 times and 373 ms/flip across recorders. Waits per flip were 156 ms
for compute descriptor preparation, 104 ms for DCC color resolve,
93 ms for HTILE resolve, 14 ms for metadata fill, 3.2 ms for indirect
arguments, 1.1 ms for initial descriptor validation, and 0.8 ms for
draw image CPU writeback. Front ends recorded 286 label waits and
11,422 aggregate ms/flip. Write watch recorded 11,401 faults/flip,
16 ms/flip in snapshots, and 9.6 ms/flip recovering faults.

The retained screenshot independently reproduced the posed player plus
partial courtyard geometry seen late in the visibility experiment. The
wall and stairway were dark. The reference also showed the floor,
surrounding masonry, props, lit surfaces and fire. Several other figures
were still in bind pose in the Metal frame.

The final harness reported 24 flips in 65 seconds (0.369 flips/s).
The last complete 60 seconds recorded 21 flips, 116 draw skips and
142 dispatch skips. There were 104 unmapped image draw skips, one
unmapped DCC texel draw skip, and zero unmapped image dispatch skips.
There were zero image table span or `buffer_atomic_sub` refusals.
Remaining dispatch skips included 63 mipmapped DCC storage clears without
a verified full fill and 30 DCC clears needing register values.
The final run averaged 2.00 flips/s before the attract movie, 2.60 in the
attract movie, and 1.35 in the intro movie, using complete heartbeat
intervals and the same splash-skip launch arguments as the baseline rerun.

### GPU timing by command-buffer purpose

Set `DS_METAL_GPU_PURPOSES` to label recorder command buffers and split
them where their purpose changes. The recorder submits each buffer on its
original queue, without a CPU wait at the split. The completion handler
accumulates `GPUEndTime - GPUStartTime` for each purpose. Differences
between heartbeat snapshots divided by the number of flips give aggregate
GPU milliseconds per flip. These sums can include overlapping queue work,
and the extra command-buffer submissions can affect throughput. Presentation
uses a separate command queue and is outside these recorder counters.

Detile and retile include both the layout kernel and its staging blit.
DCC and HTILE expansion currently run on the CPU. The corresponding
`CPU metadata ms` counters time attachment resolves and fills after
their waits. DCC descriptor resolution is part of image preparation.
The experimental runs below used an ordered Metal buffer fill for
recognized byte-uniform fill dispatches and timed it separately. The
backend retains the synchronous fill path while the visual regression
is being isolated.

With timing enabled at `109a0c1a`, the ordinary startup reached the
second movie but did not reach gameplay within 360 seconds. These windows
show the breakdown for the phases it reached. The earlier 1,086 ms per
gameplay flip was measured before per-purpose counters were available.

| GPU ms per flip | First logo, 60–120 s | Second movie, 310–350 s |
| --- | ---: | ---: |
| Detile and upload | 49.71 | 39.68 |
| Retile and writeback | 26.90 | 21.33 |
| Guest draws | 15.59 | 23.79 |
| Guest dispatches | 81.73 | 41.68 |
| Command processor | 1.07 | 0.96 |
| Aggregate recorder GPU time | 175.00 | 127.43 |
| Flips/s | 2.07 | 2.60 |

The fresh reference replay ran at 27.0 flips/s over 65 seconds in
gameplay. Its screenshot showed the courtyard floor, masonry, props,
fire and posed player.

A render pass now tracks whether any draw enables depth or stencil
writes. A depth or stencil plane used only for tests needs its initial
upload but can omit the final retile. A read-only sparse image whose
selected planes are all absent can bind zero-initialized planes, matching
the reference's first-upload behavior. A mipmapped DCC storage view can
expand a uniform inline clear when every compatible layout agrees on
the metadata extent and no attachment owns it. Ambiguous extents still
require a fill witness. Register clear codes still require the owning
attachment's registers.

The first changed-build run used the splash-skip replay and timed out at
330 seconds. Its loading screen showed fog rather than the courtyard.
During the 160–220 s loading interval it presented 19 flips and skipped
20 draws and 93 dispatches. Four of those draws reported unmapped images
and 29 dispatches needed DCC clear registers. That interval averaged
296 front-end waits and 10,233 write-watch faults per flip. Attachment
DCC and HTILE expansion took 71.0 and 43.8 CPU ms per flip, excluding
the waits. Recorder GPU time was 1,636.11 ms per flip.

The image diagnostics showed writable DCC views of 256×256 RGBA8
textures with 256 KiB tiled payloads and only 64–128 KiB mapped at the
view base. The follow-up admits these split payloads through the
fragmented transfer when uniform expanded metadata proves that the
mapped texels can be used directly. Missing texels read zero and writes
apply only to mapped texels. Fast-clear and compressed metadata still
go through the existing resolve checks.

The 55–90 s heartbeat windows cover the intro and its transition with
the same splash-skip launch settings. The asynchronous-fill run
predates the fragmented DCC follow-up.

| Metric per flip unless indicated | Baseline | Asynchronous fills | Retained synchronous fills |
| --- | ---: | ---: | ---: |
| Detile and upload, GPU ms | 121.63 | 138.22 | 107.30 |
| Retile and writeback, GPU ms | 41.57 | 30.76 | 28.55 |
| Guest draws, GPU ms | 19.73 | 19.10 | 17.92 |
| Guest dispatches, GPU ms | 98.94 | 95.08 | 89.66 |
| Recognized metadata fills, GPU ms | 0 | 0.33 | 0 |
| Command processor, GPU ms | 1.10 | 1.14 | 1.06 |
| Aggregate recorder GPU ms | 282.96 | 284.63 | 244.53 |
| Attachment DCC and HTILE, CPU ms | 49.86 | 51.49 | 48.42 |
| Metadata fills, CPU ms | 27.20 | 0 | 26.08 |
| Recorder waits | 13.20 | 9.51 | 13.40 |
| Front-end waits | 212.55 | 216.10 | 213.92 |
| Write-watch faults | 14,539 | 8,512 | 14,576 |
| Flips/s | 1.40 | 1.46 | 1.51 |

Writable tiled resources still use eager writeback. Linear
buffer-backed targets already share memory with their sampled views, and
the GPU regression renders and samples one without staging. A
demand-driven path for tiled resources needs CPU read protection, a
queue-safe writeback path, and demand detection for buffer and
incompatible image views.

The splash-skip baseline reached the courtyard even though its draw
rate stayed below the harness's gameplay threshold. A manual capture
confirmed the posed player, equipment, HUD and dark portions of the
wall and stairs. The floor and fire were absent. During the manually
timed 210–270 s courtyard window, the baseline presented only four
flips. Work from queued lists continued during those slow frames, so
the aggregate 6,424 GPU ms/flip in that window does not reproduce the
historical 1,086 GPU ms/flip measurement.

Five distinct baseline descriptor refusals involved a read-only BC7
view over the same completely unmapped 4 MiB span. The next mapping
began at the end of that span. Both direct and dynamically indexed
descriptors referred to it. Binding a zero-initialized image for this
case lets the draw proceed while the texture is absent, and changes
in residency cause normal texture preparation on the next use.

The first run with fragmented DCC support hit a bus error in the
graphics command walker before the courtyard. Symbolication placed
the fault in a direct load of guest command or register-list words.
The Metal front end now takes fault-safe Mach snapshots of those
words, including bulk snapshots for prefetched packets. The runtime
test covers a mapping that loses read permission between snapshots.

The fault-safe retry completed the harness measurement with five
flips in 65 seconds. The final screenshot still showed the loading
fog, so the harness threshold was a false positive. The matched
wall-clock windows below therefore describe different scene states.
They show where the recorder spent GPU time, but do not establish
courtyard throughput after the changes.

| 210–270 s window | Baseline courtyard | Changed loading screen |
| --- | ---: | ---: |
| Flips | 4 | 5 |
| Detile and upload, GPU ms/flip | 3,067.25 | 2,689.80 |
| Retile and writeback, GPU ms/flip | 1,662.25 | 1,052.40 |
| Guest draws, GPU ms/flip | 1,025.00 | 874.00 |
| Guest dispatches, GPU ms/flip | 667.00 | 596.80 |
| Recognized metadata fills, GPU ms/flip | 0 | 0.20 |
| Command processor, GPU ms/flip | 2.50 | 3.20 |
| Aggregate recorder GPU ms/flip | 6,424.00 | 5,216.60 |
| Front-end waits/flip | 422.50 | 412.20 |
| Write-watch faults/flip | 11,470 | 10,166 |
| Skipped draws | 72 | 27 |
| Unmapped-image draw skips | 40 | 0 |
| Skipped dispatches | 47 | 58 |
| Dispatches needing DCC clear registers | 6 | 7 |


An uninstrumented replay of the asynchronous-fill experiment also
showed fog after six flips in 65 seconds. Its intro averaged
1.56 flips/s over 55–80 s.

## 5. Parity first: port the proven path behind the new interface (2026-12-21)

The old Metal play build (`mac-recomp-v0`, `~/Projects/PriSm5-metal/target-hs`) runs DeS at
31–34 fps on the M4 Max; this backend, rebuilt from first principles, ran 0.4 fps in the same
place. The first goal is **parity**: the old path's techniques, reworked only as far as the
Backend trait requires. Restructuring for speed beyond parity (§3) comes after, measured against
that baseline. Verify the port offline before launching either build. Compare the two builds
once at the same gameplay spot after all seven items pass.

The reference is the runtime's GPU layer (shared, Vulkan-shaped, still on main) plus
`legacy/hal_metal` (the HAL it ran on, on Metal). Its measured profile is in
`docs/design/metal-native-frontend.md` ("Where the frame goes", "Critical path, native").

| # | Technique | Source | Maps to | Replaces our |
|---|---|---|---|---|
| 1 | **One GPU image per guest surface**, shared by every use as texture, storage image or render target; uploaded on first use as a texture; **GPU-written images owned by the GPU from then on** (no write-back); given back to guest memory only on the listed causes; changed parts re-uploaded (`refresh`, `upload_parts`); aliases by `lookup` / `view_as_format` / `newer_depth` | `runtime/src/gpu/images.rs` (header, `GPU_GEN_CAUSES`, `refresh` :14612, `upload_parts` :11210, give-back :12191) | `metal/image.rs` texture cache | copy in / copy out around passes (~170 GPU ms per flip) |
| 2 | How CPU writes to textures are noticed **without** a write watch on macOS (FE2 was off there): what `refresh` relies on | same, plus `track.rs`, `ranges.rs` | write-watch use limited to what (1) needs | ~10k faults per flip |
| 3 | **Buffers in place** from imported guest memory through the GPU page table; **snapshots only for lifetime** (ring memory reused before the GPU reads it; `exec.rs:1559`), ~26 MB a frame | `gpu/pagetable.rs`, `exec.rs` snapshot rule | region table (have) + snapshot rule | — |
| 4 | **Labels and waits**: label writes held until their queued waiter reaches the wait; completion items; the CP's wait passes. Old path: graphics CP blocked 0.14 ms a flip; compute rings' blocking is idle time, not the critical path | `labelhold.rs`, `retire.rs`, `cp.rs` `Cp::wait` | front end / `queue.rs` / recorder | ~212 front-end waits a flip on the critical path |
| 5 | **Recording**: parallel recording of sync-free runs; shader preparation memo; draw-state repetition (81% of draws keep the previous context) | `par.rs`, `shaders_lean.rs`, `exec.rs` `draw_inner` | recorder | per-draw CPU cost |
| 6 | **Pipelines and state**: pipeline states cached by everything they are made from; fixed-function state and samplers; vertex-route vs mesh-route draws | `legacy/hal_metal/store.rs`, `state.rs`, `backend/gpu/render.rs` | `metal/draw.rs`, archive | — |
| 7 | **Shader cost**: per-lane programs (`PER_LANE_PROGRAMS`, no wave64 barrier emulation where inspection allows), the wave patterns of the title's compiler | `runtime/src/gpu/shaders.rs:3625`, shader-msl | shader-msl | ~95 GPU ms a flip in dispatches |

Acceptance: DeS at the old build's spot within 10% of its fps, same image; every test suite green.

### 1. GPU image ownership and changed parts

The reference looks up a surface before resolving the requested view. It prefers an exact
GPU-owned image, then compatible aliases, including a newer depth plane when its write generation
wins. First texture use uploads guest data. `refresh` takes dirty guest ranges and `upload_parts`
selects intersecting mip/layer planes while retaining planes already written by the GPU. A surface
can also be borrowed while a queued buffer write supplies its contents. A later CPU write returns
that borrowed surface to the guest-backed refresh path.

The initial changed-plane build keyed backing by mapping generation and used `ImagePart`
to select the mip and layer transfers that intersected dirty ranges. Attachment, storage,
and presentation still had separate ownership in that build. Its GPU array regression
changed one of two guest layers, uploaded that layer, and checked both Metal layers.
The CPU staging fallback copied its whole view.

The ordinary launch measured 31.6 fps over 65 seconds in gameplay on the reference binary. The
`8fe21e8b`/`9db31ca1` baseline and the changed-plane build each timed out at 240 seconds before
gameplay. Their 55–115 second startup windows provide the following comparison. The reference
did not emit recorder-purpose counters, and its final screenshot was from gameplay while the
changed-plane capture was from startup.

| Metric | Starting backend | Changed-plane build | Reference |
| --- | ---: | ---: | ---: |
| Flips/s | 2.15 startup | 2.07 startup | 31.6 gameplay |
| Detile and upload, GPU ms/flip | 48.31 | 48.04 | unavailable |
| Retile and writeback, GPU ms/flip | 26.11 | 24.96 | unavailable |
| Draws, GPU ms/flip | 15.67 | 15.23 | unavailable |
| Dispatches, GPU ms/flip | 79.84 | 79.09 | unavailable |
| CP, GPU ms/flip | 1.16 | 1.06 | unavailable |
| Aggregate recorder GPU ms/flip | 171.09 | 168.37 | 24.3 busy ms/flip in the historical gameplay capture |
| Front-end label waits/flip, all queues | 214.91 | 214.37 | unavailable for the ordinary replay |

The macOS reference uses sampled hashes in `refresh`. It takes the first 256 bytes of each
4 KiB page, checks one of eight interleaved page sets per frame, and checks the other pages
when it detects a change. `upload_parts` then selects intersecting mip/layer planes.
`track.rs` also records announced CPU writes, remaps, and GPU buffer writes. `ranges.rs`
coalesces ranges for dependency checks. A texture borrowed from a queued buffer writer
takes the bytes in queue order. The “given back to guest memory” counter in
`check_borrowed` refers to a change back to guest-backed refresh after a CPU write.
`GPU_GEN_CAUSES` enumerates image-cache generation changes.

The Metal recorder keeps GPU-written planes in their textures, binds compatible Metal
views directly, and copies depth aliases on the GPU. Explicit CPU materialization
(`make_current`), a known buffer access, or an image alias that needs a different tiled
representation can request the overlapping planes. Render feedback takes a GPU texture
snapshot. Linear buffer-backed textures already share storage. Guest-backed views
track refresh by plane. Mapping changes retain unrelated image data.

Sampled cube-addressed instructions can also use the legacy 2D view when
their descriptor selects a 2D surface. Gather and depth comparison taps use
nearest samplers and apply their own filtering. An unproved clear preserves
the owned planes. HTILE with an inconclusive clear still allows the draw.

A cross-queue image wait submits the current command buffer first. Keeping
the signal for that buffer behind the new wait could form a cycle when the
other queue already depended on one of its image writes.

The splash-skip window matches the 55–90 s per-purpose table above. The first port run
used write-watch generations for directly mapped textures. The next build kept image
residency across unrelated mapping changes. The subsequent run also used attachment
load-action clears and copied depth aliases and render feedback on the GPU.

| Per flip, 55–90 s | Earlier splash-skip baseline | First ownership run | Mapping retention | GPU clear and alias run |
| --- | ---: | ---: | ---: | ---: |
| Detile and upload, GPU ms | 121.63 | 30.54 | 8.01 | 7.30 |
| Retile and writeback, GPU ms | 41.57 | 8.97 | 5.26 | 4.51 |
| **Copy time, GPU ms** | **163.20** | **39.51** | **13.27** | **11.81** |
| GPU alias copies, GPU ms | unavailable | unavailable | unavailable | 0.00 |
| Guest draws, GPU ms | 19.73 | 16.99 | 17.16 | 16.83 |
| Guest dispatches, GPU ms | 98.94 | 113.14 | 113.32 | 115.19 |
| Command processor, GPU ms | 1.10 | 1.45 | 1.12 | 1.11 |
| Flips/s | 1.40 | 2.23 | 2.51 | 2.57 |

| Transfer count per flip, 55–90 s | First ownership run | Mapping retention | GPU clear and alias run |
| --- | ---: | ---: | ---: |
| Initial guest-backed plane uploads | 96.67 | 34.73 | 34.70 |
| Guest-backed plane refreshes | 15.29 | 3.00 | 3.00 |
| Attachment loads from guest memory | 11.50 | 11.53 | 10.56 |
| Other image uploads | 479.33 | 138.86 | 139.06 |
| Give-back for incompatible image views or attachments | 34.31 | 57.41 | 57.38 |
| Give-back for buffer reads, buffer writes, or CPU reads | 0.00 | 0.00 | 0.00 |

The build using sampled page hashes and cached read-only attachment loads measured
the following. The 15–40 s interval falls inside the first movie in this replay.
The second movie started just after 40 s and the Continue menu was visible by 50 s.
Thus the historical 55–90 s wall-clock window includes different phase mixtures
across runs.

| Metric | Opening movie, 15–40 s | Historical timing window, 55–90 s |
| --- | ---: | ---: |
| Detile and upload, GPU ms/flip | 4.51 | 7.09 |
| Retile and writeback, GPU ms/flip | 2.35 | 6.37 |
| **Copy time, GPU ms/flip** | **6.86** | **13.46** |
| GPU alias copies, GPU ms/flip | 0.00 | 0.00 |
| Guest draws, GPU ms/flip | 17.48 | 17.02 |
| Guest dispatches, GPU ms/flip | 35.76 | 116.06 |
| Command processor, GPU ms/flip | 1.22 | 1.15 |
| Flips/s | 5.08 | 2.66 |
| Initial guest-backed plane uploads/flip | 29.93 | 34.41 |
| Guest-backed refreshes/flip | 0.13 | 0.00 |
| Attachment loads from guest memory/flip | 6.12 | 10.42 |
| Other uploads/flip | 45.08 | 137.63 |
| Give-back for incompatible shader views/flip | 36.94 | 54.91 |
| Give-back for incompatible attachments/flip | 1.00 | 1.98 |
| Give-back for buffer reads/flip | 0.22 | 0.00 |

With page hashing and before adding read-only attachment reuse, copies took 7.28 GPU ms/flip
over 15–40 s and 13.44 GPU ms/flip over 55–90 s. The first ownership run timed out in loading
fog. Its 210–270 s interval had three flips and 1,031.67 GPU ms of copies per flip.
The later GPU clear and alias run also showed loading fog. The page-hash replay showed
legible intro title cards and the Continue menu. The splash skip bypassed the logo sequence.
A separate ordinary launch showed the PlayStation Studios animation and logo. Over 60–120 s
it averaged 2.82 flips/s, 5.09 GPU ms/flip of detile and upload, and 4.70 GPU ms/flip of retile
and writeback. The earlier ordinary run measured 2.07 flips/s and 76.61 combined copy ms/flip
in that window. The earlier correct screenshots were unavailable for a pixel comparison.

The retained build presented five flips in the 210–270 s loading interval, or 0.083
flips/s. Detile and retile took 122.60 and 42.00 GPU ms/flip, respectively.
Both checkpoints showed fog. That interval cannot serve as the courtyard comparison.
A broader Metal alias lookup that ignored guest tiling for logically matching images
and admitted more format families took 15.03 GPU ms/flip of copies in the 55–90 s
window. The retained lookup took 13.46 ms in that window. The broader lookup was removed.

The GPU regressions cover tiled rendering and sampling, unchanged guest backing after
rendering, explicit materialization, dirty array-layer refresh, view reinterpretation
after storage writes, and CPU refresh of a borrowed image. `mesh_triangle` explicitly
materializes guest backing after taking the presentation screenshot. The storage alias
oracle checks unchanged guest memory and reads the written pixels through the alias.
The BC4 refresh oracle advances the frame before checking an unannounced CPU write.
`image_oracle` continues to check the existing shader buffer-read and CPU
materialization paths.

### 4. Label publication and wait passes

The reference submits preceding work before a wait and tries the live word, a producer promise,
recent matching writes, and its own open batch before blocking. `labelhold` scans submissions for
queued waiters and can defer the CPU-visible write and EOP interrupt until a waiter reaches the
packet. A held write can also be released by an earlier wait, submission completion, the guest
waiting for the EOP event, another write to the label, or a timeout. `retire` delivers registered
interrupts and flips in queue order after the work and its writes.

The work-list walker already seals preceding work before querying the wait. The Metal queue can
prove the same-queue promise from the last submitted write that overlaps the label, because later
work executes on the same ordered recorder. Shader stores and other writes with unknown values
remain possible intervening writers. Cross-queue promises require a dependency on the producer,
and the initial implementation held publication behind the recorder's CPU-label event gate.
That gate blocked the producer's GPU work until publication.

The initial pass checked pending work newest first. A plain `RELEASE_MEM` or literal
`WRITE_DATA` can supply the value if it covers the wait and follows the list's last shader.
An unknown overlapping writer stops the lookup. Without an own-queue writer, the front end
still checks the live label and the recorder consumes the latched result. The ordered completion
items remained on the existing retire path. That measurement predates queued-wait holds,
cross-queue promises, and missed-write history.

The reference splash-skip run measured 24.3 fps while the local release and runtime test builds
were finishing. Its subsequent 59-interval timeline measured 25.74 busy GPU ms/flip and 2.36
blocking graphics waits/flip occupying 0.38 ms/flip. The compute queues together recorded 25.64
blocking waits/flip. The timeline reports command-buffer spans, which can include several
purposes in a single buffer.

Both backend runs used the same release binary and splash-skip settings. The table covers their
10–70 second startup windows. The reference reached gameplay during its corresponding window,
so its gameplay measurements above cannot be used as a like-for-like baseline for this table.
Front-end wait counts are totals across the backend's queues.

| Metric | Wait passes disabled | Wait passes enabled |
| --- | ---: | ---: |
| Flips/s | 1.95 | 2.02 |
| Detile and upload, GPU ms/flip | 66.58 | 65.41 |
| Retile and writeback, GPU ms/flip | 23.26 | 24.98 |
| Draws, GPU ms/flip | 18.52 | 18.45 |
| Dispatches, GPU ms/flip | 69.10 | 67.50 |
| CP, GPU ms/flip | 1.09 | 1.29 |
| Aggregate recorder GPU ms/flip | 178.56 | 177.64 |
| Front-end label waits/flip, all queues | 196.27 | 66.91 |

| Metric, 115–175 seconds | Wait passes disabled | Wait passes enabled |
| --- | ---: | ---: |
| Flips/s | 0.383 | 0.367 |
| Detile and upload, GPU ms/flip | 627.26 | 677.36 |
| Retile and writeback, GPU ms/flip | 225.00 | 254.59 |
| Draws, GPU ms/flip | 227.61 | 226.59 |
| Dispatches, GPU ms/flip | 279.65 | 280.18 |
| CP, GPU ms/flip | 1.52 | 1.91 |
| Aggregate recorder GPU ms/flip | 1,361.04 | 1,440.55 |
| Front-end label waits/flip, all queues | 315.61 | 133.23 |

The locally checked 3840×2160 captures from both work-list runs had mean RGB values of
(88.7, 89.0, 88.0), compared with (38.2, 47.0, 44.5) for the splash-skip reference courtyard.
Both work-list runs timed out at 330 seconds. Visual parity remains unverified. The wait pass
lowered the number of blocks in both measured windows, while later throughput moved from
0.383 to 0.367 flips/s.

Verification passed for the macOS release build, the write-watch and revoked-command-mapping
tests, and crate dependencies. The required Metal suites passed 54 tests, including the existing
label-stall regressions. The local title-capture test remains ignored by the default suite.

### 2. CPU texture writes

The old macOS path checks one of eight interleaved sets of 4 KiB pages per frame. It hashes the
first 256 bytes of each page. The Metal cache checks each image plane on this cadence, checks the
full set of page samples after a mismatch, and reuploads the affected planes. Announced writes
and remaps invalidate intersecting entries. Descriptor tables use a write-watch generation to
cover every byte used in descriptor resolution. A borrowed plane can also use the watch because
its queued upload starts before CPU page hashes are meaningful. Without a watch, the first
post-retirement use establishes a new baseline from the guest backing.

### 3. Imported buffers and lifetime snapshots

The region table resolves ordinary shader accesses into the imported guest mappings. Mappings
are retained through retirement. The recorder copies proven, read-only inputs of at most 64 KiB
when recording, following the old transient-constant rule. A table for that work maps those reads
to the snapshot. Stores and atomics still resolve to guest memory. The recorder keeps the copied
buffer alive through completion and checks for pending writers, unresolved shader writes, and
indirect descriptors before taking a snapshot.

### 4. Work-list wait passes and held publication

The macOS front end uses the legacy submission scan and hold release rules. Its command scan
reads a guarded copy of the submitted range. A literal release or short write can hold publication
for a queued waiter of the matching width. A command-buffer completion hands the publication
to the legacy hold rule. The producer can submit and execute later work while the write is
held. Ordered retirement keeps the guest mapping alive through publication and delivers the
EOP after the write is visible. Ordinary CPU label stores still order later GPU accesses
through the publication event.

The front end uses live labels, ordered literal promises, the legacy recent-write histories,
and the counter pass. A cross-queue promise attaches a completion point at the producer's
label packet to the consumer's next work list. The consumer commits preceding work before
waiting on its recorder thread. The producer's GPU completion releases the dependency while
the CPU-visible write and EOP follow the hold rule. Command-stream reads still use mapping
tickets for the memory ranges they read.

### 5. Parallel recording and reuse

The recorder preflights long, synchronization-free direct compute runs with warm pipelines,
direct buffer descriptions, and disjoint write footprints. Workers encode separate chunks into
Metal command buffers and the queue thread submits them in work-list order. Graphics runs
resolve attachment and descriptor changes in order. Within a pass, each draw retains its
resolved register values and bindings. Workers start with the first draw's full state and
record contiguous chunks on Metal child encoders created in program order. Short passes use
one render encoder.

The program memo keys resource analysis by the program bytes and SGPR layout. Each binding
resolves the current guest operands. The draw pass reuses the pipeline, depth state, user data,
dynamic state, and stage code bases while their inputs stay equal.

### 6. Pipelines and fixed-function state

The pipeline key includes both programs, the shader specialization, route, attachment formats,
blends, and write masks. Vertex and mesh descriptors share the fixed-function color setup.
The cache retains depth and stencil state, samplers, and archive entries. Compatible NGG triangle
lists that leave primitive assembly to the pipeline use the vertex route. Native primitive
export, LDS, and inputs requiring per-primitive data keep the mesh route.
Archive compaction runs at an explicit flush or shutdown. Rebuilding the full index
from a pipeline miss blocked indexed lookups and cold compiles on other recorders.

### 7. Shader wave operations

The MSL emitter uses the shared RDNA reduction recognizer. It emits a proved OR reduction with
dead intermediates as a SIMD-group OR and a two-half combine for wave64. DPP and row permutes
whose sources stay within one SIMD group use native shuffles. The legacy `PER_LANE_PROGRAMS`
identifiers select one-bit EXEC and compare masks, lane-local light-mask walks and waterfall
reads, and proved scalar spill slots. The fog program uses SIMD-group votes for EXEC and VCC
branches. These kernels omit the wave64 exchange and dispatcher barriers. The regular
compute emitter retains whole-wave behavior for other programs.

### Offline regressions and intentional changes

- `mesh_triangle` materializes guest backing after taking the presentation screenshot and
  checks the vertex route for a simple triangle and the mesh route for explicit primitive export.
- The storage alias oracle expects unchanged guest backing and checks the pixels through the
  compatible alias. The BC4 unannounced-write case advances the frame before checking refresh.
- The borrowed-image oracle checks the sampled fallback after retirement. A separate oracle
  checks that a watched borrow keeps its ordered upload until the CPU generation changes.
- GPU regressions cover record-time buffer contents, ordered worker dispatches, held label
  publication, the cross-queue producer dependency, and a masked OR spanning both SIMD groups.
  The runtime history test checks write width and submission time.

Offline checks passed for the macOS release build, the release build check without
default features, all 61 required Metal tests, the write-watch and walker regressions,
the label history regression, and crate dependencies. The DeS capture harness compiled
999 of 999 captured pipelines and reopened all 999 from the binary archive.

The final port adds a graphics regression with register changes across child encoders, and
checks that later GPU work executes while publication of an earlier label is held. A
cross-queue regression checks that the consumer can retire while a later wait still blocks
the producer's list. The local shader corpus also checks the seven selected per-lane kernels
for the absence of wave64 exchange storage and dispatch scheduling.
