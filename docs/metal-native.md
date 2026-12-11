# AGC → Metal, natively

Status: design draft (2026-12-09), branch `metal`. Nothing here is implemented yet. The
decision section below supersedes the single-HAL layering for Apple Silicon.
Companion to `gpu-backends.md`, which describes the current layering (a neutral `gpu::hal` with
Vulkan and Metal behind it). This document asks whether that layering is the right one for Apple
GPUs, and lays out a staged path to a Metal-native GPU front end.

## Decision (2026-12-09): two renderers over an intent-level core

The project builds the GPU side two separate ways:

- **x86 hosts (Linux, Windows):** the current path. `gpu::hal` at Vulkan's level, the Vulkan
  backend, and the Linux optimisations (`linux-perf`). Nothing in it changes for the Mac.
- **Apple Silicon:** a renderer written for Metal 4 by Metal's own practice, built as native arm64
  code in its own process (the title's x86 code still runs under Rosetta; the renderer is ours).

A shared layer in the middle stays, but at the level of **what the title asked for**, not of how
Vulkan does it. Today's `gpu::hal` is close to `vkCmd*` one for one, and the Metal backend emulates
it draw by draw:

| Vulkan concept in `gpu::hal` | What the Metal backend does with it | Cost per draw |
|---|---|---|
| Descriptor pools/sets (`api_gpu.rs:416-420`) | Table entries under a mutex, binary-searched per slot at each draw (`backend/gpu.rs:2312`) | medium |
| Push descriptors (`push_bindings`) | Whole argument buffer rebuilt in the ring for every draw and dispatch, per stage (`render.rs:1205`); the core's partial-push diffing saves nothing | high |
| Push constants | 256-byte shadow copied to the ring per draw (`gpu.rs:1581`) | low-medium |
| ~20 dynamic-state setters | Any change marks all state dirty; `apply` re-sends everything, depth-stencil state through a global-mutex map (`render.rs:448,549`): ~12 encoder calls per changed field | high |
| Global pipeline barriers (~146 call sites) | Encoder plus queue barrier, carried into later encoders (`gpu.rs:475-590`) | low CPU, serialises the GPU |
| `begin/end_rendering` | Pass bookkeeping; any compute/copy inside a pass closes the encoder, the next draw reopens it with Load (`render.rs:597-741`) | medium on reopen |
| `clear_attachments` | Quads through an internal pipeline | medium |
| Every `hal::Cmd` call | Takes the recording's mutex (`gpu.rs:593`) | low, times every call |
| Image layouts | Ignored (the core keeps `General`) | none |

Shaders take the same detour: RDNA2 → `rdna::translate` → SPIR-V → SPIRV-Cross → MSL → Metal compiler.

### The boundary

Already API-neutral, shared by both renderers: PM4 parsing and the command processors' semantics
(`cp.rs`), `rdna` decoding and analysis, V#/T# decode, register → state decode (`hal::state`),
guest memory, image detiling.

The new interface sits just above `hal::Cmd`. The core emits whole records:

- `Draw` / `Dispatch`: shader keys, a fixed state block (raster, blend, depth-stencil, viewport,
  scissor; hashed once), resources as guest addresses or resource ids, each marked read or write,
  and the render targets.
- Pass intent: targets and their load/store/clear, not begin/end calls.
- Ordering intent: "after this CP write", "reads what dispatch N wrote", label waits and signals,
  instead of barriers.
- Copies, fills, uploads, and presentation.

Each renderer owns everything below:

- **Metal:** argument tables and heap/residency sets (bindless over the guest heap), whole-state
  blocks baked to pipeline + depth-stencil objects once, encoder and pass grouping, fences and
  shared events per dependency instead of global barriers, MTL4 allocators per thread. Later:
  descriptors loaded by the GPU (stages 1-2 below), queue-per-ring sync (stage 3), RDNA → MSL
  (stage 4).
- **Vulkan:** today's code: descriptor sets or push descriptors, layouts, dynamic state,
  pipeline barriers. It moves below the interface unchanged, so its optimisations stay.

### Measured: where recording time goes (2026-12-09, ramparts, `sample` 15 s)

Of the recording threads' busy time (waits excluded), **19% is inside the Metal backend**
(`hal::metal`, Metal/objc calls included): 24% on `gpu-gfx`, 20-24% on the `gpu-gfx-par*`
threads, 9-12% on the ACB rings. The other ~80% is the core: `Exec::draw_inner`/`dispatch`
(descriptor and image resolution, range tracking, the state caches), PM4 handling, shader lookup.
Part of that core time exists only to feed a Vulkan-shaped interface (push diffing, `dyncache`,
barrier policy, pass management), so the Vulkan shape costs somewhat over 19%, but the new
interface by itself cannot remove most recording time. What removes it: the native arm64 process
(all of it, 1.6-2.4x by the Rosetta microbenchmarks) and descriptors resolved by the GPU (stage D).
The gfx thread is ~70% busy and waits ~16% in `Cp::wait` (labels).

### Order of work

- **A. Interface, x86 unchanged.** Define the records; make today's `exec.rs`/`draw.rs` emission
  produce them; an adapter replays them through the current `hal` (Vulkan and the current Metal
  backend). Gate: identical shots and fps on Mac and on the rig.
- **B. Metal renderer, in process.** A new renderer consuming the records directly, chosen at
  build time on macOS, with the old Metal backend as the fallback until B matches it in shots and
  beats it in fps. Measured at the ramparts and Outpost with `measure.sh`.
- **C. Native process.** Move the Metal renderer and the command processors' recording into an
  arm64 helper that shares the guest memory mapping (Stage 5 proposal below).
- **D.** The stages 1-4 below, inside the Metal renderer.

## Why this document

Gameplay at the Outpost Passage runs at ~12.5 fps on an M4 Max at the title's default settings.
A night of measurement (2026-12-08) found:

- **The GPU is occupied but not worked hard.** Activity Monitor and `ioreg` report ~94-97% GPU
  utilisation; xctrace reports the GPU's channels busy ~73% of the time at its maximum performance
  state. Yet skipping the two heaviest lighting dispatches (~12 ms a frame by the labelled trace)
  changed nothing, and removing whole classes of barriers changed nothing. Rendering at 1280x720
  instead of 2560x1440 gave +45% (16.6 fps). The GPU spends its time mostly *in* work, at low
  throughput, plus waiting on serialised dependencies.
- **The frame is a chain of CPU↔GPU round trips.** The CPU-side command processors stop to read
  values the GPU wrote earlier in the same frame (descriptors above all), the compute queues wait
  on the CPU for labels the graphics queue's GPU work writes, and every command buffer starts only
  after the one before it completed.
- **The Linux build of the same core reaches 58-60 fps on AMD** with every batch on one queue as
  well. What differs on the Mac is how each piece maps onto the hardware, not the core's overall
  structure.

Fixes made along the way (forwarded copies for the compute queues, a larger forward table, a
present queue of its own) were worth a few percent. The remaining costs come from the shape of the
path itself:

```
PS5 PM4/AGC packets ─► command processors (cp.rs, exec.rs) ─► gpu::hal (Vulkan's model) ─► Metal 4
RDNA2 machine code  ─► rdna::translate ─► SPIR-V ─► SPIRV-Cross ─► MSL ─► Metal compiler
```

Both rows take a detour through Vulkan's model. The PS5 and Apple GPUs share much that Vulkan
abstracts away: unified memory, GPU-visible resource descriptors, bindless access, a single coherent
address space. The detour makes us re-create, on the CPU and in emulation, what both ends do
natively.

## Where the Vulkan shape costs us

### 1. Descriptors resolved on the CPU

On the PS5, a shader receives pointers in user SGPRs and loads its V#/T#/S# (buffer, image and
sampler descriptors) from memory with scalar loads, at run time, on the GPU. Vulkan needs bindings
written into descriptor sets on the CPU, so the runtime analyses each program (`rdna::analysis`),
reads every descriptor from guest memory **when the command is recorded**, and binds what it
found.

When the GPU wrote a descriptor earlier in the same frame, the recording thread must wait for that
GPU work first. At the Outpost Passage, every large wait was this:

| Reader | What it read | Written by | Wait per frame |
|---|---|---|---|
| gfx, cs 0x70089ba800 | buffer V# at table +0x60 | own copy kernel | ~11 ms (fixed: forwarding) |
| acb0x38 / acb0x30 | V#s in the same table | gfx copy kernel | ~70 ms (fixed: forwarding) |
| gfx, cs 0x700d1c6b00 | image T# at table +0x110 | acb0x20 copy kernel (a parallel worker's) | ~6 ms (open) |
| gfx CP | 20 bytes at 0x700934d2a0 | another queue | ~3 ms (open) |

Forwarding (`gpu::forward`) predicts what copy kernels write. It helps where it applies, but it
is a patch over the model: the hardware never needs the CPU to know these values.

**Metal 4 can do it the PS5's way.** Every buffer has a GPU address, every texture and sampler a
`gpuResourceID` that can be stored in memory, and argument tables or plain buffers of IDs make
everything bindless. A shader can fetch its descriptors itself.

The hard part: a T# describes an image in guest memory (address, format, size, tiling). A Metal
shader cannot create a texture object on the GPU. It can only use one the CPU made. A native
design therefore needs:

- an **image table** the CPU keeps (guest image key → `gpuResourceID`, plus whatever the shader
  needs to address it), filled by the image cache;
- shaders that **decode the T# themselves** and look it up in that table;
- a **miss path**: a T# the table does not know yet, which the CPU learns afterwards. The GPU
  records the miss; the CPU makes the image, and the command re-runs or the frame uses a fallback.
  Descriptors at the Outpost Passage are identical frame to frame, so misses should be rare after
  the first frames.

Buffers are simpler: a V# holds an address, and guest memory is GPU-addressable (imported with
`newBufferWithBytesNoCopy`, page table in `gpu::pagetable`). The runtime already has a partial
form of this for batched compute (`Spec::gpu_res`, `gpu_loads`).

### 2. Synchronisation imitated bluntly

| PS5 | Vulkan model (what the core assumes) | Metal backend today |
|---|---|---|
| One GFX ring, several ACB rings, all on one GPU | queues + timeline semaphores | **one** `MTL4CommandQueue` for everything |
| WAIT_REG_MEM / RELEASE_MEM labels in memory, waited on by the GPU's command processor | CPU waits for labels, or semaphores | label waits done by CPU threads; GPU-written labels seen through completion processing |
| Cache flushes / partial flushes | pipeline barriers per stage | every barrier also becomes a queue barrier; `barred` stages accumulate for the rest of the command buffer |
| Command buffers run in order | in order per queue | each command buffer waits on an event the previous one signals (`METAL_CB_ORDER`, default on) |

Measured: ordering off gives +1 fps. The cross-queue label round trips are where the frame's time
goes: the compute queues' CPU threads wait 12-24 ms at a time for labels the graphics queue's
GPU work writes, and the graphics thread waits ~30-40% of its time for batch slots.

**Native shape:** the PS5's queues map to Metal queues, and labels map to `MTLSharedEvent` values
signalled by the writing queue and waited on by the reading queue, on the GPU, with no CPU in
between. The CPU threads keep recording past waits; they don't sit in them. Ordering within a queue
comes from barriers that name the stages actually involved, not from a completion chain.

### 3. Shaders through two hops

`rdna::translate` emits SPIR-V. SPIRV-Cross turns it into MSL, which Metal compiles. Measured on the
Outpost Passage's lighting pass (cs 0x70088e0900): 1,521 RDNA instructions → 74,147 SPIR-V words →
5,059 lines of MSL with 38 threadgroup barriers.

- **Wave64 on 32-wide SIMD groups.** Each cross-lane instruction (`v_readlane`, DPP, ballots,
  `s_ff1` over EXEC) is emulated by itself: a 32-lane op, a store to threadgroup memory, a barrier,
  a combine with the other half. That is correct for arbitrary code, but costly. Per-lane and
  no-lockstep modes avoid it per program, after inspection (`PER_LANE_PROGRAMS`).
- **SPIRV-Cross output is generic.** Opaque temporaries, helper functions for subgroup operations,
  conservative casts and `precise` clamps everywhere. The Metal compiler has to see through all of
  it.
- **No Apple-specific choices.** For example: `simd_or` / `simd_ballot` / `quad_*` mapped to RDNA's
  DPP row operations directly, threadgroup sizes chosen for 32-wide execution, register pressure
  shaped for Apple's register file.

**Native shape:** an `rdna` → MSL emitter (the backend selects it; Vulkan keeps SPIR-V) that
recognises the wave patterns the title's compiler produces (OR-reduce then walk with `s_ff1`, the
light-mask loops, quad derivatives) and emits them as a single SIMD-group operation plus at most one
pair-combine, instead of a barrier sandwich per instruction.

### 4. Memory

The PS5 and Apple silicon both have unified memory. The runtime still runs a Vulkan-style image
cache (uploads, write-backs, "homes", stale-page tracking) to keep guest memory and GPU-owned
copies consistent. Much of that is needed for detiling and formats in any design. But where a
guest surface is linear and its format is native, Metal can make a texture **over the guest's own
buffer** (`newTextureWithDescriptor:offset:bytesPerRow:` on an imported buffer), with no copy and
no coherence bookkeeping.

## What does not change

- **The command processors' parsing** of PM4 packets, labels, EOP/interrupts and the title's
  submission model. They are the PS5's semantics, not Vulkan's.
- **Linux/Windows.** They keep the Vulkan path unchanged; the native front end is a second
  implementation selected at compile time on macOS. Shared pieces stay shared: the program
  analysis, `rdna` decoding, the image cache's detiling, the guest memory model.
- **Wave64 on 32-wide hardware** remains a translation problem in any design; the native emitter
  makes it cheaper, it does not remove it.
- **Rosetta.** The runtime is x86_64; the CPU-side recording runs translated. Not the limit today
  (the graphics recording thread is ~50% busy), but a native arm64 build would help every CPU
  path. It is a separate project.

## Staged plan

Each stage keeps the game running and is measured before the next starts (Outpost Passage, default
settings, three 10 s windows, `measure.sh`).

**Stage 0: measure the GPU properly.**
- One frame captured in Xcode's Metal debugger, or an Instruments Metal System Trace with the
  shader timeline: GPU time per pass and per shader, occupancy, register spills, stall reasons.
- Decides the order of stages 2-4: stalls and serialisation point to stage 3; slow shaders point
  to stage 4.
- (The commit-feedback GPU times turned out to be unreliable, and xctrace's busy figure counts
  stalls; both need the shader-level view.)

**Stage 0 results (2026-12-09).**
- Xcode frame capture does not work on this build: commit feedback handlers crash the capture
  layer (the backend now commits without them under `MTL_CAPTURE_ENABLED`), mesh shaders with
  binary archives are refused (`DS_METAL_ARCHIVE=0`), and then GPUToolsCapture itself segfaults
  (`GTResourceTrackerProcessFunction`). Instruments' Metal System Trace times encoders but does
  not see Metal 4 encoder labels.
- The in-app profiler is safe now (query pools carved from at most 8 shared counter heaps):
  `DS_PROFILE_GPU=1 DS_PROFILE_GPU_STAMPS=seg`, `profile reset` / `profile report`.
- Outpost Passage, 120 frames: GPU batches 78 ms a frame of a ~100 ms frame, commands 69 ms,
  barrier/CP-write segments ~5 ms. The GPU is mostly busy, serially (one queue, ordered commits).
- No single hot spot: the top programs are 0.6-2.9 ms a frame each (cs 0x70089c1c00 2.9,
  0x7008946900 2.7, 0x700893aa00 2.3, 0x7008a05b00 1.9, ...; one 7.6 ms dispatch of
  0x70088ab600 a frame).
- Nearly all of them are wave64 programs in lockstep mode (votes through workgroup memory and
  barriers per lane-dependent branch, LDS barriers), 40-55 SPIR-V words per RDNA instruction.
  Metal reports `subgroup_modes_checked` false, so every program takes the portable mode;
  `DS_PLAIN_MODES=0` (the listed per-lane / no-lockstep programs) is image-correct on the M4 Max
  but changes nothing, none of the hot programs being listed.
- Verdict: shader code quality is the first lever (stage 4, and cheaper steps toward it: wave
  modes checked on Apple GPUs, fewer lockstep programs); queue concurrency (stage 3) second.

**Stage 0, second round (2026-12-09 evening).**
- Lockstep is not the big cost. `DS_LOCKSTEP=0` reached 18.5 fps, but its lighting came out
  black and the frame then did far less work (about 1.8k draws a frame instead of 5.6k). With a
  correct image, freeing 100 non-wave-mask lockstep programs (`DS_LOCKSTEP_FREE=<code hashes>`)
  gained about 0.6 fps and still changed the wet ground. Cheaper lockstep primitives (one atomic
  per subgroup a vote, two-slot wave64 exchanges with one barrier) changed nothing measurable.
- Encoder queue barriers are not the cost: applying the accumulated queue barrier only to the
  first encoder after a barrier (`METAL_STICKY_BARRIER=0`) changed nothing. Barrier-only segments
  cost about 7 us each, under 10 ms a frame.
- The title renders at 2560x1440 (output 3840x2160: the PS5's performance mode, 60 fps there).
  GPU time a frame: about 78 ms at 1440p, 49 ms at 720p, whose frame takes about 80 ms. So about
  49 ms of GPU work does not scale with resolution, and at 720p the GPU idles about 30 ms a
  frame (the CPU and synchronisation chain).
- A speed-up has to be checked against the work done per frame (draws and dispatches) and the
  image, not fps alone.

**Exact lane rewrites (2026-12-11): the barriers are the cost, not the instructions.**
- Exact, pattern-based rewrites of the wave64-on-32 emulation (`DS_LANE_FAST`, default off; each
  part separately: `ballot` = subgroup ballot shifted by the subgroup's base lane when it is an
  aligned half of the wave, checked at run time; `xchg` = a `v_readlane` pair shares one
  exchange; `actmask` = `ballot(true)` once a block; `ring` = vote ring index without UMod) and
  `DS_FUNNEL_LOADS` (unaligned loads read the second dword only when they spill). Shared
  translator, so Vulkan gets them too. Bit-identical in the GPU test `lane_fast_forms_agree`.
- They removed what they target in the hot programs' MSL (barriers 44→39, 67→64, ...;
  `ballot(true)` 53→7, 32→5, ...; every `% 3` and 64-bit shift) and changed nothing measurable:
  22.5 fps off, 22.5 all on, two rounds each on one save. Freeing the five hot programs from
  lockstep (not exact) gave 24.7. What lockstep costs is its workgroup barriers, which the exact
  forms must keep; the instructions around them are not the cost. Kept off.
- Shot diffs of all three arms, the inexact one too, were at noise (6-8) on one restored save:
  diffs above that seen earlier came from the shared test home's save changing between runs.
  A shot diff cannot tell an exact rewrite from an inexact one here; exactness needs a GPU test.

**Lane-emulation barriers: upper bound per kind, and what can be exact (2026-12-11).**
- Every workgroup barrier the translator emits is tagged with why it is there
  (`DS_BARRIER_CENSUS=1` lists them per translation). In the scene measured: 194 programs with
  barriers; 3606 vote barriers, 811 LDS-ordering barriers, 512 lane-read barriers, 483
  first-lane-read barriers, 323 ballot barriers, 159 init barriers and 6 `s_barrier`s, across
  131 lockstep translations (28 of them in wave-mask mode).
- Upper bound per kind (`DS_BARRIER_DIAG=<kind>` drops that kind's cross-subgroup part; inexact,
  diagnosis only). Pristine save, 1440p, rounds 2-3 of three:

  | Arm | fps | Gain | Shot diff (normal 13-16) |
  |---|---|---|---|
  | baseline | 22.97 | | 3-15 |
  | votes | 23.6 | +2.9% | 9-10 |
  | LDS ordering | 22.85 | 0 | 4 |
  | ballots | 25.0 | +8.9% | 45-49, visibly wrong |
  | lane reads | 2.6 | unusable | 31-44 |
  | all of them | 27.3 | +19% | 37-48 |

  Lane reads alone collapse: each half then reads a different light index while the ballots
  driving the same loops stay whole-wave, so the loops stop agreeing. The "all" arm also cuts
  work (each half walks only its own lights), so it overstates what barriers alone cost.
- Why most of it cannot be exact:
  - Ballots: the light loops take one light index from the whole wave's first active lane and
    apply it to all 64 lanes, so every lane sees the union of the wave's lights. That is real
    cross-half data flow. Split per half, each half sees different lights (the diffs above). It
    would be exact only when both halves hold the same light mask, which depends on run-time
    data, not on the code.
  - VCC branches (415 sites, 392 in loops; most of the votes in the hottest program): "if any
    lane passes, every active lane runs the region". The lanes that fail still compute and keep
    the result, so a half deciding alone gives other values. Making it exact would need
    value-level reasoning about later overwrites.
  - LDS ordering is worth nothing, and adjacent barriers do not exist to merge (0 in a block, 2
    at block heads). In-row DPP never produced a barrier.
- What is exact: `DS_SUBGROUP_VOTES=1` (`rdna::subvote`). A forward `s_cbranch_execz` is decided
  per 32-lane half with no barrier when its region has no side effect that ignores EXEC, no
  scalar write live after it, nothing needing the other half (LDS, lane reads, `s_barrier`, a
  nested workgroup vote) and no branch leaving it. A forward `s_cbranch_execnz` over a region
  like that is always taken. Structured translations only. That covers 1722 vote sites (638
  in loops). A barrier landing inside such a region falls back to the full vote. Proved by the
  GPU test `subgroup_votes_match_workgroup_votes`, which runs both forms of a synthetic wave64
  program on Metal (one half, both halves and no lanes active, with an LDS exchange between the
  halves) and compares the registers. `DS_EMU_CHECK` could compare only one hot program (0
  texels differ); the interpreter lacks the sampling instructions of the others.
- Measured (pristine save, 1440p, page words on, rounds 2-3 of three): 23.9 fps off and 24.2 on
  (+1.3%; every window on was above every window off). Shot diffs were 4-5, the movie test was
  clean (4 of 4 runs) and a 20-minute soak passed. Kept off by default (`DS_SUBGROUP_VOTES=1` to
  use it). The rest of the +8.7% that removing every barrier showed is not reachable exactly; the
  remaining lever is the shader codegen (Stage 4).

**Shader-input preparation on the graphics CP (`lean::prepare`), 2026-12-11.** At 720p + MetalFX
to 1440p with `DS_PAR=3`, the graphics CP thread is the limiter (87% busy, ~28.7 fps).
`lean::prepare` is 16.6% of its samples.
- The profiles run under Rosetta, so leaf PCs in our own code are not symbolised. Costs are
  located by call-site lines: `Reader::read_into`'s readability check (a call per read) and
  forwarding's `overlay` (per read: two thread-local lookups and a walk of the entries) were
  the bulk of the reads, not the per-word copy.
- `DS_FAST_READ` (on by default since 2026-12-11; `=0` turns it off, `=2` checks every memo answer
  against the full path):
  - a hit in the reader's kept spans answers inline;
  - forwarding is consulted through a per-preparation memo of the span the thread's entries lie
    in, valid while forwarding's `GEN` holds. Within a preparation the thread's held view moves
    only when the reader ends a stale entry, after which the memo is taken again.
  - The per-word volatile loads stay: one aligned 32-bit load per word, so a word the title
    writes meanwhile is never torn (a block copy could tear). They do not guard against
    unmapping; neither form does. Preparation does not hold `GUEST_READERS`, as before.
  - Results: `=2` found 0 of 669M answers differing. A/B over two interleaved rounds: 27.0 ->
    28.2 fps (median window, +4%). On the rebased build, three more rounds gave 28.3 -> 29.0
    (+2.5%). Shot diffs were normal, the movie test clean (7 of 7 measured) and a 20-minute soak
    clean.
  - One profiler run with it on froze at flip 3197: all queues idle with nothing pending, and the
    title stopped submitting. That is not the flip-2022 signature (graphics in
    WaitUntilSafeForRendering). The memo cannot reach polled memory: `Reader` serves shader
    inputs only, never CP label or fence reads. 26 repeats did not freeze: 13 with it on, 13 with
    it off (+1.6% on in the 20-run set). The freeze is tracked as its own issue. Freeze reports on
    macOS now sample every thread's stack, and condvar waits name their mutex and last signaller
    (`aaaece3`).
- Reusing a preparation (lever 1) was measured with `DS_LEAN_REPEATS=1` over 14.2M preparations:
  - 15.4% repeat the plan's last one on the thread with the same user data, and all but a few
    of those also read the same words;
  - 31.4% read the same words with other user data.
  - Proving memory unchanged without reading it again needs CPU write tracking, which is off
    (`DS_TRACK`; the title rewrites its descriptor and constant pages every frame). So any exact
    reuse reads every word again and compares. The reads and pointer walks are ~9-10% of the CP
    (with fast read on).
  - The result embeds user data (the SGPR data's prefix), the program address, the resource
    addresses, the read and unread ranges, the scalar loads' addresses, the mapping and image
    generations, and depth-view answers from the image cache's current state. So a match on
    words alone must still rebuild everything address-dependent, and skip reuse when depth
    views are involved.
  - What reuse could skip is `prepare_with`'s own work: decoding, specs, the translation lookup
    and filling the SGPR data, 4.2% self. On 47% of preparations, after the compare and the
    rebuilt `Found`, that is about 1-2% of the CP. That is under the 2% fps bar, so it is not
    built.
- The graphics CP's wait for its parallel-run workers is 3.7-4.2 ms a flip at `DS_PAR=3`, about
  0.43 ms a run at 9 runs a flip. Workers wait another 1.7-2.0 ms a flip for their submission
  turn. A sweep of the CP's chunk size (`DS_PAR_WEIGHT`, two interleaved rounds; flips in a
  20 s window) gave:
  - 0.5 (the default): the CP waits 4.1 ms a flip; 556 and 548 flips;
  - 0.75: 2.1 ms; 526 and 560;
  - 1.0: 1.1 ms; 521 and 547;
  - 1.25: 0.7 ms, but workers wait 12.6 ms a flip for their turn; 506 and 506.
  The CP records slower per command than the workers do. A larger CP chunk turns its wait into
  the workers' turn waits and a longer CP path. 0.5 is at the optimum, so cost-sized CP chunks
  and work stealing (worker chunks take ~1.9 ms against a 0.45 ms gap) were dropped.

**GPU profile at 720p + MetalFX to 1440p (`DS_PAR=3`, M4 Max), 2026-12-11.** Metal System Trace,
this process's GPU intervals only (WindowServer and other apps add 4-5 ms a flip to the trace).
- About 18 ms of GPU work a flip: compute 12.2-12.4, vertex about 2.5, fragment 3.1-3.3, with
  hardly any overlap among them. The GPU is busy about 51% of the time at 28-29 fps, so this Mac
  is CPU-bound. A GPU a quarter of this one would need about 72 ms a flip.
- About 80 compute and 188 render encoders a flip. An encoder per dispatch
  (`DS_GPU_LABELS=3`) adds about 5,000 encoders and 35 ms, about 7 us each, so that mode's
  per-program times hold only for large single dispatches. Instruments records our encoder
  labels for only about half the encoders, so per-program figures come from a sample.
- The top compute programs are 0.5-1.1 ms a flip each, most dispatched once a flip (cs
  0x700a73d600 or 0x700a76d600: the same program at another address, 0x7008a05b00, 0x70088ab600,
  0x700a726d00, 0x700892b200, 0x7008a95b00). The largest pixel programs are about 0.2 ms.
- Our own work is small: forwarding has none on the GPU, buffer updates and CP writes are well
  under 1 ms, fills and clears about 0.2 ms, MetalFX about 0.55 ms. Write marks (`DS_WRITE_MARKS=0`,
  timing only) change the GPU time within noise; their cost is on the CPU.
- Metal's compiler reports "spills" for nearly every translated compute program (64-912 bytes a
  thread; 70% of compute time is in such pipelines). They do not depend on the threadgroup bound:
  pipelines built with `maxTotalThreadsPerThreadgroup` set to the translation's local size
  (64) reported the same spill sizes, program by program, and the same GPU time (17.4-17.8 ms
  against 17.8-18.0 ms a flip, three rounds) and fps. Even trivial kernels report 16 bytes, so this is
  probably fixed stack use, not register pressure. Not kept.
- Render passes are not being reopened. The pass census (`DS_METAL_ROUTE_STATS=1`) finds no
  render encoder closed inside a begun pass. About 107 passes begin a flip, nearly all on
  different attachments; about 8.5 a flip follow a pass on the same attachments, all with compute work
  between them. Merging passes would save about 0.1 ms, so it is not built.

**Stage 1: GPU-side buffer descriptors.**
- Extend `gpu_res` from batched compute to every compute dispatch, then to draws: shaders load
  their V#s from guest memory through the page table; the CPU still resolves images.
- Removes the remaining buffer-descriptor waits without depending on forwarding.
- Exit: no "dispatch shader read" waits for buffer descriptors at the Outpost Passage; fps measured.

**Stage 2: GPU-side image descriptors.**
- Image table plus in-shader T# decode plus a miss path, as above. Starting with compute, which has
  no render-pass constraints.
- Exit: no record-time waits for T#s; misses counted and rare in steady state.

**Stage 3: native synchronisation.**
- One `MTL4CommandQueue` per PS5 ring that matters (GFX, and the ACB rings that carry work).
  `MTLSharedEvent` per label address, signalled by the writing queue's GPU work, waited on by the
  reading queue's.
- CPU command processors record past waits instead of sleeping in them (generalising the graphics
  CP's "past the wait").
- Command-buffer ordering by stage barriers within a queue instead of the completion chain.
- Exit: compute-queue label waits on the CPU gone; GPU idle gaps between dependent batches gone in
  the trace.

**Stage 4: direct RDNA → MSL.**
- A second back end of `rdna::translate` emitting MSL, starting with compute programs. The heavy
  ones are compute: lighting, froxel fog, GI.
- Pattern-level wave operations. A/B per program against the SPIR-V path, both for speed and for
  identical output in shots.
- Exit: the top ten compute programs by GPU time on the MSL path, each faster and pixel-identical.

**Stage 5: zero-copy surfaces.**
- Linear, natively formatted guest surfaces as textures over the guest buffer.
- Exit: fewer uploads and write-backs; no visual change.

## Risks

- **Correctness regressions are easy.** Every stage changes what the GPU sees. Screenshots at fixed
  places (`shot.sh`) and the existing pixel checks stay the gate for each one.
- **Miss handling for GPU-resolved images** is the least certain design point. If misses are
  frequent (streaming, new areas), the fallback has to be invisible.
- **Two shader back ends** double the translation surface. Mitigation: the MSL emitter shares the
  decoder, the analysis and the lane-model decisions; only the final emission differs, and the
  SPIR-V path stays available per program on Metal for A/B.
- **Metal 4 driver behaviour** under many queues and events is less exercised than single-queue use.

## Open questions

- Prior art: comments in `rdna::translate::native` mention a "native renderer" line of work
  (branch `native`, NATIVE-FINDINGS.md) with its own binding model. It is not in this repository or
  on its remote. If it exists in another checkout, its findings should feed stages 1-2.
- How many distinct T#s does a frame use, and how stable are they across frames and areas? This
  sets the size of the image table and the miss rate.
- Can every ACB ring map to its own Metal queue, or should they be multiplexed onto two (graphics
  and compute)?

### Stage 0, third round (2026-12-09 evening)

Timeline (`timeline 6`) at ~20.6 fps: the GPU is 80% busy; nearly all idle time is *starved*
(the next batch not yet committed): ~7.5 ms a frame, most of it before queue 0x50's batches,
whose CP waits on labels the graphics CP has not recorded yet. During those gaps the graphics
CP is recording (or waiting on its chunk workers), not waiting on the GPU. Outside them it
spent ~28% of its time waiting for a free batch slot.

- `slots_gfx` 12 on macOS (was 8): +1.0-1.4 fps (21.5-22.2), same work per frame, same image,
  about the same video memory (the slots are made on first use).
- Ruled out: thread QoS for the front end's threads (user-interactive: no change, so not an
  E-core problem); parallel compute-queue recording under the old front end (workers ran,
  no change).
- What is left is CPU recording cost: ~7 us per buffer-delta draw on the graphics CP, ~20 us
  for other draws, ~18 us per command in chunk workers; stage preparation ~4.5-5.7 us each
  (`preparations ahead`). The profile (`sample`) is flat across the per-command path, all of it
  x86 code translated by Rosetta. Contended global locks: the image cache (118k waits, 5.9 s in
  a 2-minute run) is the largest.

### Rosetta's share, and a proposed Stage 5 (native GPU front end)

A microbenchmark of the front end's kinds of work, the same Rust built for x86_64 (Rosetta) and
arm64 on the M4 Max: hash-map lookups 8.2 vs 5.0 ns, 64-byte copies 1.36 vs 0.86, heap
allocation and free 32 vs 15, branchy integer code 3.4 vs 1.4; locks, atomics and thread-locals
equal. So the per-command recording path costs roughly 1.6-2.4x what it would natively, and the
Metal driver's user-space half (AGX encoders) runs translated too. Allocation is only ~3-5% of
the recording threads' samples, so trimming it would not change the picture.

Where that leaves a frame (Outpost, 1440p, ~22 fps): GPU busy ~34 ms a frame; the rest is the
GPU starved by CPU recording. Recording at native speed would make the game GPU-bound, at ~29 fps
with today's shaders. Beyond that, the shader codegen (Stage 4) is the lever.

Proposed Stage 5: the GPU front end (CPs, recording, the Metal backend) in an arm64 helper
process; the title stays x86_64 under Rosetta. Guest memory is one shared-memory object mapped
at the same address in both processes, so command buffers, descriptors and labels need no
copies. Submissions, flips and the title's few synchronous GPU queries go through a shared-memory
ring. To settle before building it: write watching (mprotect in the title's process versus
reads in the helper), the HLE calls that reach into GPU state directly (videoout, the title
fixes that wait on GPU writes), the x86-only bits in the front end (`_rdtsc`), and crash and
teardown handling across two processes. This is a large change and needs a go-ahead first.
