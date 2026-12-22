# A Metal-native front end (2026-12-19)

Goal: Demon's Souls native on Apple Silicon at 60 fps, rendering 1280x720 with MetalFX to the
screen's size. Metal does not have to follow the Vulkan HAL's shape where another one is cheaper.

## Where the frame goes (M4 Max, native arm64, 720p, `recomp` 7b38e607)

- 34-37 fps (27-29 ms a frame). With MetalFX 720p -> 1440p: 33.9 fps; the image looks HD.
- The GPU does ~10.4 ms of real work a frame (Metal System Trace, depth-0 union). It is idle the
  rest, waiting for commands.
- The title's own CPU work is not the limit: its main thread waits 100% of the time in
  `sceKernelWaitEventFlag`; its job workers sleep ~78%.
- The `gpu-gfx` thread (PM4 command processor) is the critical path:
  - ~53% recording commands (draws ~29%, dispatches ~12%);
  - ~24% waiting for its parallel workers' chunks (`Cp::past_settle` -> `par::Run::collect`);
  - ~3-7% waiting for the title to submit, ~1% waiting for the GPU.
- ~2600 draws and ~2000 dispatches a frame at ~6-7 us each.
- Parallel workers are ~70% idle: most runs are under 32 commands, cut by the title's
  handshakes (dispatch, EVENT_WRITE 0x7, WRITE_DATA, WAIT_REG_MEM).
- Inside a draw (`Exec::draw_inner`, samples):
  - shader preparation (`shaders_lean::prepare_with`, `Reader::read_into`) ~25%;
  - Metal `render::draw` ~13%;
  - `bind_stage` ~13% (`snapshot_as` memmove ~60% of it, the `images::with` lock, view lookups).
- Copies made at record time, per frame:
  - ~4,500 buffer snapshots, ~26 MB;
  - index buffers snapshotted for ~84% of draws, ~4.3 MB.
- Draw repetition: 81% of draws have the previous draw's context registers; 69% also its
  programs and primitive type.

To reach 60 fps, `gpu-gfx` must produce a frame in under ~16 ms, so ~11 ms of its time has to go.

## Facts that shape the design

- **The title builds commands through our HLE.** DeS calls `sceAgcDcb*` / `sceAgcCb*`
  (`hle/libs/agc_cmd.rs`, 149 writers) on its job threads; those write the PM4. So the
  producer runs on the title's threads, which are mostly idle.
- **Unified memory.** Guest memory is imported as no-copy shared `MTLBuffer`s. The GPU reads
  guest pages in place, through a GPU page table (`gpu/pagetable.rs`).
- **Snapshots exist for lifetime, not visibility.** The title reuses ring memory (constants,
  transient vertices) before the GPU has run the work that read it. A camera-constants and
  sky-dome failure is recorded at `exec.rs:1559`.
- **Write tracking.** FE2's write-tracking front end does not start on macOS native: its
  write-back self-test refuses imports not aligned to 16 KiB. Apple pages are 16 KiB, guest
  pages 4 KiB. Tracking needs its own design here, for example card marking in the native
  translator's stores, which are ours.
- **Per-title patches** (`crates/title-packs/packs/*/cpu.patches`) may hook the title's code to run it
  efficiently without changing its features.

## Work, in order

Prefer Metal renderer changes that apply across titles. Workload-specific techniques have
individual switches. A title-specific hook lives in its title pack and has its own toggle.

Keep behavior-preserving changes that make the renderer easier to read or maintain, even
when measured FPS is flat. When two implementations perform about the same, choose the
more practical one based on correctness, complexity, and maintenance cost.

Each experiment is A/B'd at 720p in gameplay (`tools/run-to-gameplay.py`, two runs per arm),
with screenshots compared at the same place.

### 1. Runs that go on through the title's own handshakes (generic)

`gfx_handshakes` (`cp.rs`) keeps graphics runs open through plain RELEASE_MEM labels and waits.
It is FE2-gated. Enabled on Metal it gained nothing, because DeS's runs then end at WRITE_DATA.

- Extend the graphics planner and `run_chunk` to hold small WRITE_DATA label writes as
  `compute_pass` already does for compute queues (`COMPUTE_PASS_WRITE`, `Exec::gpu_cp_write`).
- Pass waits for values the run itself wrote.
- Audit the FE2 assumptions so the gate becomes "FE2 or unified memory".
- Keep the run boundaries listed by Codex: CPU-written labels, interrupts, GPU-written PM4 or
  descriptors the CPU must read, and indirect arguments not handled on the GPU (`HS_ARG_PAGES`).

Expected: most of the 24% collect wait, 2-4 ms of the critical path; workers busier.

### 2. Lifetime-aware snapshots (generic first, per-title allocator hooks if needed)

~26 MB a frame of copies, most of them of memory that does not change before the GPU reads it
(index buffers of static meshes above all).

- Census by owner first: which allocations are snapshotted, how often unchanged.
- Skip copies for memory proven stable until the GPU completes. Mechanisms, cheapest first:
  - generations from the title's allocator (per-title hook on its ring reset/retire);
  - write tracking at 16 KiB through the native translator.
- Share one snapshot per allocation generation across draws.

Expected: 0.5-2 ms, more when combined with 4.

### 3. A cache of translated draws and dispatches

- Key: register state, kept incrementally in `Cp::write_reg`.
- Validated by the words preparation read (`Found`, `words_unchanged`).
- A hit skips preparation and binding construction. It still records resource uses, barriers
  and pending image work.
- Measure the hit rate first (`DS_LEAN_REPEATS=1` in a profile window).

Expected: 2-5 ms.

### 4. GPU-resolved descriptors (the architectural step)

- V# buffer descriptors and scalar loads are read by the shaders from guest memory through the
  page table. Existing parts: `Spec::gpu_loads`, `gpures.rs`, `DS_GPU_DATA_LOADS`.
- Textures and samplers stay CPU-made objects, reached through a persistent, read-mostly
  resource-ID table (Metal 4 argument tables). The global `images::with` lock leaves the hot
  path.
- Needs 2's lifetime classes: what the GPU reads at execution must still be there.

Expected: 3-7 ms.

### 5. Metal-specific encoding

- Write the final argument-buffer layout directly, bypassing `reserve` and `bind_descriptors`.
- Use indirect command buffers for runs of compatible draws.
- Fewer render-encoder reopenings (~700 encoders a frame, median 2.6 us of GPU work).

Expected: 1-3 ms CPU, plus GPU gaps.

### 6. Agc-level records (title threads do the decoding)

- `emit()` keeps a sidecar record of what it wrote, invalidated by patch functions and title
  stores.
- The command processor consumes valid records instead of re-decoding.
- This moves work to the title's idle job threads.

Expected: 0.3-1.5 ms alone; more as an input to 3.

The savings overlap; 1 + 3 + 4 together are the route to ~16 ms.

## Tried and not kept (2026-12-19)

- Codex's six front-end hot-path changes (7b38e607): kept, within noise.
- `DS_SUBMIT_HOLD=0`: about +1 fps, within noise; not changed.
- `gfx_handshakes` without the FE2 gate: 35.0 / 33.8 fps against 34.9; runs end at WRITE_DATA.
- `DS_FE2=1` native: front end 2 refuses to start (16 KiB import alignment); 26 fps.
- PAR tunables (`DS_PAR_MIN`, `DS_PAR_FLOOR`, `DS_PAR_WAKE`): no gain.

## Step 1 attempts (2026-12-19 night): shelved

- 4cc6d6dc (branch `recomp-hs-codex`): graphics runs hold WRITE_DATA labels and own-label
  waits on Metal (`DS_GFX_HANDSHAKES=1`).
  - Runs under 32 commands fell from ~370k to ~117k.
  - But 14k worker chunks stopped on CPU reads of an earlier chunk's writes, and half the
    stretches past runs were dropped.
  - 27.0 / 24.1 fps against 32.6 / 28.7 off, with heavy flicker.
- 8f2a1656 (branch `recomp-hs-codex2`): conservative fix. Labels and waits go back to the main
  CP; only GPU-only flushes stay in runs, each ending the render pass with a barrier.
  - Runs then all end at 0x9F / 0x63 (<192 commands); parallel recording nearly stops.
  - 23.3 / 24.0 fps against 34.9 / 33.0.
- Lesson: on Metal a held flush costs a render-pass end. The handshake reads are the CP's own
  reads of labels and descriptors, which a worker cannot see before the earlier chunk's GPU
  write. Going through them needs those reads served from the planned values (a symbolic label
  map) for every read kind, not only WAIT_REG_MEM. Revisit after steps 3/4 shrink per-command
  cost.

## How DeS builds its frame (census `DS_CB_STRUCTURE=1`, branch `recomp-cbs-census`, 2026-12-20)

Per gameplay frame (three frames, nearly identical):

- **Graphics queue:** 22 separate `sceAgcDriverSubmitDcb` submissions, ~6460 draws and ~3060
  dispatches in all.
  - Each submission is built mostly by one job thread (CPU1, CPU3, CPU5, CPU6, ...); the
    submits themselves come from job threads.
  - The big ones hold 1719, 1378, 1016, 652, 456, 407 and 359 draws, plus one with 1793
    dispatches.
- **Compute rings 0x20-0x50:** 3-4 submissions each, all self-contained in register state.
  0x50 holds 1192 dispatches.
- **State crossing graphics submissions** is small and fixed:
  - ~70 registers: SH 0xA0-0xAB (every draw), SH 0x244-0x24F (every dispatch), UC 0x24A;
  - no submission begins with a full state block.
- **Labels:** within a submission 3-5 waits and a few flushes (event 0x7 / 0x10). Per frame,
  ~290 waits are on labels written in the same submission and ~80-140 on labels written in
  another submission or on another queue.

So the frame is about 22 large, mostly independent pieces, each built on its own thread.
What links them is a small inherited register block and ~100 cross-piece label waits.

**Direction: submission-parallel translation.**
- Each submission is translated to Metal on its own worker as soon as it is submitted. Its
  inherited registers come from the previous submission's walked end state, checked at its
  turn, as `par::commit` checks chunks today.
- Waits on labels the same submission wrote become in-order GPU barriers (one queue).
- Waits on labels from other submissions or queues become GPU-side waits (Metal events signalled
  by the writer's promise), not CPU stalls.
- Only packets whose values the CP itself must read (COND_EXEC, indirect arguments not resolved
  on the GPU, CP reads of labels) keep a CPU-side dependency.
- Per-title knowledge, if needed: which inherited registers are frame-constant, from the
  title's frame setup code (hook).

## Submission-parallel prototype (2026-12-20, branch `recomp-subpar-proto`, `DS_SUB_PAR=1`)

Five Codex iterations, each A/B'd at 720p MetalFX in gameplay:

| Commit | On (fps) | Off (fps) | What limited it |
|---|---|---|---|
| f40423f2 | 21.5 / 21.4 | 29.9 / 32.2 | RELEASE_MEM, context-state and indirect draws ended chunks (23 commands each) |
| 7c7ce3fd | 11.8 / 11.7 | 33.5 | every CPU-read indirect draw a serial boundary; old par runs off |
| bacc0d4f | 33.0 / 32.3 | 34.2 | parity; backoff hid failures; 0.7% worker use |
| 3f732338 | 25.0 / 24.3 | 34.3 | 75% of commands in ~310-command chunks, but serialized |
| b875b3ff | 24.5 / 24.0 | 32.7 | lookahead 7, past-wait recording, yet 0.94 chunks in flight on average |

The last line is the finding. Even with a lookahead of 7 and recording past external waits,
fewer than one chunk is in flight on average: more than one piece of work is rarely available
at a time. The 22 submissions a frame do not queue up. They seem to arrive one by one as the
title builds them, and the title waits on GPU results between them (its main thread waits 100%
in an event flag).

Next: measure the frame's critical path across threads (submission arrival, translation, GPU
execution, the title's waits on labels) before more front-end work. If it is a
title -> GPU -> title latency chain, translation latency per submission matters, not throughput
across submissions.

## Critical path, native (2026-12-20, `DS_CRITPATH=1` + `tools/critpath.py`, 59 flips, 720p MetalFX)

- 31.4 ms per flip. The graphics CP is blocked only 0.14 ms per flip.
- The compute rings are blocked 11-23 ms each, almost all on graphics labels not yet recorded
  while the graphics CP runs. That is idle time, not critical path, as in the 2026-12-10 stage-0
  results.
- **The GPU's command buffers are busy 24.3 ms per flip** (idle 7.1). The xctrace "depth-0 union"
  of shader work (~10.4 ms) undercounted what the GPU does per frame.
- GPU time is mostly independent of resolution: 1440p 28.5 fps against 720p ~35.
- Route stats per frame:
  - ~3150 vertex-route draws (2.5 M vertices);
  - ~3080 mesh-route draws (NGG as Metal mesh shaders, 4 M vertices);
  - ~130 render passes;
  - no reopened passes;
  - ~10 passes a frame reloading after compute work.

So 60 fps needs two halvings, not one: the CP's recording (~31 ms) and the GPU's per-frame
time (~24 ms, mostly geometry, compute and per-draw overhead rather than pixels).
Submission-parallel recording alone could not reach it even if it worked perfectly.

## Baseline on main (2026-12-21, `mac-port-baseline`, gpu::hal::metal, native arm64, 720p MetalFX)

- 33-36 fps warm (single runs vary ±1.5 fps at the same spot; A/Bs need two runs per arm).
- `gpu-gfx` is on the CPU ~64% of the frame (xctrace Time Profiler, 10 s): ~18 ms of ~28.6.
  Self-profile (`cpu-profile-now`): 21.3 ms thread CPU a flip; waits 4.9 ms (parallel chunks
  1.8, batch 0.9, batch slot for the GPU 0.9, held chunks 0.85).
- Its CPU by area: draws 39%, dispatches 20%, shader preparation 12%, resource sync 11%
  (`forward::uncovered` rebuilding its per-thread entry list on every generation 6%), binding
  10%, snapshot copies (`snapshot_as` memmove) ~5%, Metal driver ~17% (render encoders opened
  2.8%, `writeTimestampIntoHeap` 1.9%: each a throwaway compute context).
- Graphics workers (7) are each on the CPU only 25-30%.
- GPU command buffers busy ~22 ms a flip (`DS_CRITPATH` timeline); compute CPs blocked 18-28 ms
  a flip on graphics labels not yet recorded.

Tried, no measurable change (two runs each): user-interactive QoS for the front-end threads;
fat LTO + `target-cpu=apple-m4`; `DS_BATCH_STAMPS=0`. Small per-call costs do not show at
this noise level: the remaining route is structural (sections 3 and 4: skip preparation and
binding for repeated draws; GPU-resolved descriptors), with the GPU's ~22 ms next.

## Repeated draw stages on Metal (2026-12-21)

Before the change, consecutive draws shared context registers, programs and primitive type
69.0% of the time in gameplay. The `DS_LEAN_REPEATS=1 DS_STEP_LAPS=1` census counted
773,076 of 4,919,133 lean stage preparations (15.7%) with the same user data, guest words
and translation as the last preparation of their plan on that recording thread. This census
includes dispatches. It measures a stricter form of repetition than the draw-state counter.

`DS_DRAW_CACHE=1` enables a last-preparation cache for the vertex and pixel stages on Metal.
Register writes advance each affected stage's epoch. Reuse also requires matching draw
specialization, shader registrations, configuration, mappings, depth views and guest words.
An overlapping forwarded copy takes the regular preparation path. The cache starts retaining
live preparations after a register key repeats. Draws still run the regular shader-read
synchronization, barriers and pending image work. Sampled image and sampler bindings from the
view memo can be reused within their frame and generations. Buffer placement, snapshots and SGPR
uploads are done for each draw so transient data has the right lifetime. The existing
empty-pixel shortcut stays active. Compute dispatches keep their preparation path, including
their thread-sized, joined and LOD-measuring variants.

Two runs per arm used the same native arm64 release build and the 720p MetalFX gameplay
save. Each FPS measurement preceded a separate 10-second `cpu-profile-now` window.

| `DS_DRAW_CACHE` | Gameplay FPS | `gpu-gfx` thread CPU (ms/flip) |
|---|---:|---:|
| Off | 35.2 / 35.5 | 21.08 / 21.06 |
| On | 35.9 / 36.8 | 21.30 / 20.57 |

Across both cache-on profile windows on `gpu-gfx`, 80,371 of 841,623 eligible stage
preparations hit (9.55%). Vertex hit 2,097 / 497,695 (0.42%), pixel hit 78,274 / 343,928
(22.76%), and sampled bindings hit 699 / 9,278 eligible probes (7.53%). The empty-pixel
shortcut is outside these preparation counts. The mean gain of 1.0 fps is within the
±1.5 fps run noise. Mean thread CPU fell by 0.14 ms/flip, with the on runs straddling
both off runs. The switch stays off by default.

The local picture check compared three successive gameplay captures per on run with a
capture from each off run. Cache-on to cache-off mean RGB differences were 0.65–2.36
on a 0–255 scale, comparable to the 1.77 difference between off runs and the variation
between successive on captures. The sampled frames showed no large image changes.

## Per-draw input census and snapshot-backed stage reuse (2026-12-21)

The Metal census (`DS_GPU_PERDRAW_CENSUS=1`) compares adjacent preparations of the same
stage on `gpu-gfx` when the address and translation match. It counts user SGPR dwords, scalar
results by upload slot, and resolved resource descriptors. A changed address can count as
a changed read range even when the bytes at both addresses are the same. The census excludes
translation changes, so its descriptor rates describe variation within a specialization.
The following counts came from one 10-second gameplay window with the existing draw cache.

| Input | Changed / compared | Changed |
|---|---:|---:|
| User SGPR dwords | 416,490 / 1,349,397 | 30.9% |
| Data-only scalar dwords | 55,189 / 7,230,070 | 0.76% |
| Other scalar dwords | 1,025,902 / 9,599,296 | 10.7% |
| V# descriptors | 455,794 / 788,727 | 57.8% |
| T# descriptors | 48,178 / 503,302 | 9.57% |
| Samplers | 0 / 238,801 | 0% |
| Stage read ranges or guest words | 276,293 / 457,935 | 60.3% |

The CPU needs resource pointers and descriptors to track hazards and choose the right
bindings. Typed buffers also specialize on format and destination select. T# descriptors
select the Metal texture, dimension, numeric class, depth view and, for stores, channel
order. Sampler words select the Metal sampler. Scalar loads that feed these values or a
pointer used to find them retain the regular reader. The analysis marks scalar results that
feed neither descriptors nor pointers as data-only. User words outside those CPU
dependencies can go straight into the draw's SGPR upload.

`DS_GPU_PERDRAW=1` enables the Metal draw cache and excludes user-data writes from the
stage epochs. Each cached stage checks its own CPU-dependent user words and guest reads.
A stage can refresh a trailing run of data-only scalar loads with direct pointer roots
into the draw's SGPR snapshot while reusing its translation and resolved resources. The
refreshed ranges still participate in shader-read synchronization. Indirect base-instance
overrides, ambiguous descriptors and forwarding overlaps use the regular preparation path.
The switch defaults to off.

This experiment still copies data-only scalar loads on the CPU and uses the existing V#
binding and snapshot path. It establishes the state and payload split for a later
GPU-resolved path. The census points to V# resolution as the larger opportunity. The
current page table maps the live guest bytes, and the renderer has no ownership or
generation proof that those bytes survive ring reuse until execution.

The first A/B used `DS_DRAW_CACHE=1` in both arms. The extra census run was excluded
from the FPS and CPU comparison. Each gameplay measurement preceded its 10-second
`cpu-profile-now` window.

| First prototype | Gameplay FPS | `gpu-gfx` thread CPU (ms/flip) | Stage hits |
|---|---:|---:|---:|
| Off | 37.0 / 37.2 | 19.76 / 19.88 | 83,055 / 872,954 (9.51%) |
| On | 36.6 / 36.7 | 20.02 / 20.11 | 114,053 / 881,250 (12.94%) |

Vertex-stage hits rose from 0.42% to 6.49%. Pixel-stage hits stayed near 22%.
Shader preparation took 2.26–2.28 ms/flip with the switch on, against 2.29–2.30 off.
Draw emission rose from 4.57–4.59 to 4.82–4.84 ms/flip in the self-time report.
The sampled-binding memo was probed 124,293 times in the two enabled windows and used
718 bindings. The follow-up skips these probes for stages with no sampled bindings and
keeps the memo eligible when refreshing scalar data preserves the translation and
resource descriptors.

The final A/B used the same 720p MetalFX save, test home and native arm64 release
binary for both arms, in off/on/on/off order.

| `DS_GPU_PERDRAW` | Gameplay FPS | `gpu-gfx` thread CPU (ms/flip) | Stage hits |
|---|---:|---:|---:|
| Off | 37.1 / 37.1 | 19.98 / 20.51 | 83,027 / 879,708 (9.44%) |
| On | 37.2 / 36.9 | 19.92 / 20.15 | 115,353 / 886,421 (13.01%) |

Vertex hits rose from 0.42% to 6.58%, and pixel hits moved from 22.39% to 22.19%.
The enabled arm's sampled-binding probes fell to 49,235 in two windows, with 724
hits. Shader preparation self time was 2.29–2.32 ms/flip off and 2.22–2.25 on.
Draw emission self time was 4.51–4.52 ms/flip off and 4.72–4.77 on. The small CPU
difference across arms is within the run variation. FPS was unchanged at the observed
precision of the experiment.

For the local picture check, three gameplay captures per run were compared at
480x270. Across arms the mean absolute RGB difference was 1.06–5.35 on a 0–255
scale, compared with 2.27–5.27 between baseline runs. The largest mean difference
in a 60x45 block was 21.84 across arms and 21.33 across a pair of clean baseline
runs from the first A/B. The sampled pictures showed comparable variation. These
captures sample the scene at discrete times. The PNGs were deleted after comparison.

## Metal page-table reads from V# snapshots (round 2)

The round 1 census found that 455,794 of 788,727 V# comparisons changed (57.8%).
A raw V# contributes a base, stride and range to the generated buffer access. Typed
buffer operations also depend on format and component selection. The CPU continues
to use the descriptor's range for import validation and write ordering.

`DS_GPU_VSHARP=1` is opt-in on Metal with `DS_GPU_PERDRAW=1`, which enables the
draw cache. A selected shader reads the four V# dwords from the draw's SGPR upload,
decodes the descriptor and looks up the data address through the GPU page table.
The stage keeps its normal bindings for other resources. The experiment selects
read-only raw dword loads whose bounded ranges fit within a single import and whose
normal bindings already read the guest bytes in place. It keeps the existing
placement path for buffers that may need a data snapshot, copy or shadow.

A draw snapshots the V# itself because a later title write can replace the descriptor
before the shader executes. The experiment still resolves and checks each descriptor
on the CPU before choosing a shader variant. It therefore measures replacing the Metal
buffer binding with a GPU page-table lookup while retaining the existing descriptor
capture and hazard model. Removing those CPU reads requires a lifetime guarantee for
the descriptor bytes and the ranges they can name.

Two runs per arm used the 720p MetalFX gameplay save and the same release binary,
in off/on/on/off order. Both arms enabled `DS_GPU_PERDRAW` and `DS_DRAW_CACHE`.
Each 45-second FPS window preceded a separate 10-second `cpu-profile-now` window.

| `DS_GPU_VSHARP` | Gameplay FPS | `gpu-gfx` thread CPU (ms/flip) | Draw-stage cache hits | GPU V# bindings |
|---|---:|---:|---:|---:|
| Off | 36.6 / 37.0 | 20.55 / 20.28 | 113,788 / 859,706 (13.24%) | 0 / 2,499,987 |
| On | 36.2 / 36.0 | 20.28 / 20.11 | 111,463 / 856,986 (13.01%) | 161,925 / 2,441,669 (6.63%) |

Binding counts cover resolved draw V# resources on `gpu-gfx` during the profile
windows. Mean thread CPU fell by 0.22 ms/flip and mean FPS moved from 36.8 to 36.1.
Shader preparation self time was 2.27–2.33 ms/flip off and 2.24–2.27 on. Resource
binding was 2.11–2.13 off and 2.07–2.11 on. The differences are small relative to
run variation and the stage-cache hit rate stayed close to 13%. The experiment
leaves CPU-side descriptor preparation on the critical path.

The local picture comparison used three gameplay frames per run at 480x270. Across
arms, mean absolute RGB differences were 1.87–6.63 on a 0–255 scale, compared with
4.44–7.20 between baseline runs. The largest mean difference in a 60x45 block was
22.70 across arms and 23.13 between baseline runs. The sampled frames were consistent
with baseline variation. These still frames cover discrete points in time. The
reported page-table miss counter stayed at zero in the enabled runs. All twelve
comparison PNGs were deleted.

## Graphics command processor waits (2026-12-21)

The Metal immediate executor's `cpu-profile-now` report now counts time in
the submission queue's idle wait and contended acquisitions through
`LockStat` on `gpu-gfx`. The first 10-second profile covered 355 flips at
720p MetalFX after a separate 35.7 fps gameplay sample.

| Per-flip time | ms |
|---|---:|
| Wall clock | 28.18 |
| Scheduled thread CPU | 20.10 |
| Wait for a graphics batch slot, beginning before GPU completion | 1.77 |
| Collect normal worker chunks | 1.59 |
| Wait for a title submission | 1.26 |
| Wait for batch completion | 0.88 |
| Collect held worker chunks | 0.51 |
| Poll labels | 0.26 |
| Contended write-log locks | 0.058 |
| Contended image-cache lock | 0.028 |

Named waits accounted for 6.34 ms/flip elapsed. Some waits spin or do CPU
work, so the named durations and scheduled CPU time can overlap. The lock
figures cover contended acquisitions through the existing lock counters.
They do not include time executing inside the locks. The combined 0.086
ms/flip of measured image-cache and write-log contention put a deeper
graphics slot rotation ahead of splitting those locks for this scene.

### Graphics batch slots

The immediate Metal executor accepts `DS_GPU_SLOTS_GFX=24` for a deeper
graphics rotation. The default is 12. The slot release and reuse checks
apply at either depth.

Two gameplay samples per arm used the same native arm64 release binary,
save, and 720p MetalFX settings, in 12/24/24/12 order. FPS windows lasted
40–45 seconds. Each was followed by a separate 10-second CPU profile.

| Graphics slots | FPS | `gpu-gfx` thread CPU (ms/flip) | Slot wait (ms/flip) | Wait for batches writing inputs (ms/flip) |
|---:|---:|---:|---:|---:|
| 12 | 36.2 / 35.8 | 20.67 / 20.69 | 1.57 / 1.60 | 0.52 / 0.55 |
| 24 | 36.7 / 36.8 | 20.78 / 20.78 | 0.00 / 0.00 | 1.63 / 1.97 |

The 0.75 fps mean difference is within the established ±1.5 fps run
variation. With 24 slots, more command recording fit ahead of the GPU,
and the CPU spent more time waiting for batches that wrote its input
data. The deeper rotation remains opt-in. Normal and held chunk
collection still cost about 2 ms/flip across both arms.

One gameplay frame per run showed consistent scene geometry. At 480x270,
the mean absolute RGB differences across arms ranged from 0.54 to 1.39
on a 0–255 scale. The two 12-slot frames differed by 1.06. All captures
were deleted after comparison.

### Graphics worker handoff

The Metal `cpu-profile-now` report splits normal and held collection into
chunks already ready and chunks whose readiness flag the graphics CP still
had to wait for. The worker samples its post time under the existing
result lock just before storing the result. For a chunk that was still
unposted, the report splits collection time at that timestamp, beginning
at the CP's first readiness check. It also reports the time to take all
results, including the result-lock acquisition. The pre-post time can
include worker scheduling, recording and, for normal chunks, waiting for
the chunk's turn and submitting its batches.

The committed baseline ran at 35.5 fps with 20.60 ms of scheduled
`gpu-gfx` CPU per flip. Its before- and after-profile captures showed the
expected colors. The first final-binary run at the default split matched
those captures with mean absolute RGB differences of 0.76 and 0.69 at
480x270 on a 0–255 scale. The earlier yellow-green tint did not recur in
that comparison.

The split test used the same native arm64 release binary, save and 720p
MetalFX settings in 1/2/2/1 order. Gameplay FPS windows of 40–50 seconds
preceded separate 10-second CPU profiles.

| `DS_PAR_SPLIT` | Gameplay FPS | Scheduled `gpu-gfx` CPU (ms/flip) | Before post (ms/flip) | Post to observation (ms/flip) | Taking results (ms/flip) |
|---:|---:|---:|---:|---:|---:|
| 1 (default) | 35.0 / 35.5 | 21.07 / 20.52 | 2.09 / 2.65 | 0.46 / 0.47 | 0.011 / 0.011 |
| 2 | 33.0 / 34.6 | 20.56 / 19.39 | 5.17 / 4.50 | 1.16 / 0.81 | 0.022 / 0.019 |

The timings sum normal and held collection. At the default, 82–85% of
collection time elapsed before the worker posted. Split 2 increased
collections from about 68 to 108 per flip. Normal-chunk wait increased
from 1.93–2.52 to 4.54–5.17 ms/flip, and held-chunk wait increased from
0.62–0.64 to 0.80–1.20 ms/flip. Scheduled graphics CPU fell by 0.82 ms/flip
on average, while mean FPS fell by 1.45, close to the established run
variation. Keep the default split of 1.

All sampled frames showed the expected scene geometry. The first split-2
run was brighter both before and after profiling, with RGB differences
of 7.96 and 9.91 against the corresponding baseline frames. The second
split-2 run and the second default run were within 1.52 of the
corresponding baseline frames. The brightness change did not reproduce,
and its source and the source of the earlier tint remain unknown. These
stills sample discrete times. The comparison images were deleted.

The default Metal release build, Vulkan and `metal-native` release
checks, 19 command processor tests and crate dependency rules all passed.

### Input waits and forwarded-copy readers (2026-12-21)

The Metal profile now names the writer of a batch that `gpu-gfx` waits
for before reading its inputs, and that batch's progress. In a 36.6 fps
census almost all of it (0.66 ms/flip, 0.8 waits a flip) was a dispatch
shader read waiting on compute queue `gpu-acb0x20` while its batch ran
on the GPU. This is GPU-side latency, not CPU contention. The image cache
and write-log locks together cost about 0.07 ms/flip, so splitting them
is not worth it.

A 10-second Time Profiler sample in gameplay put `forward::uncovered` at
6.7% of `gpu-gfx` samples and 5.8% across the graphics threads and
workers. Every change to the forwarded entries (hundreds a frame) made
readers rebuild their copy of up to 256 entries: three `Arc` clones per
entry, then the drops, while other threads spun or slept on the lock
of the on-demand shared copy. Two behavior-preserving changes:

1. Each entry's forwarded data (base, words, old words, earlier copies)
   is one `Arc<Fwd>`. `uncovered` fell to 5.4% of `gpu-gfx`, but the
   lock spinning remained.
2. The writer publishes the readers' list in `note_span`, under the
   entries' lock before `GEN` moves. Readers only clone the list's `Arc`.
   `uncovered` fell to 2.0% of `gpu-gfx` and the publishing cost 3.1%,
   for 5.1% net against 6.7%. Across all graphics threads the forwarding
   cost fell from 5.8% to 3.1%.

| Arm | Gameplay FPS | Scheduled `gpu-gfx` CPU (ms/flip) |
|---|---:|---:|
| Baseline | 35.9 / 36.2 / 34.8 | 20.19 / 20.44 / 19.75 |
| 1: shared `Fwd` | 36.4 / 36.3 / 34.9 | 19.66 / 20.19 / 20.43 |
| 1 + 2 | 35.0 / 34.8 | 20.72 / 20.64 |

The third baseline and third arm-1 runs came last, after the 1 + 2 runs.
All arms fell about 1 fps over the session, so the 1 + 2 runs compare
with those. FPS and scheduled CPU do not resolve a change of this size.
The changes are kept for the profiler result and simpler code. All frames
showed the expected geometry. One arm-1 frame was brighter (6.3 against
the others, which were within 1.0–1.7 of one another), like the
unexplained one-off brightness change in the split-2 runs. Forward tests,
Vulkan and `metal-native` checks and the crate dependency rules passed.

### What repeats between frames (censuses, 2026-12-21 night)

Three censuses ask which translation work could be skipped by recognizing
repetition. All are off by default.

**Command stream (`DS_PM4_CENSUS=1`).** Compared with the last submission at
the same address and size, 1.84 M of 44.06 M command dwords differed (4.17%).
No buffer repeated byte for byte. Almost all differing dwords were in
`SET_SH_REG` (`0x76`: 1.57 M): user-data registers, mostly pointers and
per-draw constants. Next were `0x25` (141 k) and `0x49` (52 k). The title
rebuilds the same skeleton every frame with new user data.

**Per-draw inputs by stream position (`DS_LEAN_POS=1` with `DS_STEP_LAPS=1`;
new).** Each lean stage preparation is compared with the last one at the same
packet address and plan, normally the previous frame's. Of 29.4 M with an
earlier one there:

| Input | Same as last frame |
|---|---:|
| User data | 5.08 M (17%) |
| And the words the preparation read | 1.08 M (3.7%) |
| And the translation | 0.48 M (1.6%) |
| Words and translation, other user data | 2.71 M (9%) |

The repeated skeleton does not carry the inputs the preparation reads.
Replaying a stage preparation by stream position is not viable. Per-program
structure is already cached (R2 templates). What changes is data.

**Buffer snapshots (`DS_SNAP_CENSUS=1`; new).** Per call site, each snapshot's
bytes are compared with the last snapshot of the same `(base, size)`:

| Site | Snapshots | MiB | Same as last |
|---|---:|---:|---:|
| `cpu_snap`, read-only buffers ≤ 64 KiB (`exec.rs`) | 3.49 M | 24,758 | 2.67 M (76%), 20,031 MiB (81%) |
| Index buffers (`draw.rs`) | 1.34 M | 2,292 | 1.02 M (76%), 1,620 MiB (71%) |

The run's totals were about 33 MiB of snapshots a frame. About 80% of the bytes
are what the title already left at that range, yet each batch copies them
again. Cross-batch reuse needs proof that the range is unchanged:

- The shared batch-start cache (`precache`) uses write watching. On the
  default Metal build, write watching is unavailable: the native arm64 fault
  watch is compiled only with `metal-native`. Earlier `metal-native` runs
  measured ~11-15 k faults a flip, 10-14 ms in the handler, on pages the
  title rewrites.
- Comparing the guest bytes with a kept copy (cached shared memory) is exact
  and needs no faults. A match binds the kept copy without writing a new one.

Next: kept snapshots with byte comparison (`DS_SNAP_KEEP`, Metal only, off by
default). Batches hold the copies they bind until they complete, as they do
`precache` chunks. Then write watching on the default Metal build, with
adaptive disarming of pages rewritten every frame, to skip the comparison too.

### Kept snapshots by byte comparison (`DS_SNAP_KEEP=1`, 2026-12-21 night): CPU loss, kept off

`gpu::snapkeep` keeps snapshot copies across batches in an arena of 32 MiB
shared chunks, using power-of-two classes from 256 B to 64 KiB.
- A copy is never written again after it is made.
- Batches hold the copies they bind until they complete (`Slot::kept`).
- Lookups by `(aligned base, bytes)` age per frame in two generations.
- A snapshot compares guest memory with the range's kept copy. When they are
  equal, it binds that copy and writes nothing.

The first version kept lookups until the arena was full and then cleared
them all. Ring memory the title rotates through is snapshotted once at each
address, so the arena filled within seconds. Only 1% of snapshots were bound
again, at 33.4 / 33.9 fps against 36.4 / 36.2 off. Aging by frame fixed that:

- 62% of snapshots bound again, 77% of snapshot bytes not copied, and 4
  chunks (128 MiB) in use.
- Comparing cost more CPU than copying. On `gpu-gfx`, `snapshot_as` rose from
  4.2% to 8.0% of samples. `memcmp` alone took 1,093 samples across the
  graphics threads, against 782 for the `memmove` it replaced. The kept copy
  is read cold, a frame after it was written.
- `gpu-gfx` CPU was 21.37 ms/flip at 35.7 fps, against 20.49 / 21.03 off.
- The wait for a batch slot on the GPU fell from 1.0–1.7 to 0.4–0.6 ms/flip,
  probably from less memory traffic.

Proving a range unchanged must not read it. The arena, generations and batch
lifetimes are kept for a write-watch check of the range's pages, with pages
rewritten every frame left unwatched. The native arm64 fault watch
(`platform/macos/write_watch.rs`) builds only with `metal-native` today. The
switch stays off.

Plan for the write-watch check (not started):
1. Build the native watch in the default `metal` build, enabled only by a
   switch, because `resident` changes texture tracking when `enabled()`.
2. A kept copy arms its pages and stores their stamp before copying. A
   lookup reuses it while every page is still armed at that stamp. This check
   needs a lock-free path: `stamp()` takes the guest readers gate, the
   residency arm guard and a global mutex on every call.
3. GPU, CP, host and mapping writes do not fault. They drop kept copies at the
   points that call `precache::invalidate`.
4. Ranges whose stamp changes on consecutive frames get ordinary snapshots for
   a while, as the `metal-native` texture path does. Its faults cost 10–14 ms
   a flip on title threads.

Expected: most of `snapshot_as`'s ~1.2 ms/flip on `gpu-gfx`, plus less GPU
batch-slot waiting. This is not a halving. The censuses above put the large
remaining shortcut opportunities at submission latency and GPU encoding, not
at per-draw translation.

Upper bound, measured before building it: `DS_CPU_SNAP=0` binds every
≤64 KiB read-only buffer in place, with no copy and no check. It is not
race-safe and is used only as a bound. Two runs:

- 35.9 fps, against 36.2 with snapshots;
- `gpu-gfx` CPU at 20.08 ms/flip, against 21.03;
- waits went up by about the same amount: parallel chunks 2.6 ms/flip
  (against 1.3), and batch slots on the GPU 2.1 ms/flip (against 1.0);
- the picture matched.

Removing the snapshot work leaves the frame rate unchanged: the time saved on
`gpu-gfx` is spent waiting for the parallel workers and the GPU. The
write-watch plan above is shelved. A per-title "bind in place" assumption is
not worth a title patch either.

GPU side (Metal System Trace, 3.8 s of gameplay under tracing): the GPU is busy
42% of the window. Idle time comes in about 20 gaps of 200 µs or more per
frame, together about 16 ms/frame. The GPU waits for work that is recorded
and submitted serially, while `gpu-gfx` waits on the GPU and the workers. This
is a latency chain, not a throughput limit on either side.

### Recording split sweeps (2026-12-22)

Two runs per arm, DeS Boletaria gameplay, 720p with MetalFX, M4 Max:

| Setting | fps | `gpu-gfx` CPU ms/flip | parallel chunk wait | batch slot wait |
|---|---|---|---|---|
| default (8 workers, main weight 0.5) | 35.1 / 35.6 | 20.7–20.8 | 2.2 | 1.0–1.4 |
| `DS_PAR_WEIGHT=200` | 33.9 / 35.2 | 18.9–21.3 | 3.2–3.5 | 0.5–1.6 |
| `DS_PAR_WEIGHT=1` | 31.6 / 36.2 | 18.8–20.4 | 3.3–3.5 | 1.1–1.5 |
| `DS_PAR=6` | 35.5 / 36.4 | 20.6–21.0 | 1.8 | 1.1–1.3 |
| `DS_PAR=10` | 32.6 / 32.2 | 16.5 | 5.1 | 5.4 |

Taking work off `gpu-gfx` turns into waits for the workers' chunks: a run ends with
its slowest chunk. Ten workers split runs twice as finely (125 chunk waits a flip)
and the GPU then waits longer for its batches. Six against eight is within noise.
The defaults stay. Recording speed per command, on every recording thread, is what
sets the frame.
