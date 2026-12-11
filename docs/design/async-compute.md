# Asynchronous compute on host queues

Status: design; stage 0 (instrumentation) and the one-queue upper bound built and measured
(section 5). On the M4 Max neither the second queue, nor recording ahead on the compute queues,
nor one-queue overlap gains more than ~1.5%, so stages 1 and 2 are not built; their switches
remain for re-measuring elsewhere (2026-12-10, branch `design-async-compute` from `origin/main` 54d2de9). Paths are relative to `crates/runtime/src/gpu/` unless given in full; line numbers are
at that commit.

This document details stage 3 ("native synchronisation") of [metal-native.md](../metal-native.md)
and works inside the current renderer (`cp.rs`, `exec.rs` and the HAL); it does not wait for the
intent-level interface. It reuses the ordered-async-compute machinery that has existed since
`acf869b` (2026-11-01) and that has been off by default since `487e262` (2026-11-14). Read
[docs/chronicle/03c-coherence.md](../chronicle/03c-coherence.md) for that history.

## Summary

- **Promises already let the GPU wait instead of the CPU, but only on one queue.** A
  WAIT_REG_MEM whose satisfying write is already recorded and submitted (promised) passes at once
  (`cp.rs:7642`), and the waiting queue's later work is ordered after the writer
  (`Exec::depend_on`, `exec.rs:18251`). With one host queue that ordering is implicit: global
  batch sequence order is GPU execution order. The CPU waits that remain (acb0x50: ~145 ms per
  310 ms window) are waits for writes that **no CP has recorded and submitted yet**. A second host
  queue alone does not remove them.
- **Two separate changes are needed:**
  1. **GPU side.** ACB rings' batches go to their own host queue. Cross-queue edges become timeline
     waits on the writer's *batch* value (Vulkan timeline semaphores; Metal 4
     `MTL4CommandQueue waitForEvent:value:` / `signalEvent:value:`). The edges are only the ones
     the batch really has, not "everything the graphics queue submitted earlier". This lets 0x50's
     GPU work overlap graphics work it does not depend on.
  2. **CPU side.** The ACB command processors record past waits on graphics labels into held
     batches, the way the graphics CP already records past 0x50's labels (`Cp::past_wait_start`,
     `cp.rs:4511`). The held work is checked and submitted, with a GPU wait, the moment the label is
     promised. This takes 0x50's recording time off the frame's critical path.
- **No wait-before-signal, no per-label events.** Every GPU wait targets a batch value already
  handed to the submission thread, so there is no deadlock by construction, no value prediction
  and no reset handling. Signal points are batch boundaries, which fits the Vulkan
  submission-fusion proposal.
- **Metal does not need FE2 for this.** Guest memory is GPU memory there (no-copy imports), so
  there is no mirror to keep coherent and no takes. The gate that ties ordered async compute to
  FE2 (`exec.rs:14822`) exists because of the mirror's uploads and the old front end's shadows,
  homes and shared copies. All of those are off or inactive on Metal. Without write faults, what
  is still needed is a small set of explicit invariants (section 2.8).
- **Stages:** 0 instrumentation (critical path and the upper bounds) → 1 a second queue for 0x50
  with precise GPU waits → 2 ACB recording past graphics-label waits → 3 all rings → 4 Vulkan.
  Each stage sits behind a `DS_*` switch.

---

## 1. How it works today

### 1.1 Rings, threads, command processors

- Each PS5 ring the title submits to gets a host thread, made on first use in `queue()`
  (`mod.rs:2855`). The graphics ring's thread is named `gpu-gfx`; ACB ring `id`'s is
  `gpu-acb{id:#x}`. Each runs `worker()` (`mod.rs:2877`) with its own `Cp`
  (`cp::Cp::new(name, compute)`, `cp.rs:2528`) and that `Cp`'s `Exec`.
- `Cp::packet_inner` decodes PM4. The synchronisation-relevant packets:
  - `WAIT_REG_MEM` / `WAIT_REG_MEM64` (`cp.rs:7199`, `7209`): submit the recorded work if the wait
    has to poll (`tune lazy_wait_submit`, default 1), then `Cp::wait`.
  - `RELEASE_MEM` (`Cp::release_mem`, `cp.rs:7537`) and `WRITE_DATA` (`Cp::write_data`,
    `cp.rs:7291`): label writes.
  - `EVENT_WRITE` / `ACQUIRE_MEM` (`cp.rs:6839`): only set `fence_pending` and `note_sync` (the
    next GPU work gets a barrier; a following CP write waits for earlier shaders).
  - There is no `EVENT_WRITE_EOP` handling in `cp.rs`. The title's end-of-pipe label writes arrive
    as `RELEASE_MEM`.
  - `COND_EXEC` (`cp.rs:7219`): `self.sync()` (waits for this queue's work), then reads the word on
    the CPU.
  - `SET_PREDICATION` (`cp.rs:6854`): recorded, not applied.
  - `INDIRECT_BUFFER` (`cp.rs:7236`).

### 1.2 Label writes, promises and waits

**Writes.** A label write is either performed by the GPU in order inside the batch or performed
by the CPU after the batch completes:

- **GPU.** `Cp::gpu_cp_write` (`cp.rs:5475`) calls `Exec::gpu_cp_write` (`exec.rs:18915`). That
  path records an `update_buffer` into guest memory (end-of-pipe writes get a light barrier) and
  pushes `(addr, value, bytes)` to `pending_promises` (`exec.rs:19097`). It also registers the
  label in `UNSUBMITTED_LABELS` (`exec.rs:19101`).
- **CPU.** `Cp::effect` (`cp.rs:5524`) defers a closure to after the GPU work
  (`Exec::after_gpu`, `exec.rs:18146`). The completion thread runs it.

**Promises.** A promise is `(batch seq, value, bytes, by_cpu, time, view)` keyed by address, in
`PROMISES` (`cp.rs:1735-1745`, `promise` at `cp.rs:1773`):

- GPU-performed writes are promised when their batch is **submitted** (handed to the
  executor's queue with a sequence): `exec.rs:15305` for the recording batch, `exec.rs:20570` for
  closed and held batches.
- CPU-performed writes are promised right after `effect` returns the sequence they follow
  (`cp.rs:7597-7601` for RELEASE_MEM, `cp.rs:7333` for WRITE_DATA).
- A batch holding a promised label is submitted early when another queue already waits for it
  (`tune label_early`, `exec.rs:19103`, `request_label_submit` at `exec.rs:7276`), or after
  `tune label_latency` (2 ms) of recording (`Exec::submit_requested`, `exec.rs:19151`).

**`Cp::wait` (`cp.rs:7607`), in order:**

1. The value in memory satisfies the wait. Pass (`'I'`, `cp.rs:7635`).
2. A promise satisfies it (`promised`, `cp.rs:1795`). Pass and call `Exec::depend_on(seq, by_cpu)`
   (`'P'`, `cp.rs:7642`). The CPU does not wait.
3. A matching write was missed after this submission (`'M'`, `cp.rs:7660`).
4. This queue's own open batch writes the value (`open_promise`; `'P'`, `cp.rs:7673`).
5. An equality counter has moved past the value (`'K'`, `cp.rs:7689`).
6. The graphics CP on a label 0x50 wrote last goes past the wait (`'G'`, `past_wait_ok`,
   `cp.rs:4467`; section 1.3).
7. Otherwise it submits its own work, asks the label's holder to submit (`cp.rs:7737-7738`), and
   polls (`poll_until_wake`, `cp.rs:7821`). While polling it prepares the commands after the wait
   (`tune wait_ahead`). It wakes on a latched GPU write (`gpu_label_written`, `cp.rs:1622`), a new
   promise (`PROMISE_GEN`), or new label history.

**`depend_on` (`exec.rs:18251`)** only raises `last_seq` and `last_action_seq`. It notes
`cpu_dep_seq` for CPU-performed writes and, with ordered async compute tracking,
`xq_need(XR_PROMISE)`. The GPU ordering itself is implicit: on one device queue every later batch
follows batch `seq`. That one fact is what a second queue breaks.

**Diagnostics that already exist:**

- `long_wait` (`cp.rs:2415`) logs "promise ... made N ms into the wait". That is the promise
  time, which is the writer's **submission**, not the time it decoded or recorded the write.
- `DS_LABEL_AUDIT=1` (`cp.rs:1697`) logs record and promise per label.
- `label_dump` (`cp.rs:1835`) is the label flight recorder.
- `DS_PROBE_XWAIT=1` (`xwait.rs`) measures how far the graphics CP could record past 0x50 labels.
- `tune xwait_skip` (`mod.rs:1193-1205`) is unsafe and for measurement only. Value 1: graphics
  skips its waits on 0x50's labels. Value 2: 0x50 skips its waits on other queues' labels. It
  gives an upper bound.

### 1.3 Recording past waits and runs (held stretches): graphics CP only

- `past_wait_ok` (`cp.rs:4467`) allows a stretch only when all of these hold:
  - this is the main graphics CP;
  - the label was last written by `gpu-acb0x50`;
  - no other stretch, run or nesting is active;
  - the backoff passes.
- `past_wait_start` (`cp.rs:4511`) submits the work so far, snapshots the CP state
  (`ChunkState`, context stack, predication), starts the global journal (`exec::journal_begin`,
  `exec.rs:8735`), and records on with the executor held (`HeldCp`; `Exec::past_begin_growing`).
- What a stretch refuses (`held_refuses`, `cp.rs:2719`):
  - flips and waits on a display buffer;
  - `DMA_DATA`, `COPY_DATA`, `COND_EXEC`, `REWIND`;
  - `INDIRECT_BUFFER` inside a stretch;
  - CP effects other than GPU-performed label writes (`Cp::effect` stops, `cp.rs:5529`).
- Waits inside a stretch (`held_wait`, `cp.rs:2740`) pass on memory, on a promise or on the
  stretch's own writes. Anything else stops the stretch.
- `past_wait_settle` (`cp.rs:4563`) waits for the label (often already promised), then checks:
  - no CPU read made while held (kinds in `HELD_READ_KINDS`, `exec.rs:8778`: shared copy, texture,
    binding, label poll, CP read, register pairs, snapshot) overlaps what batches submitted
    meanwhile wrote (`journal_end`, `exec.rs:8742`);
  - no image used with a pending fast clear or reload;
  - under FE2, the epoch check.

  If the checks pass, `exec::commit_after(writer)` (`exec.rs:8795`) and `past_commit` submit the
  held batches after the label's writer. Otherwise `past_drop` discards them, the state is
  restored, and execution rewinds to the wait. Drops feed a per-label backoff and a conflict list
  (`past_conflicts_note`).
- Stretches past parallel runs: `past_start` / `past_settle` (`cp.rs:4797`, `4830`).
- Stretch chunks recorded by workers: held runs (`tune held_runs`; `Cp::held_commit`,
  `cp.rs:4418`).

The compute CPs never record past a wait. They block in step 7.

### 1.4 Executors, batches, slots, submission, completion

**Slots and batches.**

- Each `Exec` owns a ring of **slots** (`Slot::new`, `exec.rs:9711`). A slot holds:
  - a main command buffer (`gcmd`, plus `ccmd` for the compute family when one exists) and a
    prologue (`gpre`/`cpre`);
  - a descriptor pool, an SGPR ring and query pools.
- There are `tune slots` (4) slots per compute executor and `tune slots_gfx` (12 on macOS) for the
  graphics executor (`exec.rs:15328`).
- A **batch** is what a slot records between `begin` and `submit_for` (`exec.rs:14957`): a
  prologue and a main buffer (plus a copy-queue buffer on Vulkan).
- A free slot must have been released by its queue's releaser (`releaser_thread`,
  `exec.rs:7762`; one per device queue: `RELEASES[2]`). The wait for one is
  `wait: batch slot (...)` (`exec.rs:14735-14752`). This is where gfx spends ~60 ms per 310 ms.

**One global sequence.** `push_batch` (`exec.rs:9224`) assigns `NEXT_SEQ` (`exec.rs:7929`) under
the `BATCHES` lock. Queues, parallel workers and held commits all share one total order.

- **Submission.** The submission thread (`submitter_thread`, `exec.rs:9295`) submits in sequence
  order. It coalesces up to `tune submit_coalesce` (16) "plain" batches into one call
  (`exec.rs:5692`: not on the compute queue, no copy-queue part, no `cpu_wait`) and fuses deferred
  lists into the first buffer (`tune submit_fuse`, `exec.rs:5749`). Each main-queue batch signals
  the `batches` timeline with its sequence (`submit_batch`, `exec.rs:5360`).
- **Completion.** The completion thread (`completion_thread`, `exec.rs:9345`) takes batches in
  sequence order. For each it:
  1. waits for its queue's release;
  2. publishes its GPU-performed label writes (`gpu_label_written`);
  3. runs its CPU effects;
  4. sets `DONE` (`exec.rs:9399`);
  5. signals `cpu_done` when some batch waits for it (`order_after_cpu`, `exec.rs:19123`).

  `done_seq()` / `completed_seq()` (`exec.rs:7982`) is therefore a **global prefix**.
- **CP reads of GPU-written memory.** `Exec::sync_for` (`exec.rs:18460`) handles them:
  - this queue's own writers mean a flush (`flush`, `exec.rs:18055`: submit and `wait_done`);
  - another queue's unfinished writer means `wait: batch #s writing inputs`
    (`exec.rs:18820-18832`). This is gfx's ~18 ms per 310 ms.
  - `INFLIGHT` (`exec.rs:8442`) records each submitted batch's written ranges, and `CP_WRITES`
    records deferred CPU writes.

### 1.5 Parallel recording (`par.rs`)

- A synchronisation-free run is split into chunks. Workers (`Cp` with a deferred `Exec`) record
  them into closed batches and submit them at the chunk's turn, in program order (`par.rs:1-30`).
- Labels in a chunk are promised at the turn (`exec.rs:20570`).
- Compute CPs get workers only under FE2 (`compute_workers`, `cp.rs:1059`). On Metal they have
  none.
- Inside a graphics stretch, runs are held (`Run::held`) and committed with the stretch.

### 1.6 FE2, and why Metal runs without it

- FE2 (`fe2.rs:1-60`) binds every buffer from a sparse mirror. It keeps pages valid with:
  - **takes**: write-watch queries of CPU writes;
  - **arming**: read-only protection whose faults withdraw the proof;
  - a write-back kernel for GPU writes.

  Uploads run in batch prologues "on the main queue after every earlier batch". A batch's uploads
  count for others once it is queued (`fe2.rs:45-50`). That single-queue assumption is why
  ordered async compute keeps compute batches behind **all** earlier main-queue work (section 1.7).
- **On Metal:**
  - Guest memory is imported as no-copy shared `MTLBuffer`s; the GPU uses the game's pages in
    place ([gpu-backends.md](../gpu-backends.md)).
  - Under Rosetta, write faults cannot be resumed, so takes fail and FE2 re-uploads everything.
  - `run-metal.sh` sets `DS_FE2=0`.
  - The old front end's discrete-GPU copies are off on Metal:
    - `DS_HOMES` 0 (`mod.rs:65`);
    - `DS_PRE_MAX` 0 (`mod.rs:58`);
    - `DS_GPU_SHADOW` off (`exec.rs:7483`);
    - shared copies need write watching (`precache.rs:318`).

### 1.7 Ordered async compute: the existing two-queue mode (`tune async_compute`)

**Values.** `DS_ASYNC_COMPUTE` (`mod.rs:197`, documented at `mod.rs:1850-1862`):

- 0 (default): one queue.
- 1: one queue plus a census of the cross-queue waits a two-queue schedule would need
  (`XQ_STATS`, `xq_line`).
- 2 at boot: a compute-family queue. On Vulkan it lives in `vk/mod.rs:117-176` and `590-600`. On
  Metal it is a second `MTL4CommandQueue` (`hal/metal/device.rs:41-71`).

**Which batches go there.** An ACB executor gets `cqueue` (`exec.rs:14312`). Its batch goes to
the compute queue only when `async_compute() >= 2 && fe2::on()` (`exec.rs:14822`). Image-cache
work (fast clears, block or depth copies) closes the batch and sends the next one to the main
queue (`xq_image_work`, `exec.rs:18303`).

**Dependencies** (`XqBatch`, `xq_queued`, `exec.rs:8490-8660`):

- *Compute → main.* Every compute batch waits on the `progress` timeline for **all main-queue work
  submitted before it** (`submit_batch`, `exec.rs:5384-5407`; Metal `gpu.rs:1116-1128`).
- *Main → compute.* A main batch waits (`xwait`) only for compute batches it depends on: a promise
  passed (`XR_PROMISE`), a label read from memory a compute batch writes (`XR_LABEL`), uploads into
  pages it writes (`XR_UPLOAD`), indirect arguments it writes (`XR_INDIRECT`), or that compute
  queue's previous batch (`XR_OWN`).

**Results** (chronicle 03c):

- Swamp +9.2%, Gatehouse +3.8% (`acf869b`). A barrier-chain microbenchmark split over two queues
  ran in 0.48-0.58x the single-queue time (`dispbench.rs:437`; Vulkan only).
- Turned off on 2026-11-14 (`487e262`): with the separate compute queue, one-frame flashes rose
  from 136 to 886 over a walk. The commit says that queue "misses dependencies where draws are
  left out while their pipelines are made" (`async_gfx`).
- Turned off again on 2026-11-18 after being re-enabled: a boot without prepared shaders lost the
  device, with "a compute batch writing at address 0" (`mod.rs:1855-1857`).

The `progress` rule explains the modest gain. In the frame pattern below, 0x50's batch is
recorded *while* gfx records and submits independent work. Under "after all earlier main work"
it then waits for all of that work, so on the GPU it barely overlaps anything.

### 1.8 The HAL boundary and the host queues

- `hal::Queue` is `Main`, `Copy` or `Compute` (`hal/api_gpu.rs:292`).
- `Timelines` (`hal/api_gpu.rs:393`) holds `batches`, `cpu_done`, `copied?`, `compute?` and
  `progress`.
- `submit(queue, cmds, waits, signals, fence)` and `submit_batches(...)` are at
  `hal/api_gpu.rs:484-491`.

| Backend | Host queues today | Notes |
|---|---|---|
| Metal | main `MTL4CommandQueue` (`hal/metal/device.rs:59`); second queue only with `DS_ASYNC_COMPUTE>=2` at boot (`:63-71`), **never used** since FE2 is off (`exec.rs:14822`); a present queue (`hal/metal/present.rs:378`, events `:479-545`) | Copy = main queue. Zeroing goes on the main queue with its own event (`gpu.rs:1945`). Waits and signals are queue-level `waitForEvent:value:` / `signalEvent:value:` (`gpu.rs:1109-1146`, `1154-1173`). Every command buffer's first encoder has a queue barrier after all stages (`METAL_CB_START_BARRIER`, `gpu.rs:1041`, `2080`), so consecutive command buffers on a queue do not overlap. Resources are untracked (`backend.rs:565`, `gpu.rs:400`). |
| Vulkan | graphics family queue; a second graphics-family queue for the hidden present (`vk/mod.rs:599`); transfer-only copy queue (`DS_COPY_QUEUE`, `vk/mod.rs:580-589`); compute-only family queue with `DS_ASYNC_COMPUTE>=2` (`vk/mod.rs:590-598`, `1290-1300`) | Timeline semaphores in `vkQueueSubmit2` (`vk/mod.rs:2821`). With a compute family, buffers and images are `CONCURRENT` across families (`vk/mod.rs:2588-2593`, `hal/vulkan.rs:846`, `images.rs:4085`). |

**How batches map to submissions:**

- One batch is one or two command buffers.
- Main-queue batches are coalesced or fused per submission thread pass (section 1.4).
- Compute-queue batches are always submitted alone (`plain` excludes `on_c`).
- Every main submission signals `progress` (`vk/mod.rs:2879`, `gpu.rs:2276`).

### 1.9 Where CPU waits stand in for GPU waits

| CPU wait | Where | Stands in for | Measured (per 310 ms, Metal) |
|---|---|---|---|
| ACB on an unpromised label | `Cp::wait` step 7 (`cp.rs:7737-7900`) | "the writer's work runs before mine" | acb0x50 ~145 ms |
| Graphics at a stretch's stop, label not yet promised | `past_wait_settle` → `wait` (`cp.rs:4576`) | same | in the gfx wait share |
| Free batch slot | `exec.rs:14735-14752` | GPU backpressure (not a sync wait) | gfx ~60 ms |
| Another queue's batch writing CP-read inputs | `sync_for` (`exec.rs:18820-18832`) | a genuine CPU read of GPU-written memory | gfx ~18 ms |
| Own batches before a CPU read or `COND_EXEC` | `flush` (`exec.rs:18055`), `cp.rs:7220` | genuine CPU reads | (not split out) |
| Deferred CP writes this work may read | `submit_for` (`exec.rs:14987`) | ordering after CPU effects (deferred executors) | (not split out) |

With one host queue, a promise turns a cross-queue wait into an implicit queue order, so nothing
in this table is a GPU wait "missing" on the promised path. **The ACB waits are on writes not yet
recorded.**

### 1.10 Reading the numbers

The frame's chain (as `timeline 6` showed on 2026-12-09):

1. gfx records work A, then the label write L1.
2. acb0x50, blocked at `WAIT L1`, gets L1's promise only when gfx submits the batch holding it.
   That happens late, because gfx itself sits in slot waits while the GPU drains its backlog.
3. acb0x50 then records its batch C and writes L2.
4. gfx has gone past `WAIT L2` and holds its work until C is submitted.
5. The GPU, done with the backlog, idles until C arrives, then runs C, then gfx's held work.

Measured:

- GPU busy 76%. Idle is ~7.5 ms a frame of "starved" time, mostly right before 0x50's batches
  (metal-native.md, Stage 0 third round).
- The ACB's recording time is on the path twice: the GPU starves for it, and gfx's held work waits
  for its promise.
- On one queue, C's GPU execution is serialised with every gfx batch submitted before it,
  independent or not.

**Ceilings at today's recording cost:**

- gfx CP ~61% busy of a 40 ms frame, ≈24 ms of recording a frame: ~41 fps if nothing else
  limited it.
- GPU ≈30 ms a frame of work: ~33 fps if never starved and never overlapped.

Cheaper recording gave nothing because the chain, not throughput, sets the frame.

---

## 2. Target design

### 2.1 Principles

1. **Guest hazards are the guest's.** On the console, the graphics ring and the ACBs run
   concurrently with no implicit order. The title orders them with labels. The host should
   enforce exactly those edges plus the ones the emulator itself creates (image-cache work,
   uploads, CP writes it performs, page-table updates), not "everything submitted earlier".
2. **The GPU waits; the CPU records.** A CP blocks only to read memory GPU work writes, to wait on
   a label the title's CPU writes, or at a stop. Otherwise it records, held if necessary.
3. **No wait-before-signal.** A GPU wait targets only a timeline value whose signal has already
   been handed to the submission thread (a lower sequence). `cpu_done` is the one host-signalled
   exception, and it already exists.
4. **Signal points are batch boundaries.** A label maps to the timeline value of the batch that
   writes it, through the existing promise table. There are no per-label events.

### 2.2 Queues

| PS5 | Metal | Vulkan |
|---|---|---|
| Graphics ring | main `MTL4CommandQueue` (as today) | graphics-family queue (as today) |
| ACB rings (stage 1: 0x50 only) | one `MTL4CommandQueue` **per mapped ring** (queues are untyped and cheap; a queue-level `waitForEvent` blocks only that queue) | a compute-only family queue (existing `ComputeQueue`); one per ring while the family has enough, otherwise rings share in sequence order (head-of-line blocking: measure) |
| Image-cache work recorded by an ACB | main queue (as `xq_image_work` does) | main queue (a compute-only family cannot take graphics-stage barriers or depth clears) |

- **HAL change.** `Queue::Compute` becomes `Queue::Compute(k)`, and `Timelines::compute` becomes a
  small array of per-queue timelines. Stage 1 needs only one, so the existing shape is enough until
  stage 3.
- **Ring mapping.** `DS_ACB_QUEUES=<id,...>|all|none` decides which rings get a host queue. The
  default is unchanged (none).

### 2.3 Signal points and waits

- **Signals.** Each batch on queue *k* signals queue *k*'s timeline with its global sequence. The
  main queue already does (`batches`); the compute queue does too (`compute`, `exec.rs:5404`).
  Sequences are strictly increasing per queue, because the submission thread submits in global
  order.
- **Waits.** A batch's waits are computed from its dependency set (2.4) as **per-queue maxima**:
  wait `T_main ≥ max(main deps)` and `T_ck ≥ max(deps on compute queue k)`. On Metal these are
  queue-level `waitForEvent` calls before its commit (`gpu.rs:1116-1128`); on Vulkan, wait
  semaphores in the same `VkSubmitInfo2`.
- **Labels.** A label's signal point is the end of the batch that writes it. Its writer is
  `promised()` (`cp.rs:1795`) or `promised_writer()` (`cp.rs:1808`), so a wait passed on a promise
  yields the exact batch sequence to wait on. Mid-batch labels are signalled late (at batch end).
  That is correct and conservative.
- **Cross-queue labels end batches early.** Labels known to be waited on by another queue
  (`cp_waited`, `cp.rs:1731`) are covered by `label_early`, which submits at the next packet when a
  waiter is already blocked. On Metal, where a signal between commits costs a queue operation and
  no kernel call, stage 1 may also end the batch at *every* cross-queue-waited label
  (`DS_LABEL_SPLIT=1`). On Vulkan the existing rule stays, since each extra signal point is a
  `VkSubmitInfo2`.

**Why not per-label `MTLSharedEvent`s or semaphores** (metal-native.md, stage 3, as first
sketched):

- A label is a memory word compared with an arbitrary function (`compare`, `cp.rs:1229`), often
  reset by the title, sometimes an equality on a counter. Mapping "value v at address a satisfies
  f" to a monotonic event value needs value prediction.
- A wrong prediction is a GPU hang. Waiting on a label nobody has recorded is wait-before-signal:
  it holds the driver's submission (Vulkan: `vk/mod.rs:2844-2849`) and, if wrong, loses the
  device.
- Batch timelines plus promises give the same edge with none of that.

### 2.4 Dependency rules

The current code makes ordering implicit through `depend_on` raising `last_seq`. With per-ring
queues every reason becomes explicit. For a batch B on queue Q, the set is the union of:

| Reason | Source | Existing code | Change |
|---|---|---|---|
| Promise passed (`'P'`) | writer seq from `promised` | `depend_on` → `xq_need(XR_PROMISE)` only for compute writers | record writers on **any** other queue |
| Label read from memory a batch on another queue promised or writes (`'I'`, `'M'`, `'K'` after a GPU write) | `promised_writer`, `INFLIGHT` | `xq_label` (`exec.rs:18286`), compute writers only | any other queue |
| Stretch commit | `commit_after(writer)` | `exec.rs:8795` | unchanged; on the compute queue it becomes a timeline wait |
| Own ring's previous batch on another queue (image work sent to main) | `XQ_LAST` | `XR_OWN` | unchanged |
| Emulator-shared work before B was recorded: image uploads flushed (`images::flush_uploads`, `exec.rs:5365`), page-table updates (`pagetable::submit_pending`), image-cache work batches, zeroing | — | covered today by the compute batch's `progress` wait | **new:** `EMU_MARK`, the main `progress` value after the last such submission; compute batches wait `progress ≥ EMU_MARK` instead of `progress ≥ now` |
| Buffers B binds that an unfinished batch on another queue writes (safety net, `DS_XQ_SAFETY=1`) | `INFLIGHT.latest(bound ranges)` | `INFLIGHT` is noted at submission (`exec.rs:15291`) | **new:** checked at close over the batch's bound ranges; every edge it adds that no label explains is counted and logged as a census of title races or emulator hazards |
| CPU effects first | `cpu_wait` | `order_after_cpu` (`exec.rs:19123`) | unchanged (host-signalled `cpu_done`) |

- **Compute → main.** Rule (A) replaces the `progress` rule (`async_compute=2`) with the precise
  set (`DS_ASYNC_COMPUTE=3`). Value 2 keeps its meaning, so the A/B is one switch.
- **Main → compute.** Unchanged from the `xwait` path, extended to `Compute(k)`.
- **WAR and WAW across queues.** Not tracked by the emulator (`INFLIGHT` holds writes only). The
  title must order a write after another queue's reads with labels, as on the console. The
  emulator's own late writes (an image-cache conversion recorded after the title's label) are
  covered by the "emulator-shared work" row. `DS_RACE_CHECKS=1` (`exec.rs:8999`) compares
  read-only bindings recorded against completion and is the validation tool.

### 2.5 What still forces a CPU wait

| Case | Code | Handling |
|---|---|---|
| Wait whose satisfying write is not recorded anywhere yet | `Cp::wait` step 7 | **Speculate and verify**: the CP records past it (2.6). The held work is submitted only after the write is promised, with a GPU wait on the writer. Never submitted before (no wait-before-signal). If the stretch stops before the promise, the CPU waits at the stop (as the graphics CP does now). |
| Wait on a label the title's CPU writes (last writer `cpu`) | `last_write` | **Keep the CPU wait.** No GPU-visible signal exists; the title's CPU timing decides. No speculation past such labels (they often order CPU-written data the CP then reads). |
| CP reads of GPU-written memory: V#/T#/S# descriptors, user data loaded from memory, indirect arguments read on the CPU, MDI counts, `COND_EXEC` words, predicate words, shader code, texture contents uploaded at record time | `sync_for` (`exec.rs:18460`), `sync_textures`, `cp.rs:7219-7224` | **Keep the CPU wait** for the true writer. Existing mitigations stay: forwarding (`gpu::forward`), GPU-read indirect dispatches (`dispatch_gpu_indirect`, `cp.rs:5626`). Inside a stretch, such a read of a range in-flight work writes either waits for that batch (as now) or stops the stretch; the conflict list learns repeat offenders. GPU-side descriptors (metal-native stages 1-2) remove the descriptor share later. |
| `COND_EXEC` | `cp.rs:7219` (`sync()`, then a CPU read) | **Keep** (and stop stretches at it, as now). A later option: GPU predication of the skipped range, out of scope. |
| Flips, `WaitUntilSafeForRendering`, `LOD_STATS` | `held_refuses` (`cp.rs:2719`) | **Keep.** The flip is a CP effect after GPU work; the host present waits on the GPU through the present queue's event (`hal/metal/present.rs:529`). |
| Free batch slots | `exec.rs:14744` | Not a sync wait. Fewer of them once GPU overlap shortens the GPU's share. Per queue (slots are per executor). |
| Deferred CPU effects later work reads | `submit_after` (`exec.rs:14987`) | **Keep.** |

### 2.6 ACB command processors recording past waits

This generalises `past_wait_*` (`cp.rs:4467-4780`) from "graphics past 0x50" to "any mapped CP
past a label another GPU queue last wrote".

- **Condition.**
  - `self.compute` and the ring is in `DS_ACB_PAST` (stage 2: 0x50);
  - `last_write(a)` is a GPU queue other than itself;
  - the label is not last written by the CPU;
  - the backoff passes;
  - the remaining `past_wait_ok` conditions (no nesting, not capturing).
- **Journals.** `PAST_JOURNAL` is a single global (`exec.rs:8731`) because only one CP records
  stretches today. It becomes per stretch: a small list of active journals, each fed by
  `journal_note` and `journal_note_one`.
- **Checks at settle** are the same as for the graphics CP, plus a **value check** (section 2.8,
  I4).
- **Mutual stretches.** Both gfx (past L2) and the ACB (past L1) may hold at once. Each commits
  only when its own label is promised, and promises come only from submitted work. A cycle (gfx
  holds L1 behind `WAIT L2`; the ACB holds L2 behind `WAIT L1`) is a deadlock of the same program
  on the console, so a correct title cannot produce it. A detector at the blocking wait in
  `past_wait_settle` notices "my label's writer is in a stretch whose label I hold", drops this
  stretch and logs it, as a safety net.
- **`ballast_at` / ballast.** `mod.rs:1840-1848` already names "past a label wait" spans; ACB
  stretches get their own bit for diagnosis.

### 2.7 Resource hazards across queues

**Metal**

- **Memory.** Guest buffers are untracked no-copy imports; textures, rings and staging buffers are
  untracked too. Within a queue, ordering comes from encoder and queue barriers. Across queues it
  comes only from `signalEvent` / `waitForEvent`.
  - Precondition test (stage 1): a two-queue producer/consumer unit test beside
    `metal4_dispatch_and_timeline` (`hal/metal/device.rs:132`). A kernel on queue A writes a buffer
    and a texture, A signals, B waits and reads, repeated under load. It must show the writes
    visible with no extra barrier.
- **Residency.** One residency set, attached to every queue (`device.rs:65`), committed under the
  submit lock before each submission (`gpu.rs:1114`, `1160`). New queues must call
  `addResidencySet` as the compute queue does.
- **Import windows.** Overlapping windows were the cause of the movie corruption
  (`retire_contained`, `DS_IMPORT_UNION`). Two GPU buffers over the same pages are ordered only by
  barriers within one command buffer. Across queues they are ordered by events, so the union fix
  stays a precondition. Retired windows' lifetime is decided by `done_seq` (a global prefix), which
  stays conservative across queues.
- **Image cache.** Layouts are ignored on Metal. Image-cache operations (fast-clear resolve,
  reload, conversions) happen inside the recording batch of whichever CP first needs them. An ACB
  batch that would record one goes to the main queue (`xq_image_work`). Main-queue batches that
  record one move `EMU_MARK`, so a later-recorded compute batch waits for it (2.4).
- **Zeroing.** Already waited on by the compute queue (`gpu.rs:1117-1120`).

**Vulkan**

- **Sharing.** `CONCURRENT` across the graphics, copy and compute families once the compute
  family exists (`vk/mod.rs:2588-2593`, `hal/vulkan.rs:846`, `images.rs:4085`). No queue-family
  ownership transfers are needed.
  - Risk to measure: `CONCURRENT` may change the driver's compression choices (DCC). Compare GPU
    time with `DS_ASYNC_COMPUTE=2` at boot but the switch at 0 live, against 0 at boot.
- **Layouts.** Transitions are recorded by the queue that records the use. Those needing graphics
  stages or depth aspects cannot go on a compute-only queue, which is `xq_image_work`'s routing.
- **FE2 on Linux.** FE2 is on there, and the mirror's uploads in prologues rely on "queued ⇒ runs
  after every earlier batch" (`fe2.rs:45-50`). On Vulkan the precise rule (A) needs per-queue
  upload validity in FE2 first. Until then Vulkan keeps the `progress` rule and gains only from
  2.6 and from overlap with later main work (stage 4).

### 2.8 Without write-fault tracking (Rosetta)

**What the promise mechanism already gives, with no faults:**

- which batch will write a label value (promises);
- which in-flight batches write which ranges (`INFLIGHT`, `CP_WRITES`);
- what was written while a stretch was held (journal);
- per-queue release and global ordered completion.

None of these depend on write watching.

**What FE2's takes protected** was the mirror's copy of CPU-written pages. On Metal there is no
mirror: the GPU reads guest memory when it executes. So title CPU writes made before the GPU work
runs are seen, whichever queue runs it. Only **CP record-time reads** are snapshots.

**Invariants the design adds:**

- **I1, no wait-before-signal.** Every GPU wait value is a sequence the submission thread has
  already been handed. `push_batch` asserts `wait < seq` (debug) and logs otherwise.
- **I2, explicit cross-queue edges.** No code may rely on "a lower sequence runs earlier on the
  GPU" across host queues. Audit list:
  - `depend_on` (`exec.rs:18251`);
  - `commit_after`;
  - `precache::invalidate_ranges_except` ("shared copies made by batches submitted before this one
    precede its writes on the GPU", `exec.rs:15315`; inactive without write watching);
  - `fe2::uploaded` (FE2 only);
  - `forward::submitted` (CPU-side prediction only);
  - `pagetable::submit_pending(XQ_SUBMITTED)` (already queue-aware).

  Each is either queue-aware or inactive on Metal, and each gets a comment saying which.
- **I3, emulator writes ordered.** A GPU write the emulator adds that is recorded before a
  consumer on another queue is recorded must be waited for by that consumer. This is the
  `EMU_MARK` / image-work rule and the `INFLIGHT` safety net (2.4).
- **I4, stretch reads verified by value.** The graphics stretch on Metal has no epoch check (the
  `needs` check in `past_wait_settle` is FE2-only, `cp.rs:4590`). Title CPU writes made between
  the start of a stretch and its label cannot be seen without faults. Held CP reads ≤ 256 bytes
  (descriptors, user data, register pairs, CP reads: the "binding", "CP read", "register pairs"
  and "snapshot" kinds) keep a 64-bit hash of the bytes read. At settle they are re-hashed, and a
  mismatch drops the stretch.
  - Larger reads (textures) are not re-hashed. They keep today's semantics, which already accept
    record-time snapshots for promised passes.
  - Stage 0 measures how many held reads a stretch makes and their bytes. Stage 2 measures how
    often a re-hash differs.
  - `DS_PAST_VERIFY_BYTES=0` turns the check off.
- **I5, by-CPU labels.** A promise with `by_cpu` (the CPU writes the value after the batch) orders
  GPU work by the writer's batch end, as today. Only CP-performed writes after it need
  `cpu_dep_seq` / `cpu_done` (`depend_on`, `order_after_cpu`). Nothing new; stated so the compute
  queue gets the same waits.

**Scope boundary.** Image contents uploaded from guest memory and changed later by the title's
CPU are an image-cache coherence question on macOS, unchanged by this design.

### 2.9 Completion, `done_seq`, slots

- **Release** is already per device queue (`RELEASES[2]`). It becomes per host queue (an array).
  A compute queue's slots are freed when its own batch completes.
- **Completion** stays global and in sequence order (`completion_thread`). This is correct, and
  conservative across queues. Its cost is latency coupling: a graphics batch's CPU effects (EOP
  interrupts, CPU-performed labels) wait behind an earlier-sequenced compute batch still running.
  - Stage 0 measures the coupling: for each completed batch, the time between its queue's release
    and its effects running.
  - If it matters, per-queue completion with cross-queue edges replaces the prefix (an open
    question, section 4).
  - Until then, every `seq <= done_seq()` test keeps its meaning.
- **Device-loss watchdog.** `wait_release_done` (`exec.rs:7715`) already tolerates one queue
  waiting while the other progresses (10 s window, 120 s cap). With I1 a real GPU wait cycle
  cannot occur. A timeout therefore means a host bug, which the "batch #n not complete after ..."
  log names.

### 2.10 Parallel recording and the Vulkan submission-fusion proposal

- **Parallel runs** (graphics workers, held runs) are unchanged. They stay on the main queue, and
  their chunk batches are submitted at their turns.
  - Compute rings get workers only under FE2 (`cp.rs:1059`); on Metal they have none, and an ACB
    stretch therefore holds only the CP's own batches.
  - If compute workers come to Metal later, their chunks go to the ring's host queue at their
    turns, the same way.
- **Fusion proposal** (submit a parallel run's chunks together, never holding a batch that ends in
  a label, a CPU wait, a sync, an effect or a present).
  - Cross-queue edges are timeline values at batch ends.
  - A fused group signals its last sequence. A waiter on an earlier batch in the group waits for
    the group, which is correct and slightly late.
  - Batches with labels another queue waits on are submitted promptly (`label_early`). The
    proposal already excludes them from holding, so it loses nothing.
  - Main batches with an `xwait` not yet reached already break a fused group (`exec.rs:5749`).
    Under real async compute that happens more often. Instead of a separate kernel submission per
    batch, the group should become one `vkQueueSubmit2` with one `VkSubmitInfo2` per
    wait-boundary (the coalesced path already does this, `exec.rs:5791-5800`). Whether RADV's cost
    is per call or per submit info is to be measured on the rig.
  - Compute-queue batches are never coalesced today (`plain`, `exec.rs:5692`). Stage 4 must extend
    coalescing and fusion to runs of consecutive same-queue compute batches (waits merged as
    per-timeline maxima). Otherwise moving ACB work to a compute queue adds one ~57 µs submission
    per compute batch on RADV.
  - The design adds no signal points beyond batch ends. The only new submissions are on the
    compute queue, and stage 4 coalesces them.

---

## 3. Staged plan

**Measurement protocol for every stage:**

- Ramparts and Outpost Passage at 2560x1440 (`DS_RENDER_SIZE` pinned).
- Alternating 10 s windows, the second warm run of each (translator caches warm).
- Flips/s, and draws and dispatches per frame from the heartbeat: a speed-up with less work per
  frame is an artefact.
- Shots against references: regional diff 13-16 is run-to-run noise.
- `psrun.sh` six runs: 0 bad.
- One cold-cache boot to gameplay (`DS_METAL_ARCHIVE=0`, empty pipeline store).
- One 30-minute soak (the IOGPU allocator crash appeared after ~10 minutes in the past).

### Stage 0: instrumentation (no behaviour change)

**What it adds:**

1. **Per-frame critical path** (`tools/critpath.py` over `timeline <n>` JSON, `timeline.rs`).
   - Needed edges the timeline does not carry yet:
     - a label wait's end names the promise's batch and queue (`'P'` and `'L'` ends);
     - each batch's submission span carries `seq`, queue and its waits (`after #seq` marks exist,
       `exec.rs:18267`);
     - GPU execution spans per `seq` (Metal: commit feedback timing, `timed_options`, `gpu.rs:2177`;
       or `DS_PROFILE_GPU=1` with the shared counter heaps).
   - The script walks back from each flip and attributes the frame to: gfx recording, ACB
     recording, GPU gfx, GPU ACB, GPU starved, slot wait, label wait (by label class), input wait,
     completion lag.
   - It also prints the two what-ifs below:
     - **(a) GPU overlap available:** per frame, the time gfx batches sat queued behind 0x50
       batches they do not depend on (stage 1's ceiling).
     - **(b) ACB recording on the path:** time from L1's promise to C's submission, where the GPU
       starved in between (stage 2's ceiling).
2. **Where the satisfying write was** when each long ACB wait began. Extend `long_wait` and
   `DS_LABEL_AUDIT` with the writer CP's state at the start of the wait:
   - not yet decoded;
   - recorded in its open batch;
   - in a held stretch;
   - in a parallel chunk awaiting its turn;
   - CP in a slot wait.

   Each class has a different remedy: `label_early`, a stretch, a chunk turn, GPU overlap.
3. **ACB look-ahead probe.** `DS_PROBE_XWAIT=2` mirrors `xwait.rs` for acb0x50 on graphics labels.
   Per wait it records the commands and time from the wait to the first CP read that the
   graphics batches submitted during the wait write, and which `held_refuses` packet would stop a
   stretch first. This decides whether stage 2 can work.
4. **Upper bounds** (unsafe, pictures may be wrong, measurement only): `DS_XWAIT_SKIP=2` (0x50
   ignores waits on other queues' labels) and `DS_XWAIT_SKIP=1`. These bound what removing each
   side's CPU waits can give, so the gain of stage 2 can be predicted before it is built.
5. **Metal two-queue overlap microbenchmark.** `dispbench.rs` is Vulkan-only. A Metal equivalent
   (the same barrier-bound dispatch chain, split over two `MTL4CommandQueue`s versus one) measures
   whether an M4 Max overlaps two queues' barrier-bound work and by how much. Vulkan measured
   0.48-0.58x.
6. **Completion coupling** (2.9) and **held-read sizes** (2.8, I4) counters in `status`.

**Switches:** `DS_CRITPATH=1` enables the extra timeline edges (default off; zero cost off).

**Built (2026-12-10; results in section 5):** items 2 (as `DS_CRITPATH=1`'s wait classes, with
the writer's state from the waits it is blocked in, not from held stretches or chunk turns), 3, 4
(existing switches) and 5, and `tools/critpath.py` for item 1 without the per-`seq` walk: it
attributes CP-blocked and GPU-busy time per flip, which settled the question. Item 6 is not built:
nothing in section 5 depends on it.

**Expected gain:** none. It decides the order of stages 1 and 2:

- if (a) is small but (b) is large, do stage 2 first;
- if the microbenchmark shows no overlap on Apple GPUs, stage 1's GPU gain is nil and only its
  structure is needed for stage 2.

**Risks:** timeline overhead distorting the chain. Compare flips/s with and without `DS_CRITPATH`.

**Exit:** a per-frame attribution summing to the frame time within 5% on three windows; classes
of the 145 ms; the overlap ratio on Metal.

### Stage 1: a second host queue with GPU waits, ring 0x50

**Changes:**

1. Lift the FE2 gate at `exec.rs:14822` for a "unified memory, no mirror" configuration. At boot,
   check that homes, shadows, batch-start copies and shared copies are all off (log and refuse
   otherwise).
2. `DS_ACB_QUEUES=0x50`: only that ring's executor gets `cqueue`. The Metal device makes the
   second queue when the list is non-empty (today: `DS_ASYNC_COMPUTE>=2` at boot).
3. `DS_ASYNC_COMPUTE=3`: the precise rule (2.4). This covers the explicit writer edges for
   compute batches on main writers (`depend_on` and `xq_label` generalised), `EMU_MARK`, and the
   `INFLIGHT` safety net (`DS_XQ_SAFETY`, default on in this stage).
4. Census: compute batches' waits by reason, as `xq_line` does for main batches. Also the
   `INFLIGHT`-safety-net edges no label explains, logged with shader and range (title races or
   emulator hazards).
5. Metal: `DS_LABEL_SPLIT=1` (end the batch at cross-queue-waited labels).
6. The two-queue visibility unit test (2.7) must pass.

**Revert:** `DS_ASYNC_COMPUTE=0` (one queue, as today) or `=2` (the old progress rule), per run.

**Expected gain.** Only GPU-side: 0x50's GPU work overlaps graphics work it does not depend on.

- Today ≈30 ms of GPU work a frame, of which 0x50 was ~7 ms at 1440p
  (2026-12-09, "gfx 20.5, acb0x50 7.2" ms a frame; re-measure in stage 0).
- Ceiling: stage 0's what-if (a), times the overlap ratio from the microbenchmark.
- If the GPU overlaps at the Vulkan ratio (~0.5) and half of 0x50's time can overlap, ~2-4 ms a
  frame on the GPU's share of the chain: +5-10%. With no overlap on Apple GPUs: ~0.
- It does not remove the 145 ms of ACB waiting or the starvation before 0x50's batches. Those are
  stage 2.

**Risks:**

- **Ordering bugs:** a missed emulator edge shows as one-frame flashes or stale data (the 2026-11-14
  flicker). The safety net plus the census are meant to find those before they show.
- **Deadlock:** none by I1. A watchdog timeout means a host bug.
- **Movies:** the Bink decode runs on ACB rings and waits on graphics labels (display buffer). Run
  `psrun.sh` six times; 0 bad required.
- **Shader caching:** pipelines compiled at first use hold a CP for seconds. Under two queues that
  only lengthens a GPU wait. The 2026-11-18 Vulkan device loss on a cold cache must not reproduce:
  run a cold boot with `DS_ASYNC_COMPUTE=3`.
- **The Metal driver** under two busy queues is less exercised. Soak for 30 minutes.
- **Memory:** a compute queue's slots are made on first use (4 slots).

**Correctness checks:**

- shots at ramparts, Outpost and the title (regional diff ≤ 16);
- draws and dispatches per frame unchanged;
- `psrun.sh` 0 of 6 bad;
- a `DS_RACE_CHECKS=1` run with no more races than the one-queue baseline;
- a frame-watch walk (`DS_FRAME_WATCH`) with one-frame flashes within the one-queue baseline's
  count;
- the census reporting zero unexplained safety-net edges, or each one understood.

**Exit:** image-equal at three places; movies clean; fps measured. If the gain is ~0 and the
microbenchmark showed no overlap, the stage is kept anyway, since stage 2 builds on it.

### Stage 2: ACB recording past graphics-label waits, ring 0x50

**Changes:**

- Section 2.6 for acb0x50: `DS_ACB_PAST=0x50`, with per-stretch journals.
- The I4 value check (`DS_PAST_VERIFY_BYTES=256`).
- The mutual-stretch detector.
- Settle-time submission with a GPU wait on the label's writer (`commit_after` across queues).

**Revert:** `DS_ACB_PAST=` (empty).

**Expected gain.** It removes 0x50's recording from the chain: C is recorded while gfx records A
and submitted the moment L1 is promised.

- Ceiling: stage 0's what-if (b), and the `DS_XWAIT_SKIP=2` bound.
- From today's numbers: the GPU starved ~7.5 ms of a ~40 ms frame, mostly before 0x50's batches.
  Removing all of it gives at most 40 → ~32.5 ms, +23%.
- Discount by the stretch drop rate (the gfx stretches' commit/drop counts in `PAST_WAITS` are the
  model) and by stops before the promise (`DMA_DATA`, `COND_EXEC`, `INDIRECT_BUFFER` in ACB
  streams; stage 0's probe counts them).
- Combined with stage 1, gfx's held work past L2 commits as soon as C is submitted, so gfx's own
  label waits shrink as well.
- Estimate: +10-20% if stage 0's probe shows most 0x50 waits followed by ≥ several hundred
  commands without a conflicting read.

**Risks:**

- **Wasted CPU on drops.** The backoff and conflict list limit repeats. Watch 0x50's busy share.
- **Stale CP reads** a value check cannot see: textures uploaded at record time from pages the
  title's CPU rewrites before L1. Watch shots and frame-watch flashes, and the movie decode in
  particular.
- **Mutual stretches** (the detector must never fire on a correct frame; log it if it does).
- **Rewind across title submissions:** the ACB worker must keep submissions it ran through (the
  `kept` list in `worker`, `mod.rs:2900`, exists for gfx).

**Correctness checks:** as stage 1, plus:

- stretch statistics for 0x50 (begun / committed / dropped / why) in `status`;
- `DS_TRACE_PAST_DROPS` sampled;
- a run with `DS_PAST_DROP=1` (every stretch dropped), which must be image-identical to stage 1:
  that proves the rewind path.

### Stage 3: all ACB rings

**Changes:**

- `DS_ACB_QUEUES=all` and `DS_ACB_PAST=all`.
- One host queue per ring on Metal; `Queue::Compute(k)` and per-queue timelines and releasers.
- The completion coupling measured in stage 0 decides whether per-queue completion is needed.

**Expected gain.** Proportional to the other rings' share of async compute: earlier ≈31 ms of
async compute at 720p, of which 0x50 was ≈22, so the others ≈30%. Expect about a third of stages
1 and 2's gain on top, less where those rings carry small, label-dense work. Their recording
chains also run through gfx (acb0x38/0x30 read V#s a gfx copy kernel writes, metal-native.md),
which limits stage 2's effect there.

**Risks:**

- head-of-line blocking if rings share a queue (not on Metal);
- more simultaneous stretches;
- more queues for the Metal driver;
- the Bink rings (movies).

**Checks:** as stage 2, with the movie test weighted (`psrun.sh` 10 runs).

### Stage 4: the Vulkan port (rig)

**Changes:**

- The same switches.
- FE2 stays on, so the compute rule stays the `progress` rule (`DS_ASYNC_COMPUTE=2`) until FE2
  has per-queue upload validity. Stage 2's stretches work under FE2 (the epoch check `past_check`
  already exists).
- Coalescing and fusion extended to compute-queue batch runs (2.10).
- `VkSubmitInfo2` per wait boundary inside one call.

**Preconditions:** reproduce and root-cause the 2026-11-14 flashes (frame-watch walk with
`DS_ASYNC_COMPUTE=2` and `async_gfx` on) and the 2026-11-18 cold-cache device loss before
enabling by default. This stage lands after the submission-fusion work. Its submission count is a
gate: kernel submissions per frame must not rise.

**Expected gain:** earlier in-run results of ordered async compute were x1.013-1.046
(`mod.rs:1853`), plus whatever stage 2 adds where the rig's ACB waits are on the chain. At
~87 fps (11.4 ms) with 5.9 ms on Mesa's submit thread, the submission cost is the first risk; a
net loss is possible without coalescing on the compute queue.

**Risks:**

- `CONCURRENT` sharing changing image compression (measure GPU time);
- RADV compute-queue count (`vulkaninfo` on the rig);
- wait-before-signal stalls if I1 were ever broken (`DS_IMPORT_LOG=1` logs unsignalled waits,
  `vk/mod.rs:2849`).

**Checks:** the rig's playtest suite (`scripts/linux-playtest.py`), exposure and nexus checks, and
the frame-watch walk.

---

## 4. Decisions (2026-12-10)

The questions this section asked were answered by the coordinator, deciding for the owner while
he is away:

1. **Recording ahead on the compute queues** with value re-checks of small held reads (I4) is
   acceptable behind a default-off switch. It becomes default only after the correctness gates
   pass and a review.
2. **Stage 0 decides** the order of stages 1 and 2.
3. **Graphics plus one compute queue first.** Per-ring queues only if stage 0 shows they would
   matter.
4. **Per-queue completion tracking** if stage 1 needs it, with the global order kept behind the
   switch's off state.
5. **FE2 rework for Vulkan** (per-queue upload validity) is deferred.
6. **Missing references.** `FINDINGS.md`, `RENDERER.md`, `docs/FRONTEND2.md`,
   `tools/schedmodel.py`, `tools/labelflow.py` and `tools/timeline.py`, cited by code comments,
   are Regaliant-era files that never reached this repository. Nothing here depends on them; the
   comments' claims are taken at face value or re-measured.
7. **Acceptance for any ordering change:**
   - the gameplay screenshot within the normal regional diff (13-16) on two runs;
   - `psrun.sh` movie playback correct;
   - a 30-minute gameplay soak without device loss, hangs or flashes;
   - flips/s measured warm, two or more interleaved rounds each.
8. **The Vulkan stage** goes on branch `vulkan`, later, with the rig's agent.
9. **Measure in stage 0** (section 5).

---

## 5. Stage 0 results (2026-12-10, M4 Max, macOS 26.6.2)

Ramparts, the usual gameplay spot (`togame.sh`'s path), `DS_RENDER_SIZE=2560x1440`, the native
Metal backend under Rosetta (`run-metal.sh`, FE2 off), warm caches, three 10 s windows per run.
The tools:

- **`DS_CRITPATH=1`** (`xwait.rs`): every blocking label wait of every command processor, classed
  where it began by where the awaited write was:
  - recorded in a batch not yet submitted;
  - not recorded, its writer CP running;
  - not recorded, its writer CP itself blocked in a label wait (with how long);
  - a CPU label.

  The totals go to `status` and `profile report`, and the class goes into the wait's timeline span
  name. No read hooks; it costs nothing measurable (crit runs 25.0 and 25.7 fps against baselines
  of 25.3-25.7).
- **`DS_PROBE_XWAIT=2`** (`xwait.rs`): the `DS_PROBE_XWAIT=1` probe in the other direction, for
  compute queue 0x50's waits on labels of other queues. It turns on `sync_for`'s diagnosis hooks
  (24.4 fps): a measurement run only.
- **`tools/critpath.py`** over a `timeline <n>` capture: each CP's blocked time by writer and
  class, the time the graphics CP and 0x50 were both blocked, and the GPU's busy time (the union
  of Metal's commit-feedback spans) against the CPs' waits.
- **`tools/metal-checks/queue_overlap.swift`**: the two-queue overlap microbenchmark.

### 5.1 Where the time goes

`timeline 120` with `DS_CRITPATH=1`: 119 flips, 39.85 ms per flip (25 fps).

| Track | per flip |
|---|---|
| graphics CP blocked in label waits | **0.13 ms** |
| compute 0x50 blocked on graphics labels (unrecorded, graphics CP running) | 20.9 ms |
| other compute rings (0x20-0x48) blocked on graphics labels, each | 13.8-27.9 ms |
| graphics CP: waits for a free batch slot ("the GPU behind") | 8.9 ms |
| graphics CP: GPU waits for another queue's batch writing inputs | 2.7 ms |
| GPU busy (union of command buffer spans) | 32.4 ms (81%) |
| GPU time of graphics batches / all compute rings / other (chunks, uploads) | 18.7 / 10.5 / 3.7 ms |
| GPU time overlapping other GPU time | 0.4 ms |
| graphics CP and 0x50 both blocked | 0.13 ms |

- **Every long compute-queue wait is for a graphics write that had not been recorded yet, with the
  graphics CP running** (not blocked). The promise comes 5-9 ms into the wait on average. Waits on
  writes recorded but unsubmitted are nil: `label_early` and `request_label_submit` already cover
  that class. Waits whose writer was itself blocked are under 2% of the time.
- **The graphics CP is almost never blocked on compute labels** (0.13 ms per flip): its stretches
  past 0x50's labels (`past_wait_*`) already take those waits off its path.
- **So the compute queues' waiting is idle time, not critical-path time.** The frame is the
  graphics CP's: recording (its own batches plus the parallel chunks) and about 11.6 ms per flip
  of waiting for the GPU (slots and cross-queue inputs). The GPU is busy 81% of the time and runs
  everything serially.
- The ~145 ms per 310 ms window of 0x50 waiting (section 1.10) reproduces (20.9 ms of 39.85), but
  its cause is the graphics CP's recording, not 0x50's.

### 5.2 Upper bounds (unsafe skips, pictures may be wrong)

Flips/s, three windows each, runs interleaved:

| Run | fps |
|---|---|
| baseline (warm, base1, base2, base3) | 25.2, 25.3, 25.7, 25.4 |
| `DS_CRITPATH=1` (crit1, crit2) | 25.0, 25.7 |
| `DS_XWAIT_SKIP=2` (0x50 ignores waits on other queues' labels) | 25.5, 26.1 |
| `DS_XWAIT_SKIP=1` (graphics CP ignores waits on 0x50's labels) | 25.1, 25.4 |
| `DS_PROBE_XWAIT=2` | 24.4 |

- **Stage 2's ceiling is about +1.5% here**, inside run-to-run noise (baselines 25.2-25.7):
  removing every wait of 0x50 on other queues' labels outright gains 0.4 fps on average.
- `DS_XWAIT_SKIP=1` gains nothing: the stretches already removed that side's waits.
- The look-ahead probe (`DS_PROBE_XWAIT=2`): 988 waits of 0x50 on graphics labels in the window,
  8.3 s in total, **none** followed by a CPU read of what the graphics queue wrote during the wait;
  58 with no graphics writes at all. Recording ahead would be safe (100% overlappable), but by 5.2
  it would buy nothing in this scene.

### 5.3 Metal queue overlap (`queue_overlap.swift`)

The same chains of barriered dispatches (each dispatch behind an encoder barrier, as the backend
records them). Each case is the median of 7, two sessions on an idle GPU:

| Shape | halves alone | one queue, ordered | one queue, 2 command buffers, no barrier between | two queues | two queues / ordered |
|---|---|---|---|---|---|
| narrow (1 group per dispatch) | 10.8 + 10.9 ms | 21.8-23.6 | 11.1-12.0 | 24.1-34.2 | **1.10-1.45** |
| small (16 groups) | 11.0 + 11.0 | 21.8-22.0 | 11.2-11.6 | 26.6-28.0 | **1.21-1.29** |
| wide (4096 groups) | 19.0 + 19.0 | 37.7-37.8 | 36.5 | 36.4-36.5 | 0.96-0.97 |
| wide beside narrow | 19.0 + 10.4 | 29.2 | 19.4 | 18.6 | **0.64** |

- **Two Metal queues do not overlap latency-bound work on an M4 Max: they are slower than one
  ordered queue** (the GPU appears to time-slice the queues). They overlap a narrow chain beside a
  wide one well (0.64), and nothing when both fill the GPU.
- **Within one queue, command buffers with no barrier between them overlap almost perfectly**
  (narrow 0.51 of ordered, wide beside narrow 0.66). Metal 4 orders nothing between command
  buffers by itself. The backend orders them with its start-of-command-buffer queue barrier
  (`start_barrier`, `METAL_CB_START_BARRIER`) and the queue barrier in every `barrier`.
- Vulkan's two-queue ratio (`dispbench.rs`) was 0.48-0.58; on Apple the queue split is the wrong
  tool for narrow work.

### 5.4 What stage 0 decides

1. **Stage 2 (recording ahead on the compute queues) is not worth building now.** Its ceiling here
   is about 1.5%, because the compute queues' waits are not on the critical path. It is feasible (the
   probe found no dependent reads), so it stays in the plan for scenes where the graphics CP does
   block on the compute queues (the Outpost Passage chain of the earlier perf notes). **Deferred
   (decided 2026-12-10); re-measure in Outpost Passage** (`DS_CRITPATH=1`, `DS_XWAIT_SKIP=2`)
   before building it.
2. **Stage 1's lever is the GPU, and on Metal it should not be a second queue.** The graphics CP
   waits about 11.6 ms per flip for the GPU, and the GPU runs every batch in series with ~10 ms of
   compute-ring work per flip. On Apple, overlap comes from **dropping barriers between
   independent work on the one queue**, not from a second queue (5.3). The Metal form of stage 1
   becomes precise ordering on one queue:
   - a compute batch with no unfinished dependency starts without the start-of-command-buffer
     queue barrier;
   - the barriers inside the graphics batches that follow order only after the work they depend
     on, which needs `MTLFence`s or events between producer and consumer encoders instead of
     queue barriers ordering after *all* earlier work.

   That is a backend change (`barrier` in `gpu.rs`) on top of the same dependency rule (2.4), so
   the rule and its census are still the first step. A second queue stays an option only for
   wide-beside-narrow pairs.
3. **First measurement for the one-queue form:** `METAL_CB_START_BARRIER=0` (existing switch,
   unsafe) as an upper bound for overlap at command-buffer starts alone; see 5.5.

### 5.5 Dropping the start-of-command-buffer barrier

`METAL_CB_START_BARRIER=0` (existing switch, unsafe), from the test home's start spot (a second
spot, about 23.2 fps). Interleaved runs:

| Run | fps |
|---|---|
| baseline (w3, ref_a, ref_b, b6, b7) | 23.2, 23.3, 23.2, 23.2, 23.2 |
| `METAL_CB_START_BARRIER=0` (nsb1, nsb2) | 23.3, 22.8 |

No gain. The barriers inside each batch (every `barrier` also encodes a queue barrier after all
earlier work) keep consecutive command buffers in series anyway. The one-queue form of stage 1
therefore needs the producer/consumer ordering of 5.4 item 2 (fences or events in place of queue
barriers), not only a relaxed start. Its first step is an unsafe bound with the same shape: queue
barriers turned into encoder-only barriers for batches of the compute rings, measured with the
timeline to see how much of the graphics CP's ~11.6 ms of GPU waiting per flip it takes away.

### 5.6 Seen during the runs (baseline build, no switches)

- **A freeze**: run `~/.cache/PriSm5/linux-runs/20261211-004300-9589`, no flip after flip 2022
  (freeze-watch report `freeze-2022/`). The graphics CP was in `WaitUntilSafeForRendering`
  (display buffer 1 displayed or queued, 4 submissions pending). Every compute ring 0x20-0x50 was
  in WAIT_REG_MEM on `[0x7041757e20] == 0x7e5` (func 3), whose value was 0x7e3, last written by
  the graphics queue.
- **A tinted picture**: run `~/.cache/PriSm5/linux-runs/20261211-010154-16258`, from gameplay
  start to the end of the run, the blue channel near 0 (yellow-green picture), the runs before and
  after it clean.

### 5.7 Upper bound for one-queue overlap: `DS_SCOPED_BARRIERS`

`DS_SCOPED_BARRIERS=compute|graphics` (measurement only, unsafe, default off;
`hal/metal/backend/gpu.rs`, `scoped_barriers`). The command buffers that one side's threads
record (`gpu-acb*` or `gpu-gfx*`, the latter with its parallel workers) order their encoders
only after their own ring's earlier encoders. Each ring has an `MTLFence`: every encoder waits
for it at its start and updates it at its end. These command buffers get neither the start
barrier nor queue barriers, so they order after nothing else on the queue, and the other side's
work overlaps them. Encoder barriers inside an encoder stay. Orderings across rings are dropped,
so pictures may be wrong. (None was visibly wrong in these runs: the shot diffs to the new
references were 2-19.)

Test home, warm, each run's three 10 s windows (off1's first window was disturbed by a build on
the machine and is left out), the runs interleaved:

| Run | fps | GPU overlap per flip | summed command buffer time per flip | GPU busy (union) per flip |
|---|---|---|---|---|
| off (w5, off1, off2, off3) | 23.3, 23.2, 23.1, 22.7 | 0.28 ms | 34.6 ms | 34.3 ms |
| compute scoped (sc1, sc2) | 23.4, 23.3 | 2.78 ms | 36.5 ms | 33.7 ms |
| graphics scoped (sg1, sg2) | 23.3, 23.3 | 1.08 ms | 34.7 ms | 33.7 ms |

(The overlap columns come from the `timeline 120` captures of off1, sc1 and sg1; a flip lasts
42-43 ms while the timeline records.)

- **The bound is about +1.2% (compute scoped) and +1.0% (graphics scoped)** against the off
  runs' 23.1 average, far below the ~8% that
  would justify building the correct version with per-resource fences or events.
- **The overlap is real but buys no throughput.** With the compute rings scoped, command buffers
  overlap 2.8 ms per flip instead of 0.3. But their summed time grows by 1.9 ms, so the GPU's busy
  time shrinks by only 0.6 ms. The work that overlaps runs slower side by side: the GPU is already
  full while it runs.
- **Why the graphics CP waits for the GPU** (`DS_CRITPATH` timeline, off1): its 9.1 ms per flip of
  batch-slot waits fall entirely in time when the GPU is busy (0.00 ms of them with the GPU idle).
  The 2.7 ms of waits for another queue's batch are almost all in busy time too (0.15 ms idle).
  The frame alternates between stretches where the GPU is the limit and stretches where the
  graphics CP's recording is (the GPU idle ~8.5 ms per flip). Overlapping queues helps neither.

**Conclusion.** On this M4 Max and in these scenes, asynchronous compute does not pay: not
by a second queue (5.3), not by removing the compute queues' CPU waits (5.2), and not by
overlapping on one queue (this section). The levers left are less GPU work per frame in the
GPU-bound stretches and faster graphics recording in the others. Stage 1 (correct one-queue
ordering) is not built. Its switch stays as a tool to re-measure the bound on other scenes (Outpost
Passage), other GPUs (M5, Apple10) or after GPU-time cuts.
