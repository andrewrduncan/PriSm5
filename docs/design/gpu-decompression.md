# GPU decompression of streamed assets

Status: draft for discussion (review 2). Docs only; nothing here is built. Figures are from the
GTA io1 run (notes-gta.md, 2026-12-19T11:35Z, v178, driving 300-560 s) unless said otherwise.
Codex task T4 (codexdev-session/TASKS.md, "measure where asset decompression burns CPU") will
supply the figures this draft still lacks; places that wait on it say **[T4]**.

## 0. Summary

- The PS5 decompresses in its I/O path (a hardware Kraken unit); a PC does it on the CPU unless we
  move it. Data reaches a title through three kinds of decompression (section 1); only one of
  them, the `.zar` blocks, is ours to change freely.
- io1's figures say the `.zar` layer is not the cost today: 27 ms of decompression a second
  (5.5 % of one core) for 21 MiB/s stored, 44 MiB/s out. The stall the player sees is the
  queue in front of it: APR runs one submission at a time per priority, so a burst waited up to
  917 ms (517-521 s) while 264 MiB/s went through. That is a pipelining problem first.
- The user's observation ("all assets through the CPU when streaming fast") still stands for
  two cases this draft keeps in view: rates far above io1's (a fast-travel / GT7 track load,
  hundreds of MiB to GiB per second), and the title's own in-file compression, which runs on
  the title's threads and which io1 does not see at all **[T4]**.
- Proposal, in order: (A) pipeline and parallelise APR on the CPU (generic, small, fixes the
  burst); (B) GDeflate blocks in `.zar` and a Vulkan compute decoder for large reads, behind a
  switch, only if A plus T4 show the CPU decode is the limit at the rates we need; (C) the
  title's own compression: generic routes first, an opt-in plugin only where those fail.

## 1. Where decompression happens today, and what each costs

| Where | Code | When | Cost known |
|---|---|---|---|
| PS5 package (PFSC) Kraken blocks | `crates/ps5pkg/src/kraken.rs` (decoder), `crates/dsconfig/src/convert.rs` (`.pkg` -> `.zar`) | once, at conversion; or on every read when a game runs from a `.pkg` | conversion time only; a `.pkg` game pays Kraken decode on each read (`PKG_THREADS`) |
| `.zar` blocks | `crates/dsconfig/src/zar.rs`: 64 KiB blocks, each a zstd frame or stored; 256-block (16 MiB) cache; reads of 32+ blocks (2 MiB) split over `THREADS` (`DS_ZAR_THREADS`, default cores/4 clamped 1..4) | every read, on the reading thread: for APR that is the worker (`hle/libs/ampr.rs` `worker`, one in-order worker per priority) | io1 driving: 21.3 MiB/s stored -> 43.6 MiB/s; 27 ms/s reading + 27 ms/s decompressing over all threads; queued 12.8 ms mean, run 4.5 ms mean; burst at 517-521 s: queued up to 917 ms, run up to 771 ms, 264 MiB/s out |
| The title's own compression inside its files (e.g. archive formats with compressed entries) | the title's code, on its threads | whenever it unpacks | not measured **[T4]**: perf on the title's threads, decoder-like loops |

Reading of io1: zstd decodes at roughly 1.5 GB/s per core on the rig (44 MiB/s for 27 ms/s
agrees), so matching the PS5's stated typical 8-9 GB/s of decompressed I/O would take five to six
cores of zstd decode, if a title ever streamed at console rates. GTA in io1 does not
do that; the burst shows what does hurt: in-order APR with one worker, where a 771 ms
submission holds everything behind it.

## 2. Step A (generic, CPU): pipeline APR before moving anything to the GPU

The guest contract is in-order *completion* per queue (`ampr.rs` header: "strictly in order"),
not in-order *work*. Within that:

1. **Read and decode ahead.** While record N runs, read and decode the file ranges of the next
   records in the same submission and the next submissions (bounded, e.g. 64 MiB in flight),
   into staging; copy into guest memory and write completions in order. Wait / map / counter
   records are barriers: nothing after one is started early unless it is a pure read of a file
   into memory the barrier does not touch.
2. **Decode in parallel for mid-size reads.** `PAR_MIN` (32 blocks = 2 MiB) leaves most APR
   reads on one thread; lower it, and share the decoder pool across all reads instead of per
   read, so a burst of many 256 KiB reads uses every decode thread.
3. **Thread priority.** The decode pool and APR workers run at normal priority next to gfx
   recording; on Linux `SetThreadPriority` is a stub (R2-9). Give the pool its own lower nice
   level so a burst does not take cores from gpu-gfx.

Expected: the 917 ms queue wait falls to about the decode time of what is ahead of a request
divided by the pool's threads; the steady cost is unchanged. Measure with T4's counters.

## 3. Step B: GDeflate in `.zar`, decoded by a compute shader

Only if, after A, T4 shows the CPU decode as the limit at the rates a title asks for (GT7 track
loads and GTA fast travel are the cases to measure), or the decode threads measurably take
time from recording.

### 3.1 Format
- GDeflate (the GPU-parallel Deflate variant published by Microsoft for DirectStorage, reference
  code under an open licence; record it in docs/PROVENANCE.md before use): a block is cut into
  tiles that decode in parallel across a workgroup.
- `.zar` version 2: a per-block codec tag (stored / zstd / GDeflate) in the offset records, so
  one archive mixes codecs. `convert` chooses GDeflate for files that are read in large runs
  (by size, or by an access log from a first run); small and random-access files stay zstd.
  Version 1 archives keep working. A CPU GDeflate decoder is required too: verification at
  conversion, platforms without the GPU path, and fallback.
- Cost: GDeflate compresses worse than zstd (expect larger archives; measure on GTA's files)
  and conversion is slower. The archive's SHA and verify step are unchanged.

### 3.2 Runtime path
- APR (and only APR: plain `read` stays on the CPU) sends reads of at least a threshold
  (start at 2 MiB, tune) whose blocks are GDeflate to a GPU decode queue; smaller reads and
  zstd blocks take step A's CPU path.
- The decoder runs on the async compute queue (docs/design/async-compute.md), batched: one
  dispatch per batch of blocks, compressed bytes uploaded to a staging buffer, a timeline value
  per batch. The APR worker waits on that value before it writes the completion, so the guest
  sees the same order and the same completion words as today.
- **Where the output goes is the design question.** Guest memory is host memory (the guest's
  CPU reads it; the GPU sees it through imports and the mirror). Decoding on the GPU and
  writing into imported host memory sends the compressed bytes up and the decompressed bytes
  back over PCIe, after which textures are uploaded again: twice the bus traffic for a CPU
  saving. The win exists only when the output stays on the card:
  - (B1, first) decode into host memory anyway, measure. Simple, correct, probably no gain
    except freeing CPU cores; worth it only if cores are the limit.
  - (B2) decode into the mirror / image slabs directly and mark the guest range
    "device-newer" in the coherence tracking, so a CPU read of it faults the bytes back
    (how GPU-written ranges are handled today must be checked first). Gains the upload, but touches the most
    delicate code we have; only with a design review of its own.
  - NVIDIA's `VK_NV_memory_decompression` can replace the shader on NVIDIA; the shader stays
    the portable path. Metal needs its own port of the shader.

### 3.3 Risks
- Correctness: every GPU-decoded block checked against the CPU decoder in a debug mode
  (`DS_GDEFLATE_VERIFY=1`), and the conversion's verify pass decodes with both.
- Card time: decoding competes with rendering on the card, which today is the larger limit
  (about 56 ms busy a frame in GTA's boat window). Decode on the async queue at low priority;
  never on gfx.
- Latency of small reads rises if they queue behind GPU batches: the threshold keeps them on
  the CPU.

## 4. Step C: the title's own compression

On the console a title that compresses inside its files decodes on its own CPU cores (or asks a
system service); we run that code as it is, so it costs the same CPU work, on cores that are
also running our recorder. Options, generic first, per the plugin policy (opt-in-plugins.md):

1. **Generic, nothing title-specific:** give the title's threads the cores they need (thread
   priority and affinity as on the console, R2-9; fewer of our threads competing); if a
   system library offers decompression to titles, implement it natively (HLE of the
   library is native behaviour, not a patch) and, if it is large, route it to step B's
   decoder.
2. **Opt-in plugin, only if 1 fails and T4 shows a title spending significant time in a
   decoder statically linked into its own code:** a title patch that redirects that function
   to a native (CPU or GPU) implementation, keyed by title ID + version + code hash, with the
   manifest of opt-in-plugins.md (why_not_generic, measured gain, picture/output check: the
   decoded bytes must be identical, checked by running both for a while).

## 5. Measurement plan

All runs on the rig through the gta session; none here.

- T4's counters (APR queued / run per priority, `.zar` decode ms per thread, bytes stored /
  out) plus its perf profile of the title's threads, in:
  - GTA driving 300-560 s (io1's stretch, the 517-521 s burst) and a fast-travel or
    long-distance drive;
  - GT7 track load and the first lap, once GT7 runs that far.
- For each: decode ms/s, APR queued p50 / p99 / max, the title's time in decoder-like
  functions, hitches > 100 ms that line up with APR bursts, gameplay median and 1 % low.
- Step A's gain: the same stretch with and without (behind `tune`), queued max and hitches.
- Step B (if built): archive size and conversion time against zstd; GPU decode GB/s on the
  rig; card ms a frame taken by decoding; CPU ms/s freed; hitches.

## 6. Order of work

1. T4 (counters, perf script); the gta session runs it when the rig is free.
2. Step A (APR pipelining, shared decode pool, lower `PAR_MIN`, pool priority): Codex,
   reviewed here; A/B on the rig.
3. Decide on step B from 1-2's figures. If yes: `.zar` v2 codec tag and CPU GDeflate decoder
   with conversion support; then the compute decoder with B1 output; B2 only after its own
   review.
4. Step C per T4's findings, generic route first.
