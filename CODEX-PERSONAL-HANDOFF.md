# Continue the Metal front-end work in personal Codex

Work in `/Users/andrew/Projects/PriSm5-port`, branch `mac/port`. Read
`CODEX-HANDOFF.md` for the workspace and gameplay constraints, then
`docs/design/metal-native-frontend.md` for the findings. The original handoff's
starting commit is historical. The branch was current with `origin/main` at
the start of this profiling turn. The main checkout has unrelated work.

## Completed

- `e96bc7b1` adds graphics submission and lock wait attribution.
- `93694a5f` allows 24 graphics slots on Metal through `DS_GPU_SLOTS_GFX`.
- `614399bc` records the 12/24/24/12 gameplay comparison and test results.
- `c4496db6` records the maintainability rule. Keep clean, behavior-preserving
  code even at flat FPS. Prefer the practical implementation when equivalent.
  Prefer changes that apply across games. Keep workload-specific techniques and
  title-specific hooks independently switchable.
- The batch-slot A/B was 36.2 and 35.8 fps at 12 slots against 36.7 and 36.8
  at 24. The difference was within run noise. Slot waits disappeared at 24
  while waits for batches writing CPU inputs rose. The default is 12.
- On the baseline, collecting graphics worker chunks cost about 2 ms/flip.
  Waiting for title submissions cost about 1.26 ms/flip. Measured image-cache
  and write-log lock contention together was about 0.086 ms/flip.

## Worker handoff work in progress

There is an uncommitted edit to
`crates/runtime/src/gpu/par.rs`. It factors the common wait and result
collection logic and adds Metal-only counters to the existing
`cpu-profile-now` report. Normal and held collections report already-ready
and unposted counts, elapsed time until the worker posts, post-to-observation
time, and result retrieval cost. The result timestamp is sampled under the
existing result lock immediately before storage and publication of readiness.
Safe ordering and cancellation behavior should stay as before.

The first release build and a gameplay census completed. The working source
has a small follow-up that moves timestamp sampling inside the result lock
and corrects comments. Rebuild before keeping or A/B testing the final change.

The local helper and its census output are in the scratchpad:

- `/private/tmp/claude-501/s/595173668652/scratchpad/prism-port-profile.py`
- `/private/tmp/claude-501/s/595173668652/scratchpad/prism-port-handoff.out`

The gameplay sample was 35.4 fps. The valid ten-second profile covered 346
flips and measured 20.68 ms scheduled graphics CPU per flip. The new detail
was:

| Chunks | Ready / unposted | Before post (ms/flip) | Post to observation | Taking results |
|---|---:|---:|---:|---:|
| Normal | 9,064 / 9,207 | 1.476 | 0.381 | 0.009 |
| Held | 3,902 / 1,360 | 0.485 | 0.068 | 0.002 |

The run's single gameplay capture had a strong yellow-green tint relative
to the earlier slot A/B captures from the same location. Scene geometry
was visible. The source of the tint is unverified. The capture followed the
CPU profiling window. Reproduce and compare pictures against the committed
baseline with this edit kept separately before attributing the tint or
evaluating a scheduling change. The capture and its preview were removed.
The quantitative reports remain in the test cache.

If most time passes before workers post, test whether smaller worker chunks
help using the existing `DS_PAR_SPLIT=2` toggle. The helper recognizes labels
starting with `split` for that arm. Use two runs per arm with the same final
release binary and compare FPS, scheduled CPU per flip, worker handoff times,
and the picture. An older chunk-weight sweep at three workers reduced the
reported CP wait, but FPS did not improve, so a lower wait by itself is
insufficient. If post-to-observation dominates, inspect the wake path first.

Use only the local test home and cache, never use `DS_PROFILE_GPU`, and
check `pgrep -x prism5` before launching. Keep the title allocator hook for
later. Record the results in the design notes, check the two alternate
renderer configurations, and merge current `origin/main` before finishing.

## Update (Claude, 2026-12-21 late)

- The worker handoff work above is committed (`4a0e90eb`, `66040bb0`). `DS_PAR_SPLIT=2` lost; the default stays.
- `c18de945`: input waits now name the writer and its progress. They are almost all `gpu-acb0x20`'s
  batch still on the GPU (~0.66 ms/flip). Lock waits total ~0.07 ms/flip, so don't split those locks.
- `c5285c6b`: forwarded-copy readers. `forward::uncovered` and its list rebuild went from 6.7% to 5.1%
  of `gpu-gfx` samples and from 5.8% to 3.1% across the graphics threads. FPS is within noise; there
  was ~1 fps of machine drift during the session. Note: `forward.rs` is shared code. The change keeps
  behavior but also affects Vulkan's CPU cost. Validate on evo later.
- Branch is pushed, 23 ahead of `origin/main` and 0 behind.
- Remaining big `gpu-gfx` waits per flip: parallel chunk ~1.7 ms (mostly before workers post),
  batch slot for the GPU ~1.1 ms, no title submission ~1.2 ms, held chunk ~0.55 ms.
- Helpers in `/private/tmp/claude-501/s/088059192709/scratchpad/`:
  - `profile.py` (BIN env), `summary.py LABELS... [--pictures]`;
  - `hot.py`, `under.py`, `thr.py` for exported Time Profiler XML.
- Later the same night: censuses (`DS_PM4_CENSUS`, `DS_LEAN_POS`, `DS_SNAP_CENSUS`) and
  `DS_SNAP_KEEP` (off: byte comparison costs more than the copy).
  - The stream is 96% identical between frames, but per-draw inputs are not (1.6% repeat by
    position).
  - 80% of snapshot bytes are unchanged; a write-watch check is the plan in the design doc.

## Update (Claude, 2026-12-22 early morning)

- Write-watch kept snapshots: **shelved**. Upper bound `DS_CPU_SNAP=0` (no snapshots at all): 35.9 fps vs
  36.2; `gpu-gfx` CPU −1 ms/flip but waits for chunks and the GPU grow by the same amount. Documented
  in `docs/design/metal-native-frontend.md` (`60672ad1`).
- Main-thread chunk weight (`DS_PAR_WEIGHT` 500 default vs 200 vs ~0): no gain; main CPU falls
  21.2 → 18.8 ms/flip but chunk waits double. Each run is bounded by its slowest chunk.
- Metal System Trace (3.8 s gameplay): the GPU is busy only ~42%, idle in about 20 gaps of 200 µs or
  more per frame. A latency chain: the serial recording rate sets the frame.
- **Astro Bot pulled from the rig** to `~/Games/PS5/Astro-Bot-PPSA21567.zar` (copy only; nothing run on
  the rig). Launcher: `scratchpad/astro.py SECS [K=V...]` (test home `~/.cache/PriSm5-testhome-astro`).
  - `d6567042` recomp: modules over 128 MiB of translation (Astro: 66 M words). Dispatch stub copies
    every 64 MiB; out-of-reach guest targets go through dispatch (pass 2 repeated). DeS unchanged (36.0 fps).
  - `1bbe8cad` recomp: `vcvtps2ph` (F16C), difftest 200/200 against the x86 oracle.
  - `303b7ecb` `DS_FIXED_MOVE=1` (macOS, off): the PS5 libc maps its heap at fixed 12/16/20 GiB. A native
    process has the dyld shared cache `__LINKEDIT` at 11.8–13.4 GiB and a kernel guard at 63–448 GiB.
    Moving the maps gets Astro loading data. Then a worker reads a garbage index (eboot+0x702387b). Likely
    cause: code that uses the fixed heap addresses as constants (eboot has ~200 immediates there). The 12 GiB
    region reads back dyld bytes instead of faulting.
  - **Decision for Andrew:** a real fix is guest memory at an offset from host addresses on macOS (recompiler
    loads/stores + HLE + GPU mirror). That is a large architecture change, not started.
  - Checked: `DYLD_SHARED_REGION=private`/`avoid` do not move the shared cache off 12 GiB (its `__LINKEDIT`
    still ends at ~13.2–13.4 GiB; only the slide changes). The conflict is ~12–13.4 GiB, which the libc
    heap map (12–14 GiB) overlaps. 13.4–63 GiB is free apart from malloc's reservations.
- Worker count sweep: `DS_PAR=10` −3 fps, `DS_PAR=6` ≈ 8 (noise). Defaults kept (`7cf3a585`, design doc).
- Madden 27 (PPSA32904, already on the Mac) on Metal: no flip. The main thread logs ~68k "self-deadlock on
  non-recursive mutex" errors, then jumps to an untranslated address (Madden+0x15300220, `brk #0x5e` fail
  stub). Not investigated. `scratchpad/astro.py` takes `APP=` and `TESTHOME=` for other titles.
- `Reader::read_into` with 16-byte reads: no change (36.1 vs 36.1 fps), reverted.

## Update (Claude, 2026-12-22 late morning)

Both new titles now reach gameplay on native ARM Metal (branch `mac/port`, pushed):

- **Madden NFL 27 (PPSA32904)**: boot, onboarding, main menu, Quick Play, team select, then a full
  game (play calling, clock running, penalties). Menus run about 55 fps; on the field 8-16 fps.
  Fixes: missing HLE imports, mutex settype EINVAL, lenient imports on ARM, recompiler ops
  (crc32, movnti, MMX in the interpreter, xgetbv, locked bts/btr/btc with a register index,
  and several SSE ops), and a Metal GPU hang. The hang: a held end-of-pipe label
  (`late_label`) zeroing a GDS counter slot landed after a DMA_DATA mem→GDS read it, giving
  236M-instance tile draws and a lost device. `Cp::sync_reads` now writes held labels first
  (macOS-gated, but **the same ordering bug exists on Linux**). The absurd-draw drop is now
  2^28 on macOS.
  Known visual bugs: bluish skin, player silhouettes black on team select, occasional garbled
  UI glyphs (worse with `DS_LATE_LABELS=0`).
  Drive script: scratchpad `madgame.sh` (OCR via Vision `ocr` helper) boots to kickoff.
- **Astro Bot (PPSA21567)**: new game, intro skipped (pause → Skip), desert crash-site scene
  renders correctly at about 13 fps. Save-select menu about 6 fps: frames of 170-430 ms with the
  GPU busy 21-37 ms. The waits are CP label waits on gpu-acb0x40 and GPU waits for CPU-side
  reads: the cross-queue latency chain. CPU sample: idle.
- Title packs gained `env.defaults` (KEY=VALUE, applied at boot on macOS arm64 when unset):
  Madden `DS_LENIENT_IMPORTS=1`; Astro `DS_SHARED_TAIL=1 DS_FIXED_MOVE=1`.

Not macOS-gated, so Linux behaviour changes and Andrew should review: new HLE stubs in
`missing.rs`, `equeue.rs`, `misc.rs`, `fs.rs`, `rtc.rs`, `app.rs` and `audio2.rs`, and mutex
settype now refusing out-of-range types.

Next: performance for both titles (the Astro cross-queue waits; Madden on-field frame time),
then Madden's skin shading.

## Update (Claude, 2026-12-22 afternoon)
- Draft PR #4 on andrewrduncan/PriSm5 (mac/port -> main) carries all of this; its body lists the shared changes Vulkan must regression-test. Push with the andrewrduncan gh account (gh auth switch), then switch back.
- Madden colours fixed (bfd536f0): the display buffer registers ARGB (0x8100000000000000) and is written through BGRA T#s; presenter + screenshots now follow the registered order (`present::swapped_order`). Metal only; Vulkan presenter will show the same swap for Madden.
- recomp (b2d12500): cmovp 16-bit, bsr/bsf of zero, rsqrt of 0/inf. difftest over all Madden modules otherwise clean (precision only).
- rdna (a8a21669, shared): LDS ds_append/ds_consume, GDS ds_inc/ds_dec, GDS ds_write_b64. Madden gameplay went from near-black to normally lit.
- Progress bar while a game starts (5b650f4d, 33adc411): PRISM5_PROGRESS file written by runtime/startprogress.rs, drawn by the OS app.
- Open: Madden gameplay has a black band over the bottom quarter (y 800-1005) with team-colour blocks. The gameplay UI layer is 0x7180000000 (RGBA8, CMASK 0x7180870000), cleared only by a CMASK fill kernel (cs 0x7120003100, value 0); the end-of-frame composite builds a tile mask from CMASK. The band in the UI layer holds B10G11R11 scene bits (the memory is reused within the frame). Being traced with DS_TRACE_CLEARS=1. Also: missing score-bar text, small black blocks top-left.
- The "fast clears refused" counter (~40%) is mostly false alarms: depth targets written over other images' metadata.
