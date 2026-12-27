# Codex handoff: Demon's Souls on Metal, toward 60 fps (2026-12-21)

## Where things are
- Worktree `~/Projects/PriSm5-port`, branch `mac/port`, pushed, clean (head 15278f73). Merge `origin/main` before
  starting and again before finishing: the interface is still evolving.
- Main has the proven Metal engine back (`gpu::hal::metal`, `cfg(gpu_metal)`, cargo feature `metal`, the macOS
  default). The newer work-list backend is feature `metal-native` (not the focus). Game code runs natively
  (arm64 recompiler, `crates/recomp`); no Rosetta, ever.
- Baseline tag `mac-port-baseline`: DeS 720p + MetalFX, **33-37 fps** in gameplay, picture correct.
- Read `docs/design/metal-native-frontend.md` fully: the measurements, the plan, and every attempt so far.

## What limits the frame
- `gpu-gfx` (the graphics command processor thread) is the critical path: ~28 ms a frame, but on the CPU only
  ~64% of it (~18-20 ms). About 10 ms a frame it waits:
  - on its parallel workers' chunks (~1.8 ms), batches/batch slots (~1.8 ms) and held chunks (~0.9 ms);
  - on contended global locks (image cache and write logs);
  - on the title's submissions.
- Its CPU time is spread out: draws 39%, dispatches 20%, shader preparation 12%, resource sync 11%, binding 10%,
  snapshot copies ~5%, Metal driver ~17%.
- 7 graphics workers are each only 25-30% busy.
- The GPU is busy ~22 ms a frame (shader work ~10 ms; the rest is encoder/pass churn and waits). That caps the game
  at ~45 fps even with a perfect CPU side. Compute queues wait 18-28 ms a frame on graphics labels.

## Tried, no gain (all off by default, kept behind switches)
- QoS user-interactive for the GPU threads; fat LTO + `target-cpu=apple-m4`; `DS_BATCH_STAMPS=0`.
- `DS_DRAW_CACHE=1`: repeated-draw stage cache, 9-13% hit rate.
- `DS_GPU_PERDRAW=1`: per-draw payload refresh.
- `DS_GPU_VSHARP=1`: V# descriptors read on the GPU through the page table; only 6.6% of bindings moved.
- The common wall: DeS rewrites its ring and descriptor memory before the GPU runs, so the CPU must still read and
  copy per draw.

## Next work, in order
1. **gpu-gfx's waiting (~10 ms a frame).**
   - Measure a wall-clock breakdown first.
   - Then split or remove the hot global locks (image cache, write logs).
   - Collect worker chunks without blocking, and hand more work to the idle workers.
   - Fix the small hot-path costs: `forward::uncovered` rebuilding its per-thread list on every generation
     (~1 ms), SipHash maps, allocation churn, `Instant::now`.
2. **A DeS ring-allocator hook (per-title patch, `crates/title-packs/packs/PPSA01341/cpu.patches`).**
   It tells us when the title reuses ring/descriptor memory. Then snapshots and CPU descriptor reads can be skipped
   for memory proven stable until the GPU runs, which makes the three switches above pay off.
3. **The GPU's ~22 ms.** Work on ~700 encoders a frame, render passes reopened after compute work, barriers, and the
   compute queues' waits on graphics labels.

## How to test (only this way)
- **Build:** `export PATH=$HOME/.cargo/bin:$PATH; cargo build -p prism5 --release`
  - Also check `--no-default-features` (Vulkan) and `--no-default-features --features metal-native` still compile.
  - Run `python3 tools/check-crate-deps.py`.
- **One gameplay run:** `/private/tmp/claude-501/s/595173668652/scratchpad/ab.sh LABEL [K=V ...]`
  - About 100 s; it prints fps.
  - It uses the test home `~/.cache/PriSm5-testhome` with a pristine save and `XDG_CACHE_HOME=~/.cache/PriSm5-testcache`.
  - If the scratchpad is gone, the script is `tools/run-to-gameplay.py` with those settings plus
    `DS_READONLY_ROOTS=<the .zar>` and `DS_LINUX_INTERVAL_SHOTS=0`.
- **Run order and comparison:**
  - Port everything first, then measure; don't run the game after each small change.
  - Noise is ±1.5 fps, so use two runs per arm.
  - Also compare gpu-gfx CPU per flip: `echo 10 > <run dir>/cpu-profile-now` in gameplay writes `trigger-1-*`.
- **Picture:** check `<run dir>/fm.png` for no flicker or missing geometry, then delete PNGs and trace files.
- **Profiling:**
  - CPU: `xcrun xctrace record --template 'Time Profiler' --attach <pid> --time-limit 10s`.
  - Export only the `time-profile` table.
  - Never `DS_PROFILE_GPU` (it hung the Mac).

## Rules
- **Never touch:**
  - `~/.cache/PriSm5-playhome` or `~/.local/share/PriSm5` (real saves);
  - `~/Projects/PriSm5` (the main checkout) or other worktrees;
  - **the gaming rig: off-limits until Andrew says so** (he's playing on it). Linux/Vulkan dev goes on evo only.
- **Running copies:** before launching, `pgrep -x prism5` must be empty. Never kill a prism5 you didn't start.
- **Security:**
  - Never print or export environment variables, process environments, keychains or shell rc files.
  - No `env`/`printenv` (an xctrace export once leaked an API key).
  - Nothing leaves this machine. Game code and data never go in the repo.
- **Platform gating:** macOS/Metal-gated changes only. Linux/Vulkan behaviour must not change.
- **Commits:**
  - Small commits on `mac/port` with `git -c user.name="Andrew Duncan" -c user.email=andrew.duncan@coyote77.com commit`.
  - No Co-Authored-By or AI trailers. Never bare `git stash`.
  - Pushing `mac/port` is fine. Merging to main needs Andrew's OK.
- **Experiments:** each risky change goes behind an env switch, off by default until two-run A/Bs prove it.
- **Results:** record fps per arm, CPU per flip and what changed in the design doc.
