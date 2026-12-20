# Demon's Souls (PPSA01341, PPSA01342), version 01.007.000

The Mac side's pack for this title. Measured on an M4 Max, native arm64 build (`mac-recomp-v0`),
720p rendered, MetalFX to the screen.

## cpu.patches: 28 translator patches

| Group | Patches | What it does | Why it can't be generic (yet) |
|---|---|---|---|
| Job-worker waits | 3 (`spin-idle` x2, `spin-work`) | the 13 job workers' polling loops back off when a look finds nothing | the translator can't tell a polling loop from work; a generic spin detector is open work |
| Thread-private data | 3 `relaxed` ranges in libc (memset, bcopy/memmove/memcpy, bzero) | no x86 ordering barriers where only one thread sees the data | needs proof that the data is private; for libc a generic system-library rule should replace this (one libc for every title) |
| Render size | 10 `dispmode::*` hooks | the player's render size reaches the title (it fixes its own) | the title has no setting for it |
| Title fixes from the x86 build | 12 hooks: frame step, culling-read holds, view/decal mask waits, vegetation spawning and pool, stereo movie sound, collision unload | the x86 build's `titlefix.rs`, as hooks the translator calls | each names the PriSm5 behaviour it stands in for (`titlefix.rs`); they go when that is fixed |

Gains (each against the pack without it): job-worker patches 10 -> 22 fps; render-size hooks 22 ->
28.5 fps at 1080p, 35 at 720p; libc `relaxed` gameplay audio underruns 53% -> 38%; the frame-step
hook is what keeps game and audio time at real time when the title runs below 60 fps (without it,
both run at half speed at 30 fps).

Turn off for a comparison: `PRISM5_PATCHES=0` (all), `PRISM5_PATCHES_OFF=<name part>,...` (read by the runtime's `native::set_title` on the `mac-recomp-v0` build; on `mac/recomp` the runtime doesn't apply packs until mac-requests.md §2 lands).

## gpu.patches

None yet. Candidates, from docs/design/metal-native-frontend.md: the GPU culling and occlusion
passes (bitmasks read back by the CPU) and the smoke/fog volume that must hide the level while it
loads.

## Open

- Audio degrades over minutes of play: the title mixes its sound on one job-worker thread, and the
  mix's cost per 5.3 ms grain grows as sounds start (about 18 -> 31 voices) until it no longer
  fits. Most of that cost is the title's own mixing and FFT code, translated.
