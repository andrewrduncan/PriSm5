# Rebuild speed: measurements and the crate-split verdict (2026-12-04)

## Where a one-line rebuild goes (fastrel as of 4ea8c67, `-Ztime-passes` via RUSTC_BOOTSTRAP)
Edit = one character inside the first `info!`/`warn!` string of a file.
- With release's default crate-local ThinLTO (fastrel = release + incremental): 22 s total,
  of which LLVM_thinlto ~10 s and codegen_to_LLVM_IR ~9.5 s: ThinLTO re-optimizes across all
  256 incremental code units after any edit, so incremental reuse barely helps.
- With `lto = "off"`: a tiny-file edit (achievements.rs) still costs ~10-15 s: LLVM_passes 5.6,
  finish_ongoing_codegen 3.8, misc_checking_3 3.0, lints 1.4, resolve 0.9, mono collection 0.9,
  partition 0.8, dep-graph serialize 0.8 — whole-crate fixed costs of one 172k-line crate.

## Timings (one-line edit, ms; machine shared with another agent's game runs, so noisy; best of 3)
| profile | hitch.rs | exec.rs | images.rs | mem.rs | achievements.rs |
|---|---|---|---|---|---|
| release | ~38 000 | | | | |
| fastrel @4ea8c67 (ThinLTO on) | ~22 000 | ~22 000 | | | |
| fastrel, lto off (this commit) | 11 977 | 8 365 | 7 081 | 8 885 | 9 711 |
| + debug = 0 (`fastdev`) | 9 728 | 7 733 | 6 702 | 4 875 | 5 146 |
| + split-debuginfo=unpacked | 13 772 | 10 792 | 7 920 | | 9 647 |
| + opt-level 2 | | 11 391 | 7 266 | | 9 941 |
gold linker: no gain (link is ~0.2-1 s). opt-level 2 and split-debuginfo: no gain.

## Module graph (crate::X references between top-level modules)
gpu is 109 763 of 172 439 lines and holds every hot file (exec 28.7k incl. exec/, fe2 8.4k,
cp 8.2k, images 8.2k, resident 5.2k). It references mem (210), platform (133), hle (108),
engine (91), hosted (91); hle -> gpu (42), platform -> gpu (101), mem -> gpu (91),
pcsettings -> gpu (28), prepplay -> gpu (101), engine -> gpu (17). Every sizeable module is in
one dependency cycle with gpu. Inside gpu, the only true leaves are swizzle_tables (5.2k lines
of const data), trcache, smalltrack; tiling needs pool, which needs prio -> tune/platform.

## Verdict on splitting
A split that helps needs the hot code in a crate whose dependents are few and the cold code
below it. Here the hot code (gpu) is most of the crate and everything cold depends on it and
it on them. Extracting anything sizeable means breaking those cycles with traits/callbacks
through the hot files themselves (exec.rs, images.rs, fe2.rs, resident.rs, mem.rs, os.rs) —
the files other agents are editing right now — so it cannot be done as file moves, and the
leaves that can move (~6k lines, mostly const tables) would save well under a second.
What does pay: dropping crate-local ThinLTO in the dev profile (22 -> 8-12 s) and, optionally,
line tables (`fastdev`, a further ~15%).

## If a split is wanted later
Order of cuts with the best payoff per cycle broken: (1) `hle` behind a trait for the few
gpu/mem calls it makes (42 + 25 refs) -> crate below gpu; (2) `pcsettings` + UI (6.5k) via
registration hooks; (3) shader translation (shaders.rs + rdna) behind an interface used by
cp/exec. Each needs edits in hot files: do it when no other branch is editing them.
