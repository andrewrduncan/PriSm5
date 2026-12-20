# Title packs: per-game CPU and GPU patches for the Mac side

Status: CPU half built (`crates/title-packs`, read by `recomp::patches`); the runtime applies it on
the `mac-recomp-v0` build only, until mac-requests.md §2 lands on main. GPU half designed here,
nothing reads it yet. Follows docs/design/opt-in-plugins.md and the per-game patch policy
(2026-12-19: per-game patches allowed to run a title correctly or efficiently, organised per
title ID, never changing the title's files).

## 1. Layout

```text
crates/title-packs/packs/<first title ID>/
    cpu.patches    the translator's patches (recomp::patches; format in its module docs)
    gpu.patches    the Metal backend's technique patches (section 3)
    README.md      what the pack does, measured; why each part can't be generic
```

`title_packs::FILES` builds every `*.patches` file in, so a translation's cache key covers it. The
crate is data only, depends on nothing and nothing PC-side depends on it. `recomp` reads
`cpu.patches`; `backend-metal` will read `gpu.patches`.

## 2. The rules every patch keeps

- Keyed on what it touches, never on the title's files: a CPU patch on the hash of the code bytes
  it patches (`expect`), a GPU patch on the hashes of the GPU programs it recognises. Another
  version of the title is left alone and the mismatch logged.
- Changes how the title runs here, not what it does: no content of its own (textures, meshes,
  hand-written shaders standing in for the title's, text).
- Every patch can be turned off by name for an A/B (`PRISM5_PATCHES_OFF`; `DS_GPU_PATCHES_OFF`
  for the GPU half), and each application is counted in the status lines.
- A patch whose trick a second title needs becomes generic code; the pack then keeps only the
  setting.

## 3. GPU technique patches (gpu.patches)

A technique patch recognises one rendering technique of the title in the work IR (`guest-gpu`)
and records it for Metal another way: the same result, cheaper or without a round trip the PS5
pays nothing for. The recogniser runs on the IR as it is decoded, before the backend records it.

Same line format as `cpu.patches`:

```text
title Demon's Souls
ids PPSA01341 PPSA01342

[GPU culling: occlusion masks read back]
match cs 0x1f2e3d4c5b6a7980          (a compute program, by its code hash; any number of lines)
match cs 0x0123456789abcdef
then  label-wait                     (what follows them in the IR: a wait, a copy, a draw...)
do    readback-early                 (one of the backend's techniques, by name)
why   the CPU reads the masks a frame later; the wait for them stalls recording
```

- `match <stage> <hash>`: the programs that make up the technique, in order, by the code hash the
  shader translator already keys its store on. All must appear in one work list.
- `then <IR item>`: optional context after them, so a program used elsewhere is not caught.
- `do <technique>`: a function in `backend-metal`'s table of techniques, by name, the way a CPU
  hook names a runtime function. The backend refuses a pack naming one it doesn't have.
- `why`: the assumption the technique relies on, logged with each application.

Techniques are backend code (reviewed, tested); a pack only chooses where they apply. A technique
that applies to every title (a recognised fill kernel, say) is not a pack entry at all: it is a
generic peephole in the backend.

## 4. Turning packs on

Today the CPU half is on by default for its titles (the user's call: Demon's Souls without its
pack runs at half speed with broken audio). opt-in-plugins.md §5 proposes a per-game list with
proven entries; when the setup app gets that list, a pack's parts appear there with their README
measurements, and anything that changes the picture defaults off.
