# Memory on 16 GB Macs

Status: measured (2026-12-11, M4 Max, Demon's Souls ramparts as the test case). On by default,
with opt-outs: packed SPIR-V and a bounded MSL map (`DS_SPIRV_PACKED=0`, `DS_MSL_MAP_MIB=0`),
and on Metal purgeable parked textures (`DS_PURGEABLE=0`; Vulkan has no purgeable memory and
does not park). Design only, on hold: the copy-out of cold GPU-written images (section 4).
Paths are relative to `crates/runtime/src/gpu/`. Nothing here is per title: every
rule is by image kind, age and memory state.

## 1. Where the memory is

`footprint` of a gameplay session: 22 GB.

| Part | Size | Notes |
|---|---|---|
| Guest memory (untagged VM_ALLOCATE) | 12 GB | `memscan`: 12.5 GB mapped, 7.3-7.8 GB resident (2.1-2.7 GB of it all-zero pages), 4.5-4.9 GB compressed or paged out. The title touched 11.2 of its 11.4 GB direct memory. |
| Metal, owned (graphics) | 6.2 GB | Textures ~3.4 GB, GPU-written images ~1.7 GB, buffers. |
| IOAccelerator (graphics) | 1.0 GB | |
| malloc | 2.4 GB | Before the encoder fix (below): 980,598 leaked render encoders, 270 MiB. |

The footprint counts guest memory whatever the OS does with it (compressed and swapped pages
included), so no engine change takes a gameplay footprint well under 16 GB: guest ~12.2 GB,
malloc ~2 GB and the GPU side at its 4 GB budget already make ~18 GB. The measure that can fall
is physical memory under pressure: the compressor takes the guest's zero pages for almost
nothing, and what the engine holds beside the guest can be given back. Zero guest pages cannot
be freed from our side while the guest runs (a write between the scan and the free would be
lost).

The medium allocations (64 KB-1 MB, 1.4 GB), by `malloc_history`:

| Holder | Size | Change |
|---|---|---|
| SPIR-V of every translation, held all session (`Translated::out.spirv`) | 654 MB | `DS_SPIRV_PACKED` (section 2) |
| MSL text map (`hal/metal/store.rs`, `Store::to_msl`) | 191 MB | `DS_MSL_MAP_MIB` (section 2) |
| Draw render encoders in flight | 109 MB | working set |
| Decoded RDNA programs | 78 MB | |
| Clear/blit render encoders | 34 MB | leak, fixed (`f0b6a54`) |

## 2. Shader memory (`DS_SPIRV_PACKED`, `DS_MSL_MAP_MIB`)

- Packed SPIR-V (default; `DS_SPIRV_PACKED=0` opts out): each translation keeps its module deflated (`shaders.rs`,
  `Translated::spirv`); pipeline builds inflate it (compute in `exec.rs`, graphics in
  `exec/draw.rs`). Lossless: the words a pipeline gets are the words translated. Every reader of a
  translation's module goes through `spirv()`; `build_compute_pipeline` takes the module as its
  own argument so that no caller can pass an emptied one.
- Bounded MSL map (default 32 MiB; `DS_MSL_MAP_MIB=<n>` sets it, `0` keeps all of it): the MSL
  map keeps at most n MiB of source, least recently used dropped
  past it. A dropped stage comes back from its file or is converted again; conversion is
  deterministic, so either way it is the same MSL.

## 3. Purgeable parked textures (`DS_PURGEABLE`)

- Which: the textures eviction may take (uploaded, not GPU-written, no GPU-written blocks, unused
  for `EVICT_AGE` flips), write-tracked, with no pending clear, overwrite note, stencil or
  metadata link.
- Park (`Images::park_cold`, from `maybe_evict`): out of the cache as eviction does it (every
  lookup memo invalidated), kept aside with its write tracking on.
- Purgeable (`park_settle`): once no batch can name it (`exec::quiet_done`, the rule that frees
  buried images), its texture goes `MTLPurgeableStateVolatile` and leaves the residency set. The
  OS may then take its memory under pressure instead of compressing or swapping other memory.
  Volatile private textures still count in `phys_footprint` until the OS takes them: a
  standalone test (512 MiB of 256x256 to 4096x4096 private textures, no pressure) read the same
  footprint before and after `Volatile`. What this gives is physical memory under pressure, not
  a smaller footprint.
- Unpark (`Images::unpark`, at a lookup miss of the same key): `NonVolatile`, back in the
  residency set. Memory kept: back in the cache as it was, then `refresh`ed against guest memory
  exactly as a cached texture is at every lookup (write tracking covers CPU writes, GPU writes and
  remaps, the same tracking a live texture relies on). Memory taken: destroyed and made anew,
  as after an eviction.
- Bounded: parked textures beyond the GPU-side budget are destroyed, the longest parked first.
- On by default where the backend has purgeable memory (`Backend::PURGEABLE`: Metal).
  Vulkan has none: it does not park unless `DS_PURGEABLE=1` asks, and then nothing turns
  volatile (`set_purgeable` returns None).

### Results (2026-12-11, pristine test save, M4 Max 36 GB, x86_64 build under Rosetta)

Packed SPIR-V and the MSL map (`DS_SPIRV_PACKED=1 DS_MSL_MAP_MIB=32`), 4 rounds each way:

| | off | on |
|---|---|---|
| fps (ramparts, 3 samples) | 23.1, 23.2, 22.8-23.2, 23.1 | 23.0, 22.9, 22.6-22.9, 23.0-23.2 |
| SPIR-V held | 614 MiB | 200 MiB (about 1745 inflations per run) |
| MALLOC_MEDIUM | 1220-1406 MB | 681-698 MB |
| compute / graphics pipeline build time | 5.1-5.9 s / 6.3-6.4 s | 5.2-5.7 s / 6.3 s |
| hitches >= 50 ms | 22-51 | 26-34 |

Pipeline builds are no slower. Footprint goes down about 0.7 GB.

Purgeable parked textures (`DS_PURGEABLE=1`), 2 rounds each way:

- fps 22.9 and 22.8-23.1 on against 22.8-23.2 and 23.1-23.2 off, which is inside the spread.
  Shot diffs are 7-9 against the off arm, and 13-16 is normal between runs.
- About 98 textures (575 MiB) are parked and made volatile in a 3-minute run. With no
  pressure, the OS took 146-486 MiB of it.
- The movie gate passed (4 of 4 runs clean).
- The 20-minute soak passed: end fps 26.8-27.0, 0 lost, 0 waits over 3 s, 0 errors, and the
  shots were correct. The OS took 1480 of 1570 MiB purgeable. 3954 textures were taken back
  purged and made anew, with no visible fault. Hitches were 115 at 50 ms or more, 26 at 100 ms
  or more and 3 at 250 ms or more; an earlier off soak had 346, 52 and 13.
- Under pressure, with a second process holding 8 GiB of incompressible memory for 6 minutes:
  - The game ran correctly: end fps 27.8, 0 lost, 0 waits, 0 errors, and the shots were correct.
  - 8947 textures were parked and 8069 made purgeable.
  - The OS took up to 701 MiB, and 49 textures were taken back purged and made anew.
  - The compressor grew to 11 GB and swap grew by 5.7 GB in about 70 s, so the watchdog ended
    the holder. The OS took little of the volatile memory: on this OS, compressing and swapping
    come before it purges volatile textures.
  - The off arm was not run, so there is no A/B under pressure.

## 4. Cold GPU-written images: copy-out (design, not built; on hold)

GPU-written images are never evicted: guest memory does not hold their contents, and evicting
idle ones lost 4-2's architecture (TRIED.md 2026-10-19). In play they are ~1.7 GB, 389 MB of it
unused for 600+ flips (the largest a 1024x1024x80 D32 array, 322 MB, and a 256x256x360 RGBA16F
array, 180 MB). The design keeps their bytes exactly, in memory the OS can compress or swap.

**Which.** `gpu_written`, unused for `COLD_AGE` flips (600, ~27 s at 22 fps), at least 4 MiB,
single-sample, every level and layer copyable to a buffer, not a display buffer, not one of the
left render sizes (`free_left_targets` frees those), no pending clear or overwrite note. Only
while the GPU side is over its high mark after textures were parked or evicted, the largest
first, until under the low mark.

**Out.**
1. Taken out of the cache as `park_cold` does (memos invalidated), still keyed in a side table
   with its whole cache entry (`write_gen`, `mip_gens`, `gpu_parts`, `span`, `layout`, `writer`,
   and its `owned` and `gpu_bases` entries, which stay so that buffer writes and zero fills over
   its guest bytes are still seen; see below).
2. Once no batch can name it (`quiet_done`), and after the last batch submitted on every queue
   (the copy's command buffer waits on each queue's timeline value then): a blit of every level,
   layer and aspect into a shared `MTLBuffer` made with `newBufferWithBytesNoCopy` over
   page-aligned anonymous memory (`mmap`). Depth-stencil formats are copied aspect by aspect,
   block-compressed ones block by block: the bytes, not a conversion. Vulkan: the same through a
   host-visible buffer and `vkCmdCopyImageToBuffer`.
3. When the copy is done: the buffer object released (the anonymous memory stays ours) and the
   texture buried. The bytes are now plain process memory: compressed or swapped under pressure.

**Back.** At its next lookup (the miss path, as `unpark`): a new texture of the same
description, the bytes uploaded with the same blits reversed (the existing upload path from a
no-copy buffer), the entry back in the cache with all its fields, the memory unmapped. Its
first use after that waits for the upload as a first use of a refreshed texture does now.

**Writes while it is out.** A live GPU-written image learns of buffer writes and CP DMA over its
guest bytes through `owned` (`overwritten`, `reload_overwritten`), and of zero fills through
`zero_fill_targets`. Those indexes keep naming a copied-out image. A write that covers it marks
the copy stale: the image comes back from guest memory as `reload_overwritten` does now (its
contents are then guest memory's). A zero fill marks it to come back cleared. A partial write is
applied to the copy (it is bytes in our memory) only where its layout is linear; otherwise the
copy is restored first, then the write handled as for a live image. Render-target use of its
key (a new target of the same size and format at the same address) brings it back first, as a
lookup does.

**Cost (estimates, to be measured).** Out: one blit of its size (322 MB: some ms of GPU time) and no CPU copy. Back: one
upload (the same), a first-use wait of that order: counted as a hitch cause of its own
(`hitch::Kind`), and the copy-out stops for an image brought back within `COLD_AGE` flips of
going out (no ping-pong).

**Exactness checks before any default.** A GPU test that writes random bytes into images of
every format class (colour, depth, depth-stencil, BC, 3D, arrays, mip chains), copies out and
back, and compares every byte; a forced mode (`COLD_AGE` 30, no pressure needed) through the
stress tour that lost 4-2's architecture in 2026-10, with shots compared to a run without it;
the gates of section 3.

**Switch.** `DS_GPU_IMAGE_COPYOUT=1`, default off; report before any default-on.
