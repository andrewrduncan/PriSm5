# Texture residency: streaming instead of a cache that fills

Status: design (2026-12-19); steps 1 to 3 written behind `tune residency` (off), not run yet; nothing here is measured
unless it says so. Paths are relative to `crates/runtime/src/gpu/`. Nothing is per title.

The goal: while the player drives or flies, textures come and go without end, and video memory
stays level with room to spare. An image is never left out of a draw for want of memory.

## 1. What an open world does to us today

GTA VI, a 50 minute session on a 16 GB card (2026-12-19). After 47 minutes the world went black,
the HUD still drawn. Figures from that run's log, by its own status lines:

| What | Figure |
|---|---|
| Video memory in use, median (budget for us ~14,620 MiB) | 14,741 MiB |
| Mirror of guest memory, median | 3,776 MiB |
| Batch slots, median | 1,604 MiB |
| GPU-written images, start of play to end | 2,282 to 3,494 MiB, never evicted |
| Of them large and unused for over 120 flips, median / most | 692 / 2,066 MiB |
| Driver, pipelines, swapchain (at the end) | 1,209 MiB |
| Free inside image slabs, median / most | 760 / 4,772 MiB |
| Textures evicted | 342,773 (129 GB), in 1,792 rounds |
| Allocations refused | 10.8 million |
| Flips a second, whole run | 6.7 |

What follows from them:

1. **The marks cannot be met.** Eviction starts at 85 % of the budget and wants 75 %: 12,400 and
   11,000 MiB here. What it may not evict (mirror, slots, GPU-written images, driver) was about
   10,500 MiB, so the target left textures about 500 MiB, while a frame used several times that.
   Every round therefore took all that was older than the age limit, which was little: of the 37
   rounds in the log the median wanted 1,583 MiB and freed 25. The marks keep 15-25 % of the
   card free of use and still give no room when it is needed.
2. **The age limit counts flips.** 120 flips are 4 s at 30 a second and 18 s at 6.7. The slower the
   game runs, the less may go.
3. **Freed room was not used.** Images were refused with gigabytes free in the slabs (fixed:
   27f2ebd5, not yet run).
4. **Nothing follows the title's own streaming.** An unmap or a file read over a texture only marks
   it dirty (`track::remapped`, `host_write`). The image stays until it is old, though its contents
   are dead.
5. **GPU-written images only grow in number.** They are the one part with no way out.
6. **A refusal shows.** The draw is left out, and the world is black.

## 2. Kinds of image, and what may happen to each

| Kind | Source of truth | May be dropped |
|---|---|---|
| Uploaded texture, guest bytes mapped | guest memory | any time; made again at its next use |
| Uploaded texture, guest bytes unmapped | none: no use can be right | at once |
| Uploaded texture, guest bytes rewritten whole since | guest memory, the image is stale | before others, once unused for a second |
| Uploaded texture, marked or rewritten in part | guest memory, the image mostly good | as any other: 69 % of GTA's 961,160 re-uploads copied nothing |
| Texture with blocks the GPU wrote (`gpu_parts`) | partly the image | as a GPU-written one |
| GPU-written, memory since written as another image (`superseded`) | gone on the console too | any time (today's rule) |
| GPU-written, guest memory overwritten whole (`overwritten`) | guest memory | any time |
| GPU-written, else | the image alone | only after its bytes are kept (step 5) |

**An unmap says nothing about a GPU-written image.** Titles unmap direct memory and map the same
physical pages again with their contents. Taking such images for dead broke every level of Demon's
Souls (2026-10-19), and dropping those unused for 600 flips lost a level's architecture. Both rules
stay: such an image goes only superseded, overwritten, or copied out.

## 3. The design

### 3.1 A budget with absolute headroom
`room` = what a new image can have now: the heap's budget less its use, plus free ranges in image
slabs that hold an image of the size most bytes lately came in. Half of all free ranges count
however small they are: past that, more dropped textures add holes and no room. Eviction aims at a headroom in bytes, not at
a share of the card:

- headroom = what was allocated for images in the busiest second of the last ten, times the time a
  dropped image needs to come free (batches in flight, about 3 flips, at least 250 ms), doubled;
  never under 256 MiB, never over 1 GiB (an eighth of the budget on small cards);
- on the 16 GB card above that is 0.25-1 GiB instead of 2.2-3.6 GiB: textures get the difference;
- system memory has its own figure by the same rule: an image placed there never counts as room in
  video memory, nor the other way round.

Room past that goes unused on purpose: it is where a burst (a turn of the camera, a cut) lands.

A second figure stands beside it: what the driver itself has **left**, at least 256 MiB. The mirror's
blocks, batch slots and images over an eighth of a slab cannot use a hole in one, and half of the
holes counting as room would hide a full card from them. When it is short (at most once a second):
the memory kept of freed images and the spare slab go back, then textures with memory of their own,
then all of the least used slab whose images may all go; that slab takes no more images meanwhile.

### 3.2 A little every flip
At each flip, off the thread that records: if `room` is under the headroom, drop the difference, at
most 64 MiB or 256 images a flip. Under half of it, 256 MiB. The order:

1. textures whose guest bytes are unmapped;
2. textures whose guest bytes were rewritten whole, unused for a second;
3. superseded and overwritten GPU-written images;
4. the rest, longest unused first, by time and not by flips; never what the last 2 flips used.

No age limit stands between 4 and the headroom: if only textures used half a second ago are left,
they go. That costs an upload. The refusal it avoids costs the picture.

To find them without walking 10,000 images a flip, candidates are gathered under the cache's lock
four times a second (one walk, about 1 ms, to be measured) into a list that the flips use up.
A candidate used since it was listed is skipped.

### 3.3 Following the title
`track::remapped` with `REMAP_DECOMMIT` and `host_write` already visit the regions over a range. An
image learns of it through its region's mark. The gathering walk reads these marks (`track::fate`:
kept, rewritten whole, unmapped whole) and puts the image in class 1 or 2. The unmap itself takes no
image lock: it runs inside the memory manager's, and images query mappings under theirs.

An unmapped range that is mapped again before the walk (the common case in a pool) is class 2.
A texture unmapped in part stays in class 4: partly resident textures are drawn.

### 3.4 Never refuse
`create_in`, when the allocator says no, in the same call:

1. frees what is already dropped and no longer named by a batch (`reap_dead_images`, at most
   32 MiB here, the reaper woken for the rest);
2. drops the longest unused until the size is covered, for the next ones (these cannot come free in
   this call: the batch being recorded may still name them, and waiting for it here never ends);
3. takes system memory, whatever `system_spare` keeps back for comfort, down to what `floor_holds`
   asks of both heaps (a full one lost the device of PR #1's tester); it moves to video memory later (`promote`);
4. makes a stand-in: the same image without its top levels, as many left out as it
   takes to fit 64 KiB a layer, from 64-128 MiB of video memory set aside at the start. Blurred for
   a moment, not black; whole again at the first flip with room. `TOP_OUT` already clamps sampling
   to the levels an image has, but `create_top_out` asks for memory of its own, refuses the mip
   tail alone and waits for its sparse bind with the cache locked: all three must change, the binds
   of a flip in one call. A texture read by texel loads has no stand-in: its draw is left out and
   counted.

Only render and storage targets have no stand-in. For them the headroom keeps a reserve that
textures may not take: the size of the largest target made in the last minute, at most 256 MiB.

### 3.5 GPU-written images
Copy-out of cold ones as `memory-16gb.md` section 4 describes: bytes kept exactly in system memory,
back at the next use. It is the only step that can lose a picture, so it is the last, behind a
switch, with that section's checks. Upper bound of the gain in GTA: 0.7 GiB median, 2 GiB at most.

### 3.6 Slabs
Holes are used again, so a level amount of textures needs no compaction. But the mirror and large
images cannot use a hole in a slab. When `room` is short for those and slabs hold over an eighth
idle, step 4 of the order takes the textures of the emptiest slab first, so that it goes back whole.
A slab with a GPU-written image in it cannot: those get slabs of their own.

### 3.7 The mirror and imports
Not textures, but the larger share. The mirror has its own residency by chunk; imports age out by
`48d218ba` and go when the title releases memory. This design only fixes who yields to whom:
textures yield to the mirror (a missing page reads as zeros, a missing texture is uploaded again),
and the mirror's cold chunks yield before a texture used in the last second does.

## 4. Measurement

One line a second in the log, `residency:` with: time, flips, bytes resident by kind (textures,
GPU-written, mirror, slots), textures used within 2, 10 and 30 flips and 1 and 5 s (they decide
whether streaming alone is enough: about 3-4 GB are left for textures above), room in slabs, headroom wanted and had, dropped by class, made again
within 10 s of being dropped (the churn that counts against this), uploads and their MiB, refusals,
stand-ins, images in system memory. Hitches come from the log's
own `hitch:` lines. A script plots a run and gives the verdict:

- **level**: resident bytes of minutes 10 to 30 grow under 2 %;
- **room**: headroom had never zero, no refusal, no image left out of a draw;
- **cheap**: made again within 10 s under 10 % of what is dropped; hitches and fps no worse than
  the same route with the old marks.

Runs: GTA from the boat save (test home gta6-boat), 30 minutes of driving and flying on the rig by
the gta session; three Galactic Racer races in a row and Demon's Souls on the evo, also at the
simulated 8 GB card. The old marks stay behind `tune residency 0` for the comparison.

## 5. Steps

| Step | What | Alone worth |
|---|---|---|
| 1 | The `residency:` line and the plot | the numbers to judge the rest by |
| 2 | Headroom in bytes, a little each flip, order by class (3.1-3.3) | room at all times, textures of the dead memory gone |
| 3 | Reap, then system memory down to its floor in the same call; the drop for the next ones by `make_room` (3.4, 1-3) | no refusal while anything can go |
| 4 | Stand-ins and the targets' reserve (3.4, 4) | no black even then |
| 5 | Copy-out of cold GPU-written images (3.5), slabs of their own (3.6) | 0.7-2 GiB in GTA |

State (2026-12-19, branch `mem-residency`): steps 1-4 written, and of step 5 the slabs of their own
(textures apart from what the GPU writes, `slab::Textures`). Stand-ins: reserve of a 128th of the card
(64-128 MiB), at most 64 a flip, made whole by `stream` while room past the headroom covers them;
their sparse binds are still waited for one by one (the mirror's are too): judged by the hitch lines
`sparse bind of a stand-in` before batching them. Copy-out (3.5) not begun: it waits for the
measurements of steps 1-4.

Measured (2026-12-19, evo, simulated cards, DeS 300 s and Galactic Racer 240 s; mem-session/LOG.md):

- **DeS at 8 GB:** the textures it holds (~3 GB) are nearly all in use. Dropping the longest unused
  at 3 flips brought 89 % back within 10 s. Keeping them longer when they come back (`keep_flips`,
  in 2 s cohorts of the age rule's own drops, each return put to its drop's cohort: Codex C32)
  takes the keep to its most (~10 s) and holds it there. Yet over half still come back: DeS' set
  does not fit with the headroom whatever the age. So once kept about as long as may be and still
  churning, textures merely unused are kept for 60 s and new ones go to system memory, as with the
  switch off (`churning`). The picture is whole at 8 and 6 GB in every run, with the switch on or off.
- **Galactic Racer at 8 GB:** broken with the switch on and off (black race). Textures are 0.4 GB of
  7.3. GPU-written images are 3.4 GB (135 distinct 3840x2160 targets) and the mirror 2.8 GB.
  Streaming textures cannot make that room, and churns trying (31-38 % back). GPU-written bytes
  unused 5 s: median 0.64 GB, p90 0.88, at most 2.3 GB, all outside block views. This is the case
  for copy-out (3.5) or a smaller mirror on small cards (3.7). Measured by the mirror's own stamps,
  the mirror is hot: of its 3.1 GB, 0.12 GB unused 5 s (median; p90 0.6). Copy-out is the lever,
  0.8 GB typical, and may still fall short of what the 4K targets need.
- Galactic Racer at 8 GB with the 8 GB c8 cap on system memory for the GPU, the simpler copy-out
  (`DS_GPU_IMAGE_DEMOTE=1`: idle GPU-written images made again in system memory by an image copy,
  still the cache's) moved 415 MiB and did not help: both pools were full. Video memory: image
  slabs 3.2 GB, the mirror 2.9 GB, the rest small; system memory for the GPU: guest memory
  imports 4.4 GB, system memory for want of video memory 0.4 GB. The title needs more than the
  two together hold, so moving between them trades one refusal for another, and about 256 MiB of
  what moved was drawn again within 2 flips. Residency cannot make this case whole; what could is
  less held in all, and that is not duplication: counted page by page, none of the mirror's
  bytes lie over guest memory an import maps (0 MiB in Galactic Racer and Demon's Souls at 8 GB);
  the two hold different memory, as designed. The switch stays, off, for a card whose system side has room.
- Galactic Racer at the PR #1 tester's limits (11.8 GB video memory, 15.9 GB for the GPU from
  system memory): whole with residency off and on. On: least room 212 MiB against 0, hitches 108
  against 238, frame rate within a run's noise (21.5 against 23.4). Every drop was of a GPU-written
  class (superseded 2,700, rewritten 806, unmapped 60), none of an unused texture: what made the
  room was the GPU-written classes, and the images they freed room for stayed in video memory
  (GPU-written there 10.7 GB median against 4.8 GB off, the rest of it in system memory).
- **Lessons for the rules:** (1) a rule that drops textures must stop when what is short is not
  textures, or when what goes comes back; (2) a churn signal must compare a drop with its own
  return, never with another window's; (3) the verdict's 'cheap' (under 10 % back) is not reachable
  for a title whose set is larger than the card less the headroom. There the goal is 'no worse than
  the switch off'.

Each step is one commit with its own switch, run on its own before it becomes the default.

## 6. Risks

- **Thrash**: if a frame needs more textures than fit, LRU drops what the next frame uses. Seen as
  "made again within 10 s" near 100 %. Then, and only then, step 4's stand-ins serve by plan: the
  largest textures lose their top level until the frame fits (`TOP_OUT` does this on small cards).
- **The lock**: the walk and the drops hold the image cache's lock, which recording threads wait
  for. Drops are split to at most 256 a time; the line reports the longest hold.
- **Evicting for the mirror's sake** can loop if the mirror takes all that is freed: its own budget
  bounds it (2.75-3.9 GiB in the run above).
