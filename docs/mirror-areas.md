# Optional mirror areas

`DS_MIRROR_AREAS=1` enables up to two additional guest windows on Vulkan. The default is off.
The runtime selects from committed GPU-readable or GPU-writable Direct/Flexible mappings when
real submitted work first needs the mirror, rather than at device or shader-store startup.
Each window is aligned to 1 GiB and spans at most 16 GiB; the total addition is at most 32 GiB.
No title names or fixed heap addresses participate in selection.

The primary window keeps its original offsets. Additional windows append to the flat page table
and rel space, and to the physical mirror after its primary packed or full span. Page entries,
feedback, write marks, zero-known bits and page hashes use the same frozen geometry. An empty
layout emits the original shader path and contributes no additional layout key fields.

`tune mirror_areas 0` and `tune mirror_areas 1` disable and enable the selected windows. The switch
pauses new submissions, retires existing queues, releases held or dirty extra pages, invalidates
placement and preparation state, then publishes the shader-visible active bits before allowing
submissions again. A timeout or failed release leaves the mode unchanged. Enabling after a start
with no selected windows requires a restart; changing the frozen window geometry also requires a
new session. Slot placements covering the selected windows are conservatively retired for
coherence; compare fresh starts with the switch off/on when measuring the original slot policy.
A live off phase uses the conservative fallback after that retirement.

GPU mappings outside the selected windows retain their fallback path. Their sizes and first
observed GPU imports/uses are logged. Once such mappings are used, `mirror-areas.txt` beside the
shader-spec store records a validated candidate layout for the **next** start. Its ranking includes
used late mappings, rather than merely saving the original frozen snapshot. Writes happen on a
background thread through a temporary file and rename. The first start can therefore fall back;
a later start can have the relevant windows before its first mirror use.

Each additional GiB needs 2 MiB of page entries, 16 KiB of region feedback, and 32 MiB of sparse
written-dword map address space **per queue**, plus 96 KiB of page bitmaps per queue. The touched-page
list has a fixed capacity. Sparse physical pages bind on demand. The mirror allocation checks the
actual device sparse-address-space limit including slots, guard space and both queues' maps.
Optional per-page hash tables add 2 MiB per GiB per table.

The synthetic area test runs bound stores/write-back and computed-address loads in both windows,
with wave32/wave64, live on/off transitions, canaries, an unselected gap and used late-map learning.
Run it alone in a fresh process because the session geometry is immutable. Export `mirror_profile`
fixtures with and without `--areas` to check the no-area path byte for byte. Real workload timing
is separate; keep the switch off by default until measured on the intended device.
