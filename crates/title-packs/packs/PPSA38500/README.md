# PPSA38500: scratch memory and interval-picture diagnostics

This pack supplies two defaults when the caller has not set them. It does not contain the
complete set of workarounds used in development runs or establish that an unconfigured start
reaches play. It changes no executable code, shader admission, image format or ray setting.

`DS_SLOT_VRAM_MIB=1536` limits the combined optional shadow and batch-start copy segments.
The recorded runs behind `gpu/exec.rs::slot_vram_cap` held 4.5–7.3 GiB in these buffers,
with total video-memory demand of 16.8–18.7 GB against a 16.3 GB budget and repeated failed
allocations and texture uploads. Above the cap, the runtime uses its existing imported-memory
fallback. The cap does not reserve 1536 MiB or cap all video memory. Concurrent growth checks
do not make it a strict allocation ceiling. There is no new isolated speed measurement for
this pack, and the best cap depends on the card and workload; it is not a global default.

`DS_CHANNEL_CHECK=0` disables the automatic colour-channel-collapse heuristic on interval
pictures. The dusk scene's weak blue channel triggered a false alarm and an eight-second
NaN census, as documented in `gpu/images.rs::picture_channel_check`. Rendering and explicit
NaN diagnostic requests remain available. With interval pictures off, this setting is dormant.

These values were present together in successful development runs. They have not been
individually removed and compared on the current program. The pack's selection and isolation
are tested; its runtime behaviour on Windows and macOS has not been measured. Existing
environment values override both defaults, including `DS_SLOT_VRAM_MIB=0` (no explicit cap)
and `DS_CHANNEL_CHECK=1` (restore the automatic diagnostic).

The other development switches remain explicit pending separate evidence: pipeline suspect
handling, picked-buffer writes, null-image substitution, reservation relocation, the title's
watchdog and slot patch, early memory reservation, direct-memory import policy, speculative
recording and worker counts. In particular, this pack does not silently admit programs that
drop stores or patch a missing streamed item's executable path.
