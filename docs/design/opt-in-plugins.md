# Opt-in plugins: render shortcuts for one game, off by default

Status: design draft (2026-12-19), nothing built. Follows the user's policy of 2026-12-19 16:32Z.
Paths are relative to `crates/runtime/src/`.

## 1. The rule

PriSm5 behaves like a PS5. A fix or a speed-up is generic first: it must help every title that does
the same thing, and it must not know which title is running. Only when a generic route has been
tried and has a written reason why it cannot work may a shortcut become a **plugin**:

- built for one render style or one game;
- off by default, never global, never switched on by a title check in core code;
- enabled per game, only for a title ID and version it has been proven on (measured gain and a
  picture check).

A plugin is a render shortcut taken from a known assumption about the game ("this pass's result is
never read", "this kernel is a fill", "the scene size comes from this one function"). It never
brings in content of its own (no textures, models, shaders or text the game does not have). Most
plugins work in PriSm5's own front end and translator; a few can only act by changing one known
function of the game (a **title patch**, section 6): those say so in their manifest and are held to
the stricter rules there.

## 2. What a plugin may and may not do

| May | May not |
|---|---|
| Skip, replace or reorder work the GPU front end records when its assumption holds (skip a dispatch, treat a recognised kernel as a buffer fill, reuse a preparation) | Change the game's code other than as a declared title patch (one known function, original bytes checked first, another version left alone: section 6) |
| Choose a translation variant for named programs (by code hash) | Add content: textures, meshes, shaders written by hand, strings |
| Set existing switches (`tune`, `DS_*`) to values other than their defaults for that game | Turn on for a title or version it was not proven on |
| Log what it did, per frame, and count it in the status lines | Run silently: every application is counted |
| Fall back to the generic path when its assumption check fails | Assume without checking: each plugin checks its assumption where it can (code hash, instruction sequence, sizes) and leaves the work alone otherwise |

## 3. Manifest

One file per plugin, kept in the repo beside its code, read at start:

```toml
name = "gta6-render-size"
kind = "render shortcut"          # or "switch preset" or "title patch" (section 6)
summary = "renders the 3D scene at a chosen size instead of 2/3 of the 3840x2160 output"
assumes = [
  "eboot+0x62eadc0 is the only writer of the two scene scales (no other writer found)",
]
why_not_generic = "the title derives its render size from a fixed output; no PS5 setting or display mode changes it"
switches = ["DS_GTA_RENDER_SIZE"]   # what the plugin sets or reads
hooks = ["title patch: eboot+0x62eadc0"]  # from section 4; a title patch names the function

[[proven]]                          # one entry per title and version
title = "PPSA38500"
version = "01.002.001"
gain = "<median and 1% low, on against off, warm, rig shape.sh run ids>"
picture = "<shot pair or replay digest: what differs, and that it is only the size>"
date = "2026-12-19"
```

A plugin with no `[[proven]]` entry for the running title and version cannot be enabled. The
`why_not_generic` field is required: it is the record that the generic route was tried.

## 4. Where a plugin hooks: switch points we already have

A plugin adds no new hook mechanism at first. It uses the points below, all of which exist today:

| Hook | Today | What a plugin does there |
|---|---|---|
| Recorder and translator switches | the `tune` table (`gpu/mod.rs`, `ALL`; live through the control file) and `DS_*` environment switches | sets values for its game (a "switch preset") |
| Translation by program | `Spec` and its hash (`gpu/shaders.rs`), `Spec::tr_set` (gta-speed), `DS_TR_PICK` (programs by address) | picks a translation variant for named code hashes |
| Translation store key | `gpu/trcache.rs`: `<translator hash>/<plan key>-<spec hash>.tr`; off while a translator switch is set from the environment (`TRANSLATOR_ENV`) | everything a plugin changes in a translation must be in the spec hash, so a plugin's translations and the plain ones never share a store entry |
| Dispatches and draws by program | `DS_SKIP_CS`, `DS_SKIP_HASH` (ceiling branches), kernel recognition by instruction sequence (`gpu/verify.rs`, ceil-wolverine's fill kernels) | skips or replaces work of named programs |
| Stage preparation | `DS_PREP_REPEAT`, the lean preparation switches | reuse rules that hold for one engine |
| Reads of the game's state | `camhook`, `jitter`, `dispmode` (read the game's memory at known addresses) | reads only |
| Title patches | code patches applied at load with original-byte checks (`titlefix.rs`, `gtasize.rs`, `gtaslots.rs`, `gtawatch.rs`; applied from `platform/unix/loader_hooks.rs` on Linux) | changes one known function; declared in the manifest |

Rule for the hooks: if a second game needs the same hook, the hook becomes generic code and the
plugin keeps only its preset. A hook that exists for one plugin is a sign that the trick is not yet
understood well enough to be generic.

## 5. Per-game opt-in

- The setup app and the game window's settings get a **Plugins** list per game. It shows only
  plugins with a `[[proven]]` entry for that title and version, each with its summary, gain and
  assumption, all unticked.
- Settings are global today (`setup-core/src/settings.rs`: "Both files are global today"). Plugins
  need the per-game file first: `<game dir>/prism5-game.txt` (or a section keyed by title ID),
  holding `Plugin_<name> = 1`. The runtime reads it at start, checks title and version against the
  manifest, logs each plugin enabled or refused, and sets that plugin's switches.
- An environment override (`DS_PLUGINS=name,name` / `DS_PLUGINS=0`) is kept for test runs. It
  obeys the same title and version check.
- Every log, frame-time report and bug report names the plugins in force. A capture or replay run
  records them too.
- Measuring a plugin: the A/B is the plugin on against off on the same build, warm (a plugin that
  changes translations needs warm runs of its own), plus the picture check of reviewer 2's R2-12
  (replay digest) once it exists.

## 6. Sorting what we have today

| Item | Where today | Sort | Reason |
|---|---|---|---|
| Recording speed-ups (lean preparation, view and table memos, buffer-delta draws, feed rule, lock cuts) | main, rec-speed, gta-help-vo | **generic** | no assumption about a title; already default-on or measured as switches |
| Translation set `tr_set` (waves, SGPRs, scalar reads, fixed addresses...) | gta-speed | **generic** once each part is picture-checked; `native_masks` stays off until fixed | exact translations, not assumptions; one part broke the picture (notes-gta 15:34Z) |
| `DS_SKIP_HASH`, `DS_SKIP_CS` (leave out named programs) | ceil-swracer, ceil-wolverine | **plugin** (or diagnosis only) | skipping a program is an assumption that its result does not matter |
| `DS_SWR_NO_RT` (Galactic Racer ray tracing off, on by default there) | ceil-swracer | **plugin**, off by default | changes what is drawn; today it is on by default, against the policy |
| `DS_WOLV_NO_RT`, `DS_WOLV_ASYNC` (on for PPSA03671 by title check) | ceil-wolverine | `NO_RT`: **plugin**; `ASYNC`: **generic** if ordered async compute is correct for any title, else plugin | a title check in core code is against the policy |
| `DS_FILL_INLINE`, `DS_FILL_EITHER_ORDER` (fill kernels recognised by instructions) | ceil-wolverine | **generic** | recognition by exact instruction sequence plus a check is a peephole, not an assumption; it helps any title that ships the same kernel |
| `DS_MIRROR_ONCE`, `DS_PREP_REPEAT` | ceil-wolverine | **generic** candidates | engine-agnostic if correct; to be proven so or dropped |
| `DS_GTA_RENDER_SIZE` (`gtasize.rs`) | gta-vo-next | **plugin** (render shortcut by title patch) | replaces the function that stores the scene scales; a render choice the PS5 build fixes at 2/3 |
| `DS_GTA_LOW_HEAP` (`hle/kernel/memory.rs`: reservations of 1 GiB or more with a high hint placed low) | gta-vo-next | **generic** if the PS5 kernel itself places such reservations low (then it is a fidelity fix); else **plugin** (switch preset) | to be settled against the PS5's own address rules |
| `DS_GTA_FEED_WATCHDOG` (`gtawatch.rs`), `DS_GTA_SLOT_FIX` (`gtaslots.rs`) | main (off, env-gated) | **title patch** (diagnosis and stand-in) | they keep a run alive past a hang or crash PriSm5 causes; removed when the cause is fixed |
| `titlefix.rs` (Demon's Souls PPSA01341 01.007.000: about 50 entries, on by default through `game::is_demons_souls()`) | main | split: diagnosis hooks (camera, census, engine map) stay as reads behind switches; render-size and display-mode holds become a **plugin**; title-bug and timing fixes are **title patches** | today they are on by a title check in core code |

**Title patches** change the game's own code. Two kinds: render choices the PS5 build fixes (the
scene size) are plugins like any other; stand-ins for behaviour PriSm5 does not reproduce yet
(timing, a crash on a path we reach wrongly) are temporary, each naming the PriSm5 fault it hides,
and are removed once that is fixed. Both kinds: off unless enabled per game, original bytes
checked, another version left alone and logged.
Whether Demon's Souls keeps its current fixes on by default until they are moved is the user's
decision; this design proposes moving them behind the per-game list with the proven entries filled
in, so that nothing changes for a Demon's Souls player who ticks them.

## 7. Order of work

1. Per-game settings file and the plugin list in the runtime (read, check title and version, log,
   set switches). No plugin code moves yet.
2. Move the switch presets: `DS_GTA_RENDER_SIZE`, `DS_SWR_NO_RT`, `DS_WOLV_NO_RT`. The title checks
   in ceiling branches go away instead of reaching main.
3. Split `titlefix.rs` into diagnosis reads, plugin and title patches, each behind the per-game list.
4. The setup app's Plugins list, with the manifest text.
5. Once a second game needs a hook, make that hook generic (section 4 rule).
