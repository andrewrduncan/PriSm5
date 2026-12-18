# The setup app (Windows, Linux, macOS)

[Back to the main page](../README.md)

One downloadable setup app per system, built from one Rust codebase, replaces today's
Windows-only Win32 launcher (`crates/launcher`; its Linux entry is a stub and Macs have only
scripts). Players download it from the project's GitHub Releases. With it a player chooses
their own copy of the game and has it checked, picks settings that suit their computer,
prepares the game's shaders ahead, manages saves and their backups, starts in safe mode,
resets settings, opens the logs, updates and plays.

Nothing is compiled on the player's machine. The game's files (the player's own dump) are
only read at run time from the folder the player chooses. They are never part of a build,
a package or a download.

## Screens and flow

A window with the pages on the left and a bar along the bottom (Play, Open logs, a status
line). The pages are the Win32 launcher's pages, kept so that players and docs carry over:

1. **Game** (the first page, marked "to do" until a game passes its check). The player types
   or picks a folder (**Folder...**), a `.zar` archive or a debug `.pkg` package (**.zar or
   .pkg file...**; retail packages and patch images are refused with the reason). It is checked on
   a thread of its own (the check reads the executable): title PPSA01341 or PPSA01342,
   version 01.007.000, the decrypted `eboot.bin` and the two libraries, the data folders.
   The result is the runtime's own wording (`dsconfig::game::Problem`): green when it is
   ready, amber when it runs with a warning (another release, an untested executable), red
   with what is missing. A game that passes is kept in `game.txt` (`Paths::set_game`).
   Two boxes then ask what the player owns: the game (Play and Install wait for it) and, if
   they have it, its add-on content. Both are off until ticked, and kept by game in `owned.txt`
   (`dsconfig::owned`).
   A folder or package that was checked offers **Convert to .zar...** (`dsconfig::convert`): a
   save dialog (beside the game, named after it, by default), then the conversion on a thread
   with its progress and **Stop**. The archive is written as `<name>.zar.partial`, every file is
   compared byte for byte with the original, and only then is it renamed. The original is kept;
   **Use the .zar** checks the new archive and keeps it as the game.
   `prism5-setup --convert <folder or .pkg> [--out <file.zar>] [--threads N]` does the same
   without the window (exit 0 done, 12 stopped by Ctrl+C, 1 failed). `prism5-setup --check
   <folder, .zar or .pkg>` checks a game without the window.
   Below that, **This computer** / **This Mac**: processor, memory and advice for this
   system (Windows: memory and page file; Linux: the open-files limit; Mac: Apple silicon,
   Rosetta 2, the game's ~22 GB of memory). Windows also has the **safe mode for one start**
   box (the Unix runtime has no safe mode yet).
2. **Settings.** The files the game reads (`dsconfig::paths`: `pcsettings.txt`,
   `display.txt`, `controls.txt`). Next: the Display choices for the next start, choices
   suggested for this computer (resolution and render scale from the display and the
   card's memory; on a Mac the Metal backend's own choices), and **Reset settings**.
3. **Shaders.** **Prepare shaders** runs the game's own preparation in the background
   (`setup_core::shaders`), the same for every game: it compiles every shader the game's
   translation store knows (the shader files' compute programs, the specs and recipes earlier
   sessions learned; already prepared ones are skipped). Linux and macOS run `prism5
   --prepare-shaders <threads> --prepare-seconds 14400 --prepare-root <cache>/prepare/<title id>`
   (macOS fills the Metal store's binary archives, Linux the Vulkan pipeline store); Windows runs
   `prism5.exe --precompile-all <threads> --progress <shaders>/setup-prepare.progress`. A progress
   bar with the counts, the stage and the time left (from the last minute's rate); **Stop** pauses
   (SIGTERM, or the stop file on Windows) and **Resume preparing** goes on (finished tour stages
   are kept; the store skips what it holds). Compiler threads default to the CPU count less two.
   **Extra: the level tour** (`--prepare-tour`: an isolated new game and the level walk) is offered
   only when the game's profile has one (`Profile::prepare_tour`; Linux and macOS for now; the
   Win32 launcher keeps Windows' tour). **Prepare automatically after an update** (off by
   default) starts it when the app opens and the game's program changed since the last completed
   preparation. The result (prepared, skipped, failed, from the runtime's `prepared.txt`) and the
   last run's time are shown. Choices and the last run are kept in `setup.txt` in the settings
   folder. Play waits while it runs. `prism5-setup --prepare [--threads N] [--tour]` does the same
   without the window.
4. **Saves.** The save folder, the backups the game makes, restore, import of saves made
   elsewhere, the PS5 Saves folder (`dsconfig::saves` already holds the import logic).
5. The bar: **Play** (enabled once the game passed its check and the game's program is
   beside the app), **Open logs** (the newest session's folder selected in the file
   manager). When the game stops with an error, its log's last error lines are shown.
   Next: **Update** beside Play (below).

Today the Game page, Install, Settings, Shaders, Saves, Play and Open logs work. **Settings** (`setup_core::settings`) sets the game's defaults for the
next start, written to `pcsettings.txt` and `display.txt` as soon as a choice changes (the
runtime's keys: `Setting_PC_WindowMode`, `RenderScale`, `AntiAliasing`, `UpscaleMode`,
`FrameRateLimit`; display.txt's `resolution` and `refresh`): window mode, output resolution
(Windows' exclusive fullscreen lists the monitor's modes; elsewhere the display's own),
the upscaler per system (Windows DLSS, FSR, XeSS; macOS MetalFX; Linux none yet) or the game's
anti-aliasing, the render resolution (Render Scale, or the upscaler's mode, each with the size
it gives on this display), the frame rate cap (30, 60, Uncapped, Automatic: 60 where the computer
holds it, else 30), suggestions for this computer
with **Use suggested**, and **Reset settings** (the files set aside as `.bak`, as the
launcher's). The settings are global, one set for every game. While the game runs the page
waits; it reads the files again when the game ends. **Saves** (`setup_core::saves`, the
Win32 launcher's Saves page calls it too) lists the save folder in use and its saves by game, changes where the saves are kept (any folder: `<folder>/saves`, the backups beside it; the saves are copied there when it has none; `save-location.txt`, read by the game at its next start, ahead of the PC tab's Save Folder),
the backups with why each was made, restores one (the save as it is kept as a backup first),
imports saves made elsewhere for the checked game (`dsconfig::saves::import`), and opens the
save, backups and PS5 Saves folders; restore and import wait while the game runs.

## Install

Two main actions: **Play** starts the game from the player's dump where it is; **Install**
(the bar's Install... and its page) makes the checked game an app of the system
(`setup_core::install`), at a place recommended per system, per user and without
administrator rights, which the player can change (another folder, an external disk or drive):

| System | Recommended place | What it makes |
| --- | --- | --- |
| macOS | `~/Applications/<Game name>.app` | A bundle: `Contents/Info.plist` (`LSEnvironment` `ROSETTA_ADVERTISE_AVX=1`), `Contents/MacOS/launch` (a script that starts the bundled `prism5 --app ../Resources/game.zar`), `Contents/MacOS/prism5`, `Contents/Resources/game.zar` (or the folder `game`) and `icon.icns` from the game's `sce_sys/icon0.png`. Everything is inside, so dragging the app to the Trash removes it. |
| Linux | `~/.local/share/PriSm5/Games/<TITLE ID>/` | The game, `prism5`, its `lib/` and `icon.png`; `~/.local/share/applications/prism5-<titleid>.desktop` and `~/.local/share/icons/hicolor/<size>/apps/prism5-<titleid>.png`, so the desktop's app menu lists it (Steam Deck, Bazzite: Steam can add it as a non-Steam game). |
| Windows | `%LOCALAPPDATA%\Programs\PriSm5\<Game name>\` | The game, `prism5.exe`, its `upscalers\`, `icon.ico` (the icon at 256x256); a Start menu shortcut `PriSm5\<Game name>.lnk` (made through PowerShell's `WScript.Shell`). |

The game goes in as **Compact** (a `.zar` archive, about two thirds of the folder; the
default) or a **Folder copy**; a game chosen as a `.zar` is copied as it is, and one chosen as
a `.pkg` always goes in Compact, its files written into the install's `.zar`. The page shows the
room needed and the free space there, and refuses when it does not fit (1 GB kept free). The
install is made in `.<name>.installing` beside the target with progress and Cancel, moved into
place when complete, checked with the game's check, then its menu entry is made; a cancel or a
failure removes all of it. The dump is only read. The install bundles its own copy of the game's
program (a later PriSm5 reaches it by installing again). Each install is recorded in the settings
folder's `installed/<TITLE ID>.txt`; the Game page then shows the installed copy (where, size)
with Play, Show in Finder/Explorer/Files and Uninstall (after a confirmation: the install and its
menu entry, never saves). Settings and saves stay in PriSm5's shared folders. Names: the profile's,
else param.json's title, else the title id, made safe for file names.

## Code: a new app, the launcher's logic shared

- `crates/setup` (`prism5-setup`): the egui app (eframe 0.38 with wgpu: Metal on macOS,
  DX12 or Vulkan on Windows, Vulkan or OpenGL on Linux; the systems' own file pickers through
  rfd, on Linux the XDG desktop portal, so no GTK). Only user-interface code.
- `crates/setup-core` (`setup_core`): the launcher's logic without any user interface, for
  all three systems: the game check and its words (`game`), this computer and the advice
  about it (`pc`), the logs (`logs`), the game's start per system (`launch`), the file
  manager (`open`), PNG files of a window (`png`). Both the setup app and the Win32 launcher
  call it.
- `crates/dsconfig` stays what the game shares with both (paths, the game folder's checks,
  saves, game archives: `.zar` archives and `.pkg` packages through `zar::Archive`, the
  conversion into a `.zar` in `convert`). Changes there are small separate commits that keep
  `prism5` building. `crates/ps5pkg` reads packages in place.

**Why a new crate rather than porting the launcher in place.** The launcher is ~7,000 lines
written against Win32 (control ids, `HWND`s, message boxes and timers run through every page)
and it is what Windows players use today. Rewriting it in place would leave Windows without a
working launcher until every page is redone. Instead, page by page, its OS-neutral logic moves
into `setup-core`, where the Win32 launcher keeps using it while the egui page is built on top.
Nothing is written twice. The first move (this step) took the game check's words, the memory
advice, the memory and thread counts, the logs' newest session and last errors, the short
path text and the PNG writer out of the launcher. When the setup app has every page, it takes
over the name `prism5-launcher` (the updater's package file list and the docs then hold),
and `crates/launcher` is removed.

**Order of work.** Shaders next: `shaders.rs` (2,160 lines) splits into the preparation's
state, steps and progress reading (to `setup-core`: files, `prepared.txt`/`played.txt`,
the steps' command lines per system: Windows `--prepare-play`, Unix `--prepare-shaders`)
and its page. Then Saves (`saves.rs`), Settings (`display.rs`; DLSS only on Windows), updates
(`update.rs`: the release check, the Ed25519 signature check and the journalled file swap are
OS-neutral; the GitHub request moves from WinHTTP to a Rust HTTPS client; per system the
package's file list and the swap: a zip on Windows, the `.app` on macOS, the folder on
Linux), uninstall and the cache folder move. The Vulkan card query (`sys::gpu`, ash) moves to
`setup-core` for Windows and Linux.

## Files and folders

The app uses `dsconfig::paths` as the game does, so both read the same files: installed
layout `%APPDATA%\PriSm5` and `%LOCALAPPDATA%\PriSm5` on Windows, `$XDG_DATA_HOME` and
`$XDG_CACHE_HOME` (`~/.local/share/PriSm5`, `~/.cache/PriSm5`) on Linux and today on
macOS too; `portable.txt` or `DSPORT_HOME` as before. (macOS conventions would be
`~/Library/Application Support/PriSm5` and `~/Library/Caches/PriSm5`; moving there is
a `dsconfig` change for the game and the app together, with a move of existing files.)

The game's start (`setup_core::launch`): Windows runs `prism5.exe` beside the app, which
reads `game.txt`; Linux and macOS run `prism5 --app <the checked folder or archive>`, the
open-files limit raised to its hard limit first; on macOS with `ROSETTA_ADVERTISE_AVX=1`, so that
Rosetta 2 reports the AVX and AVX2 it translates (without it the game's CPU check stops it).

## Packages

| System | Package | Contents |
| --- | --- | --- |
| Windows | `PriSm5-<version>.zip` (`scripts/package.ps1`, as today) | `prism5.exe`, `prism5-launcher.exe`, `README.txt`, `upscalers\` |
| macOS | `PriSm5-<version>-macos.dmg` (`scripts/package-unix.sh macos`) | `PriSm5.app`: `Contents/MacOS/prism5-setup` (arm64), `Contents/MacOS/prism5` (x86_64, Metal backend, runs under Rosetta 2), `Contents/Resources/` README, LICENSE, notices |
| Linux | `PriSm5-<version>-linux-x86_64.tar.gz` (`scripts/package-unix.sh linux`) | `prism5-setup`, `prism5`, `lib/libSDL3.so.0` (found by the game's `$ORIGIN/lib` rpath), README, LICENSE, notices |

- Both scripts take only an allowlist of files and refuse a program that names the build
  machine's folders (Rust paths remapped, C paths mapped with `-ffile-prefix-map`, debug
  information moved out: dSYM bundles on macOS, `.debug` files on Linux, kept in
  `dist/symbols/` and never packaged).
- Windows ships the setup app beside the package as a preview
  (`prism5-setup-<version>-windows-preview.exe`) until it replaces the launcher; then
  it goes into the zip under the launcher's name.
- Linux: a tarball first (it runs from any folder, as the Windows zip does). An AppImage can
  follow: the same files plus an AppRun, a `.desktop` file and an icon; it adds desktop
  integration, not portability (the game still needs the player's Vulkan driver).
  Built on Ubuntu 22.04 (glibc 2.35) so it runs on most current distributions; SDL3 is
  built from the same source the macOS game links statically (the `sdl3-src` crate) and loads
  X11, Wayland, PipeWire, PulseAudio and ALSA at run time.
- macOS: a release is signed with the Developer ID identity (hardened runtime; the game's
  entitlements in `scripts/macos/prism5.entitlements`), notarized and stapled, so Gatekeeper
  opens it without asking (docs/setup-app-runner.md, "Signing"). Development packages are
  signed ad hoc: Gatekeeper asks players to allow them in System Settings > Privacy & Security.
  `LSMinimumSystemVersion` is 13.0 for now: the Metal backend's real minimum is to be
  confirmed.
- Third-party notices: `scripts/notices.py --target <triple> --programs setup,prism5` (the
  Windows file stays as before). The egui stack brings about 50 crates that ship no license
  file of their own (accesskit, egui, objc2, the ICU crates under Unicode-3.0, ...).
  Development packages list them (`--lenient`); a tagged release fails until their license
  texts are added to `third_party/licenses` and named in the script, the way iced-x86's is.
  The fonts egui compiles in come with their licenses (Ubuntu Font Licence, Hack's license,
  SIL OFL 1.1, MIT).

## CI

Two workflows in `.github/workflows`:

- **`ci.yml`** on every push and pull request, on GitHub's runners only (Windows, Ubuntu
  22.04, macOS): builds the setup app and `setup-core` (and on Windows the Win32 launcher),
  runs the `setup-core` and `dsconfig` tests, and runs the app without a window
  (`--version`, `--check` on an empty folder).
- **`release.yml`** on a push of a `v*` tag, a push to `main`, and by hand: the Windows package
  (`package.ps1 -NoUpscalers`, unsigned) and the setup app preview, the Linux package, and the
  macOS package on the self-hosted Mac mini. Development runs leave the packages as the run's
  artifacts. A tag builds the player profile (`dist`) with complete notices and makes a
  **draft** release with the three packages and `SHA256SUMS.txt`; a person signs the Windows
  zip for updates (`docs/UPDATES.md`; the key never goes to CI), checks the packages and
  publishes it. Instead of pushing the tag, a release can be started by hand: Actions >
  Release packages > Run workflow, with **tag** `v<version>` (it must match the workspace
  version in `Cargo.toml` at that commit; bump it first) and **ref**, the commit, branch or tag
  to build (default `main`). The run makes the tag on that commit only after all three packages
  built, then the same draft release. An empty tag gives development packages.

**The self-hosted Mac and a public repository.** Anyone can open a pull request on a public
repository, and a workflow that runs it on a self-hosted runner runs their code on that
machine. So:

- `release.yml` has no `pull_request` or `pull_request_target` trigger at all, and its macOS
  job checks again that the event is not a pull request and that the repository is
  `andrewrduncan/PriSm5` (a fork's copy of the workflow cannot reach the runner either:
  a runner belongs to this repository only).
- `ci.yml`, which does run pull requests, uses only GitHub's runners.
- On `main` the Mac builds only when the repository variable `MAC_BUILD_ON_MAIN` is `true`
  (the Mac mini is also a development machine); tags and runs by hand always build it. The
  job uses at most 6 parallel compiles and removes its build output afterwards.
- Checkouts do not keep the token (`persist-credentials: false`); jobs have read-only
  permissions except the draft release's `contents: write`. No secrets are used.
- In the repository's Settings > Actions > General, keep **Fork pull request workflows from
  outside collaborators** on "Require approval for all outside collaborators": a fork's pull
  request then runs `ci.yml` only after a maintainer approves it. Approve only after reading
  what it changes, workflows included.
- The runner's own setup: [Registering the Mac mini runner](setup-app-runner.md).

## Checks

- `prism5-setup --check <folder>`: the game check without the window (exit 0 when it passes).
- `prism5-setup --shot <file.png>`: writes the app's own window after the first check, then
  closes (layout checks; never a screenshot of the desktop). `--page <game|settings|shaders|saves>`
  shows that page first.
- `DSPORT_HOME=<folder>`: a portable layout in that folder, so that a test does not touch the
  player's own settings.
- `DS_SIM_MEMORY_GB` and `DS_SIM_THREADS` stand in for a smaller computer (as for the game).
