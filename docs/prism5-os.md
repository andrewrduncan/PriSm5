# The PriSm5 app

[Back to the main page](../README.md)

PriSm5 is one app on Windows, Linux and macOS (the program `prism5-os`; **PriSm5.app** on a Mac). Earlier builds called it PriSm5 OS. Point it at a folder of games and it shows them as a row of tiles, each with the game's own icon and background picture. From there you play them with a controller or the keyboard, install them as apps of your computer, add them to Steam, prepare their shaders, look after their saves and choose the display settings. When a game ends, PriSm5 comes back.

There are two ways to play, and both use the same game check, the same settings and the same saves:

- **In the PriSm5 app**, like a console: one fullscreen app with all your games (for example as the one Steam shortcut you start in SteamOS's Gaming Mode).
- **As standalone apps**: a game's **Install as an app** makes it an app of its own (a Mac app, a Start menu entry, an app-menu entry on Linux), and **Add to Steam** puts it in your Steam library.

Nothing is compiled on your computer. The games are your own copies, read where they are. They are never part of a package or a download.

## Your games

PriSm5 lists every `.zar` archive, `.pkg` package and game folder in the games folder (one level down). Their titles, icons and backgrounds are read from each game's own `sce_sys` folder, from your copy. Nothing is downloaded. A game that cannot be read is shown greyed out, with the reason. The games you played most recently come first.

A `.pkg` must be a debug ("fake") package of a full game, with its executable and libraries decrypted. Retail packages (encrypted with a key that is not available) and patch or update images are shown greyed out with the reason. Listing a package opens it only while its `sce_sys` files are read (a few hundredths of a second), so a folder of large packages lists quickly and costs no memory once listed.

The first time you start a game, PriSm5 asks whether you own it and whether the copy was made from it. It asks once per game. You can change the answer in the game's options.

One copy of the app runs at a time: starting it again (a second shortcut, a second click) brings the one already open to the front, unless a game is being played over it.

## A game's options

Triangle (or Tab) on a game opens its options. The note at the top shows the result of the game's check: what is missing, if anything.

- **Play**.
- **Install as an app** (or **Installed app**, once it is): see [Install](#install).
- **Add to Steam** / **Remove from Steam**: see [Steam](#steam).
- **Prepare shaders**: compiles the game's shaders ahead, so they don't stutter the first time they are needed. It runs in the background with its progress shown and can be stopped and resumed. The page offers the number of compiler threads, a level tour where the game supports one, and **Prepare automatically after an update**.
- **Saves**: the game's saves and their backups. Restore a backup (after a confirmation), import saves from another folder, and open the saves, backups or PS5 saves folders.
- **Archive** shows whether the copy uses the preferred archive profile. Choose **Optimise** for a folder, package, or older archive.
- **I own this game** and **I own its add-on content**.

### Optimise an archive

The game's options show the archive status. **Optimise** uses the preferred version-2 profile, with GDeflate for full blocks in files of at least 2 MiB, zstd for smaller files and boundary blocks, and stored blocks where compression does not shrink them. The CPU/GPU streaming crossover and savings have yet to be measured.

A folder or package becomes a `<name>.zar` beside the original. An older `.zar` is rewritten at the same path, retaining the old bytes as `<name>.zar.original` (a numbered suffix is used if needed). The new archive is checked byte for byte before it gets its name. The confirmation shows codec shares, a conservative temporary-space estimate and free space. While it runs, Circle or **Stop** cancels it and removes the unfinished archive.

When verification succeeds, PriSm5 asks whether to keep the original or delete it, with a second confirmation before deletion. Keeping an old archive allows restoration by renaming the backup to `.zar` after moving the new archive out of the way. The new archive keeps the game's save stem and recent-game selection. Quit during optimisation to stop and clean up the partial archive.

## Install

**Install as an app** makes the game an app of your computer, at a place recommended per system, for your user only and without administrator rights. You can choose another folder, an external disk or drive.

| System | Recommended place | What it makes |
| --- | --- | --- |
| macOS | `~/Applications/<Game name>.app` | A bundle with the game (`Contents/Resources/game.zar`, or the folder `game`), its own copy of `prism5`, a `launch` script and the game's icon. Everything is inside, so dragging the app to the Trash removes it. |
| Linux | `~/.local/share/PriSm5/Games/<TITLE ID>/` | The game, `prism5`, its `lib/` and `icon.png`, plus an entry in the desktop's app menu (`~/.local/share/applications/prism5-<titleid>.desktop`). |
| Windows | `%LOCALAPPDATA%\Programs\PriSm5\<Game name>\` | The game, `prism5.exe`, its `upscalers\` and `icon.ico`, plus a Start menu shortcut `PriSm5\<Game name>`. |

The game goes in as **Compact** (a `.zar` archive, about two thirds of the folder; the default) or a **Folder copy**. A `.zar` is copied as it is, and a `.pkg` always goes in Compact. The page shows the room needed and refuses when it does not fit (1 GB is kept free). The install is made beside its target with progress and Cancel, moved into place when complete, then checked with the game's check; a cancel or a failure removes all of it. Your copy is only read. Settings and saves stay in PriSm5's shared folders, so the installed game and the PriSm5 app share them.

**Also add it to Steam** on the Install page adds the new app to Steam when the install is done. An installed game's page offers **Show in Finder** (Explorer, Files) and **Uninstall**, which removes the install and its menu entry, never saves.

## Steam

**Add to Steam** puts the game in your Steam library as a non-Steam game, with the game's icon and background as its library art. If the game is installed, the Steam entry starts the installed app; otherwise it plays your copy where it is (`prism5-os --play <game>`, without the home screen). Uninstalling an installed game points its Steam entry back at your copy.

Steam rewrites its list of non-Steam games when it closes, so it must be closed while PriSm5 changes it. If Steam is open, PriSm5 asks first, then closes Steam, makes the change and opens Steam again. If Steam itself started PriSm5 (SteamOS's Gaming Mode, Big Picture), it can't close Steam under itself: add the game from the desktop instead. The Steam user is the one who signed in last. PriSm5 keeps a backup of Steam's list (`shortcuts.vdf.prism5.bak`) before each change, and it changes only the entries it made.

## Settings

Options (or F1) opens Settings:

- **Games folder**: where your games are.
- **Saves folder**: where every game's saves go, shared by the PriSm5 app, installed games and Steam entries. **Use PriSm5's own saves folder** goes back to the default. (Older versions could keep each game in its own folder, `<saves folder>/<game>`; that keeps working until you choose **Stop using per-game folders**.)
- **Start games fullscreen**: on by default.
- **Display settings**: window mode, output resolution and refresh rate (Windows exclusive fullscreen), upscaler, render resolution and frame-rate cap. Settings suggested for this computer are shown with the reasons, with **Use suggested**, **Reset settings** and the settings folder. On Windows, the page also downloads NVIDIA's DLSS file, after you accept NVIDIA's license.
- **This computer**: processor, memory (and on a Mac, Rosetta 2) and advice about them.
- **Shader cache folder** (Windows): moves the prepared shaders and logs to another drive, or back.
- **PriSm5 program**: the `prism5` program that starts games. By default, the one beside the app.
- **Open logs**, **Look for games again**, **Uninstall PriSm5…** (Windows), **Quit**.

The app's own settings are kept in `os.txt` in PriSm5's user folder (`~/.local/share/PriSm5` on Linux and macOS, `%APPDATA%\PriSm5` on Windows). Each game's output from its last start is in `os-logs/<game>.log` in PriSm5's cache folder.

## Controls

| | Controller | Keyboard |
|---|---|---|
| Choose a game, move in a list | D-pad or left stick | Arrow keys |
| Play, choose | Cross (A) | Enter |
| Change a choice | Left and right | Left and right |
| The game's options | Triangle (Y) | Tab |
| Settings | Options / Menu (Start) | F1 |
| Back | Circle (B) | Esc |

The mouse works too. While a game runs, PriSm5 lets go of the controllers, so only the game reads them. Inside a game, the PS / Guide button opens PriSm5's own Advanced Settings panel ([controls](controls.md#advanced-settings)).

## Command line

```
prism5-os [--windowed] [--games <folder>] [--list [folder]]
          [--shot <file.png> [--shot-after <s>] [--select <n>] [--screen <name>] [--size <w>x<h>]]
prism5-os --play <game>                         play a game without the home screen
prism5-os --check <game>                        the game's check (exit 0 when it passes)
prism5-os --prepare <game> [--threads N] [--tour]
prism5-os --convert <game> [--out <file.zar>] [--threads N] [--gdeflate]
prism5-os --rearchive <game> [--out <file.zar>] [--threads N]
```

`--list` prints the games found and their pictures without opening the window. `--shot` writes the app's own window to a PNG once the games are read, then closes (layout checks). `--screen` is one of home, options, confirm, settings, display, computer, saves, install, shaders, playing, convert.

`DSPORT_HOME=<folder>` gives a portable layout in that folder, so a test does not touch your own settings and saves. `DS_SIM_MEMORY_GB` and `DS_SIM_THREADS` stand in for a smaller computer.

## Code

- `crates/os`: the app (egui through eframe, with wgpu: Metal on macOS, DX12 or Vulkan on Windows, Vulkan or OpenGL on Linux; controllers through SDL3; the system's file pickers through rfd). Only user-interface code.
- `crates/setup-core`: the logic without a user interface, for all three systems: the game check (`game`), this computer and the advice about it (`pc`), the game's start (`launch`), install (`install`), shader preparation (`shaders`), saves (`saves`), settings (`settings`), Steam's non-Steam games (`steam`), logs, and on Windows the DLSS download, the cache folder move and the uninstall.
- `crates/dsconfig`: what the game shares with the app (paths, game archives and packages, the conversion into a `.zar`).

## Look

The look is PriSm5's own take on a console home screen: its own layout, the egui default fonts and button shapes drawn by PriSm5. It uses nothing of Sony's. The game art shown is your own, from your copy. To come: a music and video tab, trophies, and the game's own trailer and theme music where the copy holds them.
