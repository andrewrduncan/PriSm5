# The PriSm5 app

[Back to the main page](../README.md)

<img src="images/app/home.jpg" alt="The PriSm5 app's home screen with Astro Bot chosen" width="820">

PriSm5 is one app on Windows, Linux and macOS (the program `prism5-os`; **PriSm5.app** on a Mac). Earlier builds called it PriSm5 OS. Point it at a folder of games and it shows them as a row of tiles, each with the game's own icon and background picture. From there you play them with a controller, install them as apps of your computer, add them to Steam, prepare their shaders, look after their saves and choose what games are told about your console and how the picture is shown. When a game ends, PriSm5 comes back.

There are two ways to play, and both use the same game check, the same settings and the same saves:

- **In the PriSm5 app**, like a console: one fullscreen app with all your games (for example as the one Steam shortcut you start in SteamOS's Gaming Mode).
- **As standalone apps**: a game's **Install as an app** makes it an app of its own (a Mac app, a Start menu entry, an app-menu entry on Linux), and **Add to Steam** puts it in your Steam library.

Nothing is compiled on your computer. The games are your own copies, read where they are. They are never part of a package or a download.

## Your games

PriSm5 lists every `.zar` archive, `.pkg` package and game folder in the games folders (one level down). You can have several games folders, for example one on each drive. A folder that is not there, such as a drive that is not plugged in, is skipped without an error, and its games come back when it is there again. Add-on packages (DLC) in a games folder are not listed as games. Their titles, icons and backgrounds are read from each game's own `sce_sys` folder, from your copy. Nothing is downloaded. A game that cannot be read is shown greyed out, with the reason. The games you played most recently come first.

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
- **Optimize**: converts the game and its add-ons to `.zar`; see below. Greyed out (**Already .zar**) once there is nothing left to convert.
- **I own this game** and **I own its add-on content**.
- **Add-ons found**: the game's add-on packages in the add-ons folders (see [Add-ons](#add-ons-dlc)), each with its name, label and size. A package that cannot be read is listed with the reason.

### Optimize

**Optimize** converts to `.zar` archives: one file each, beside the original, that PriSm5 reads in place, faster than a package. The page has three switches:

- **Main game**: the game's folder or `.pkg` package (off and greyed out when the game is a `.zar` already).
- **Include add-ons**: the game's add-ons that are still packages or folders (see [Add-ons](#add-ons-dlc)). Each add-on's `.zar` stays in its add-ons folder; the game finds it by its contents, whatever its name.
- **Remove originals** (off by default): an original is deleted only after its `.zar` is made and confirmed identical to it byte for byte, and checked once more just before the deletion. If a conversion fails or is stopped, its original is kept. Off, the originals stay beside the archives.

Each one is converted in turn, with its progress; Circle or **Stop** stops the one under way and the rest, and its unfinished archive is removed (its original is untouched). One that cannot be converted is said at the end and the others go on. The end says what was done. The game's new `.zar` appears in the list in its place and keeps its saves (a game's saves folder is its file name without `.zar` or `.pkg`). The same conversion is available from the command line: `prism5-os --convert <game>`.

Converting needs free space beside the game. A package's archive can be larger than the package: a package stores repeated and empty blocks once, while the archive holds every file whole, compressed again. Quitting PriSm5 during a conversion stops it and removes the unfinished archive.

## Add-ons (DLC)

Put your add-on packages in an `Add-ons` folder inside your games folder and they work: PriSm5 hands them to the game, which finds the ones that are its own. Choose other folders in **Settings > Add-ons folders**, for example on another drive.

- Packages can be `.pkg` packages, `.zar` archives or unpacked folders, at most three folders down, with any names. PriSm5 reads what each one is from inside it (`sce_sys/param.json`: its game, its label and its name), and only uses the file or folder name when the package cannot be read. An add-on is matched to its game by the title ID, ignoring the last digit (the region).
- A game is never taken for an add-on: you can choose the games folder itself as the add-ons folder. (An add-on and its game have the same title ID, but only a game has `eboot.bin` and an `applicationCategoryType`.)
- The game only reads the add-ons folders, so the saves folder cannot be inside one.
- What each package is is remembered by its path, size and date, so a package is opened again only when it changes.
- A folder that is not there is skipped: the game starts without its add-ons. Add-ons in PriSm5's own `Add-ons` folders (see [docs/linux.md](linux.md#add-ons-and-ps5-save-import)) keep working.
- **I own its add-on content** is separate: it tells the game you own content that has no package here. It adds no files.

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

**Add PriSm5 to Steam** in Settings does the same for the PriSm5 app itself, with its own cover, banner, logo and icon. If you added PriSm5 to Steam by hand, the row offers to add only the artwork.

You can change any of these pictures in Steam: right-click the entry in the library, then **Manage > Set custom artwork**. PriSm5 keeps pictures that are already there when it updates an entry. To get the original ones back, remove the entry and add it again.

## Settings

Options (or F1) opens Settings. It has six tabs; L1 and R1 (LB and RB; Q and E, or Page Up and Page Down, on a keyboard) move between them from any row, and Circle goes back to the games. Every setting is global: one value for all games. See [Settings](settings.md#the-prism5-apps-settings).

- **Console**: what PriSm5 tells games about your console and TV; each game decides what to do with it, from its next start. **TV resolution** (4K or 1080p) is told only to games that ask for it. The HDR settings, with the brightness rows shown while HDR is not Off. **Reset**.
- **Display**: how games are shown on this screen: window mode, monitor, the screen's refresh rate (Windows exclusive fullscreen), frame rate limit, sharpening and texture memory. **Reset**.
- **Controller**: touch mode and the buttons that open the in-game menu.
- **Folders**:
  - **Games folders**: where your games are. Add as many folders as you like; choose one to remove it from the list (nothing in it is touched). A folder that is not there now shows **Not connected**.
  - **Add-ons folders**: where your add-on packages are. By default, an `Add-ons` folder in each games folder; **Use the default** goes back to that. See [Add-ons](#add-ons-dlc).
  - **Saves folder**: where every game's saves go, shared by the PriSm5 app, installed games and Steam entries. **Use PriSm5's own saves folder** goes back to the default. (Older versions could keep each game in its own folder, `<saves folder>/<game>`; that keeps working for saves and shaders until you choose **Stop using per-game folders**. Settings are shared even then.)
  - **Shader cache folder** (Windows): moves the prepared shaders and logs to another drive, or back.
- **System**: Shader progress, Build shaders before playing, Pause the game while the in-game menu is open, Pause when another app is in front, **This computer** (processor, memory, advice), **Updates** (see [Updates](#updates)), **Add PriSm5 to Steam** (see [Steam](#steam)), **Look for games again**, **Open logs**, **Open the settings folder**, **Uninstall PriSm5…** (Windows) and **Quit PriSm5**.
- **Advanced**: settings that can stop games from working, here in case one helps a game run: Graphics address range, Video memory limit and Shaders still compiling (Windows and Linux), and the **PriSm5 program** that starts games (by default the one beside the app). **Reset all to Automatic** resets only these.

Circle on the home screen asks **Quit PriSm5?**, so you can quit without opening Settings.

The app's own settings are kept in `os.txt` in PriSm5's user folder (`~/.local/share/PriSm5` on Linux and macOS, `%APPDATA%\PriSm5` on Windows). Each game's output from its last start is in `os-logs/<game>.log` in PriSm5's cache folder.

## Updates

The 0.1.0 release includes the updater. To follow published releases, select **Stable** in **Settings > Updates** and choose **Check now**. The version at the bottom of Settings is the base version. Open **Settings > Updates** for the full build and channel.

PriSm5 updates itself from the project's GitHub releases. **Settings > Updates** shows the build that is running, the channel, **Check automatically** (on by default) and **Check now**.

- **Developer** (default): tested builds from the main branch. Its manifest is `https://github.com/andrewrduncan/PriSm5/releases/download/dev/dev.json`.
- **Stable**: the releases, `https://github.com/andrewrduncan/PriSm5/releases/latest/download/stable.json`.

A packaged build checks a few seconds after the window opens and every six hours while it is open, in the background. A manifest that is not there (HTTP 404) means nothing new right now. A build is offered when the channel's package for this system has another commit and a higher build number, or comes from the other channel than the one this build was made for (a switch of channel can go back to an older build: the page says so). A build from source (no build number) never checks by itself; **Check now** shows what is available, but it cannot install it.

An offered build shows at the bottom of the home screen. Down (or a click) opens it: **Install and restart**, **What's new** (the build's notes) and **Later**, which hides that build until a newer one is found. Nothing is installed unless you choose Install. The notice is hidden while a game runs.

Install downloads the package into `updates/` in PriSm5's cache folder, with its progress on the Updates page and the home screen, and checks its size and SHA-256. It is unpacked beside the install first; the swap waits until no game runs and nothing else is under way (a conversion, an install, shaders being prepared), then PriSm5 starts the new build and closes.

| System | How the update goes in |
| --- | --- |
| Windows | The zip is unpacked into `.prism5-update\` in PriSm5's folder. Each file of the package replaces its namesake: the old one is renamed `<name>.old` (a running program can be), the new one moved in. Files that are not in the package (your `nvngx_dlss.dll`) are never touched. The next start removes the `.old` files it lists in `.prism5-update-old`. |
| Linux | The same, from the tar.gz (its top folder left out, `lib/` and the programs' permissions kept). |
| macOS | The disk image is attached read-only (not shown in Finder), its PriSm5.app copied beside the running one as `.PriSm5.app.new`, and the image detached; the running bundle is renamed `.PriSm5.app.old`, the new one takes its name, and the new PriSm5 removes the old bundle when it starts. PriSm5 must run from its own app bundle in a folder of yours (Applications), not from the disk image. |

A failure at any step leaves the current PriSm5 as it was: nothing is replaced until everything is downloaded, checked and unpacked, and a rename that fails during the swap undoes the ones before it. When PriSm5 cannot write in its own folder, the page says so and offers the download page instead. What the updater does goes into `os-logs/updates.log` in PriSm5's cache folder.

## Controls

| | Controller | Keyboard |
|---|---|---|
| Choose a game, move in a list | D-pad or left stick; L1 and R1 also step through the games | Arrow keys |
| Play, choose | Cross (A) | Enter |
| Change a choice | Left and right | Left and right |
| The game's options | Triangle (Y) | Tab |
| Settings | Options / Menu (Start) | F1 |
| The update notice, when there is one | Down (home screen) | Down arrow |
| Back | Circle (B) | Esc |

The mouse works too. While a game runs, PriSm5 lets go of the controllers, so only the game reads them. Inside a game, the PS / Guide button, or View and Menu held together, opens PriSm5's own Advanced Settings panel ([controls](controls.md#advanced-settings)). Under Steam, whose overlay also takes the PS / Guide button, only View and Menu open it; Settings, **Open the in-game menu with** changes which buttons do.

## Command line

```
prism5-os [--windowed] [--games <folder>] [--list [folder]]
          [--shot <file.png> [--shot-after <s>] [--select <n>] [--screen <name>] [--size <w>x<h>]]
prism5-os --play <game>                         play a game without the home screen
prism5-os --check <game>                        the game's check (exit 0 when it passes)
prism5-os --prepare <game> [--threads N] [--tour]
prism5-os --convert <game> [--out <file.zar>] [--threads N]
```

Tests of the updater: `--update-check` checks at once, `--update-install` installs what the check finds without asking; `PRISM5_UPDATE_URL_DEV` and `PRISM5_UPDATE_URL_STABLE` name other manifests. `--version` prints the build.

`--list` prints the games found and their pictures without opening the window. `--shot` writes the app's own window to a PNG once the games are read, then closes (layout checks). `--screen` is one of home, options, confirm, settings, display, computer, saves, install, shaders, playing, convert, updates, update (the notice), update-notes.

`DSPORT_HOME=<folder>` gives a portable layout in that folder, so a test does not touch your own settings and saves. `DS_SIM_MEMORY_GB` and `DS_SIM_THREADS` stand in for a smaller computer.

## Code

- `crates/os`: the app (egui through eframe, with wgpu: Metal on macOS, DX12 or Vulkan on Windows, Vulkan or OpenGL on Linux; controllers through SDL3; the system's file pickers through rfd). Only user-interface code, and the updater (`update`: manifests, download, unpack and swap; `update_ui`: its pages and notice).
- `crates/setup-core`: the logic without a user interface, for all three systems: the game check (`game`), this computer and the advice about it (`pc`), the game's start (`launch`), install (`install`), shader preparation (`shaders`), saves (`saves`), settings (`settings`), Steam's non-Steam games (`steam`), logs, and on Windows the cache folder move and the uninstall.
- `crates/dsconfig`: what the game shares with the app (paths, game archives and packages, the conversion into a `.zar`).

## Look

The look is PriSm5's own take on a console home screen: its own layout, the egui default fonts and button shapes drawn by PriSm5. It uses nothing of Sony's. The game art shown is your own, from your copy. To come: a music and video tab, trophies, and the game's own trailer and theme music where the copy holds them.
