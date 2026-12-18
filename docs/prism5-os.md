# PriSm5 OS

PriSm5 OS (`prism5-os`) is a console-style home screen for PriSm5: point it at a folder of games and it shows them as a row of tiles, each with the game's own icon and background picture, and starts them with a controller. When a game ends, PriSm5 OS comes back.

PriSm5 offers two ways to play:

- **PriSm5 OS**, for a console experience: one fullscreen app with all your games (for example as the one Steam shortcut you start in SteamOS's Gaming Mode).
- **Standalone apps**, made by the [setup app](setup-app.md) one per game, for Steam shortcuts, desktop launchers and the like.

Both use the same game check and start, and the same settings, so a game plays the same either way.

## Your games

PriSm5 OS lists every `.zar` archive, `.pkg` package and game folder in the games folder (one level down). Their titles, icons and backgrounds are read from each game's own `sce_sys` folder, from your copy. Nothing is downloaded. A game that cannot be read is shown greyed out, with the reason. The games you played most recently come first.

A `.pkg` must be a debug ("fake") package of a full game, with its executable and libraries decrypted. Retail packages (encrypted with a key that is not available) and patch or update images are shown greyed out with the reason. Listing a package opens it only while its `sce_sys` files are read (a few hundredths of a second), so a folder of large packages lists quickly and costs no memory once listed.

### Convert to .zar

A folder or `.pkg` game's options (Triangle) offer **Convert to .zar**. It makes `<name>.zar` beside the game, one file that PriSm5 reads in place, faster than a package. The new archive is checked byte for byte against the original before it gets its name. While it runs you see its progress; Circle or **Stop** stops it, and nothing of it is kept. When it is done, PriSm5 OS asks whether to keep the original or delete it (asked once more before anything is deleted). The new `.zar` appears in the list in the game's place and keeps its saves (a game's saves folder is its file name without `.zar` or `.pkg`).

Converting needs free space beside the game. A package's archive can be larger than the package: a package stores repeated and empty blocks once, while the archive holds every file whole, compressed again. Quitting PriSm5 OS during a conversion stops it and removes the unfinished archive.

The first time you start a game, PriSm5 OS asks whether you own it and whether the copy was made from it, as the setup app does. It asks once per game. You can change the answer in the game's options.

One PriSm5 OS runs at a time: starting it again (a second shortcut, a second click) brings the one already open to the front, unless a game is being played over it.

## Controls

| | Controller | Keyboard |
|---|---|---|
| Choose a game | D-pad or left stick | Arrow keys |
| Play, choose | Cross (A) | Enter |
| The game's options (Play, ownership, Convert to .zar) | Triangle (Y) | Tab |
| Settings | Options / Menu (Start) | F1 |
| Back | Circle (B) | Esc |

The mouse works too. While a game runs, PriSm5 OS lets go of the controllers, so only the game reads them. Inside a game, the PS / Guide button opens PriSm5's own Advanced Settings panel ([controls](controls.md#advanced-settings)).

## Settings

- **Games folder**: where your games are.
- **Saves folder**: empty by default, which means PriSm5's own folder, shared by every game and by the setup app. When you choose a folder, each game keeps its saves, settings and prepared shaders in `<saves folder>/<game>` (PriSm5's portable layout). Saves already in PriSm5's own folder are not moved.
- **PriSm5 program**: the `prism5` program that starts games. By default, the one beside PriSm5 OS.
- **Start games fullscreen**: on by default.

They are kept in `os.txt` in PriSm5's user folder (`~/.local/share/PriSm5` on Linux). Each game's output from its last start is in `os-logs/<game>.log` in PriSm5's cache folder.

## Command line

```
prism5-os [--windowed] [--games <folder>] [--list [folder]]
          [--shot <file.png> [--shot-after <s>] [--select <n>] [--screen <home|options|confirm|settings|playing|convert>] [--size <w>x<h>]]
```

`--list` prints the games found (archives, packages and folders) and their pictures without opening the window. `--shot` writes the screen to a PNG once the games are read, then closes (layout checks).

## Status

The first version runs on Linux and macOS. It comes in the release packages: `prism5-os` beside the game in the Linux package, and **PriSm5 OS.app** beside PriSm5.app in the macOS disk image. On Windows it shows your games, but it can't start them yet, so it is not in the Windows package: use the launcher. To come: a music and video tab, trophies, and the game's own trailer and theme music where the copy holds them.

The look is PriSm5's own take on a console home screen: its own layout, the egui default fonts and button shapes drawn by PriSm5. It uses nothing of Sony's. The game art shown is the player's own, from their copy.
