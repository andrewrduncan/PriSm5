<p align="center"><img src="assets/prism5-hero.webp" alt="Controller button shapes flow into a glowing prism, which splits them into three beams: Windows, Linux and macOS" width="900"></p>

<h1 align="center">PriSm5</h1>

PriSm5 is a passion project. We would like to see PS5 games playable on PC, Linux first, and one day on a Mac too, from one codebase instead of a separate port for each game. It is early. Some games are playable, more of them reach gameplay, and many don't run yet. The [compatibility list](docs/compatibility.md) says how far each one gets.

It sits somewhere between emulation and translation. The PS5 has an x86-64 processor like a PC's, so a game's own code runs directly, with no CPU emulation (on Apple silicon, Rosetta 2 translates it). The rest has to be translated or rewritten: the game's graphics commands and shaders become Vulkan, or Metal on a Mac, and the PS5's system libraries are written anew. That work is shared by all games, with a small profile for the fixes a single game needs. Nothing is added to the games themselves ([content policy](docs/content-policy.md)).

We test mostly on Linux with AMD Radeon cards ([graphics cards](#graphics-cards)), so there is a lot we never see. If you try a game, please [tell us how it went](CONTRIBUTING.md), good or bad.

**You need your own games.** PriSm5 contains no game data, no game code and no keys, and it decrypts nothing. You supply a dump of a game you own, with its executable and libraries decrypted. See the [install guide](docs/install.md).

## The PriSm5 app

<p align="center"><img src="docs/images/app/home.jpg" alt="The PriSm5 app's home screen: your games as a row of tiles over the chosen game's background picture" width="820"></p>

<table>
<tr>
<td align="center"><img src="docs/images/app/home-2.jpg" alt="The PriSm5 app with God of War Sons of Sparta chosen" width="400"><br>Each game brings its own art, read from your copy</td>
<td align="center"><img src="docs/images/app/display-settings.jpg" alt="The PriSm5 app's display settings, with settings suggested for this computer" width="400"><br>Display settings, with suggestions for your computer</td>
</tr>
</table>

All your games in one place, like a console's home screen. Point PriSm5 at your games folder, pick a game and play. **You need a controller to play**; the app itself also works with the keyboard and mouse.

- **Play straight from a .zar.** Pack a game into one compressed file and play it as it is, with nothing to unpack first. Demon's Souls takes 54 GB instead of 82 GB, at the same frame rate and with loads as fast or faster ([measured](docs/install.md#save-disk-space-with-a-zar-archive)). The app converts a game for you and checks the copy byte for byte.
- **Change settings while you play.** Press the PS / Guide button or F2 to open PriSm5's own panel over the running game: frame rate limit, render scale, window mode, anti-aliasing or upscaler, and sharpening. Changes take effect at once, with no restart. How much a setting does depends on the game: they were made with Demon's Souls.
- **Updates itself.** PriSm5 checks for new builds and shows them on the home screen. Nothing is installed until you choose **Install and restart**. Pick the Developer channel for every change, or Stable for releases.
- **Install a game as its own app**, or add it to Steam with its art.
- **Prepare shaders ahead**, for less stutter the first time you play.
- **Look after your saves:** back up, restore and import.
- **Get suggested display settings** for your computer.

[More about the app](docs/prism5-os.md)

## Games

**Playable so far:** Demon's Souls, God of War Sons of Sparta, STAR WARS: Galactic Racer and Astro Bot. Eight more reach gameplay.

**[See the full compatibility list](docs/compatibility.md)** for every game's status, best frame rate and known problems.

Captured from PriSm5's own game window:

<table>
<tr>
<td align="center"><img src="docs/images/games/demons-souls-1.jpg" alt="Demon's Souls running in PriSm5" width="400"><br>Demon's Souls</td>
<td align="center"><img src="docs/images/games/god-of-war-sons-of-sparta-1.jpg" alt="God of War Sons of Sparta running in PriSm5" width="400"><br>God of War Sons of Sparta</td>
</tr>
<tr>
<td align="center"><img src="docs/images/games/galactic-racer-1.jpg" alt="STAR WARS: Galactic Racer running in PriSm5" width="400"><br>STAR WARS: Galactic Racer</td>
<td align="center"><img src="docs/images/games/astro-bot-1.jpg" alt="Astro Bot running in PriSm5" width="400"><br>Astro Bot</td>
</tr>
<tr>
<td align="center"><img src="docs/images/games/wolverine-3.jpg" alt="Marvel's Wolverine running in PriSm5" width="400"><br>Marvel's Wolverine</td>
<td align="center"><img src="docs/images/games/spider-man-2-1.jpg" alt="Marvel's Spider-Man 2 running in PriSm5" width="400"><br>Marvel's Spider-Man 2</td>
</tr>
<tr>
<td align="center"><img src="docs/images/games/gta-6-1.jpg" alt="Grand Theft Auto VI running in PriSm5" width="400"><br>Grand Theft Auto VI</td>
<td align="center"><img src="docs/images/games/gta-6-3.jpg" alt="Grand Theft Auto VI (open water) running in PriSm5" width="400"><br>Grand Theft Auto VI (open water)</td>
</tr>
<tr>
<td align="center"><img src="docs/images/games/ghost-of-yotei-2.jpg" alt="Ghost of Yōtei running in PriSm5" width="400"><br>Ghost of Yōtei</td>
<td align="center"><img src="docs/images/games/gran-turismo-7-1.jpg" alt="Gran Turismo 7 running in PriSm5" width="400"><br>Gran Turismo 7</td>
</tr>
<tr>
<td align="center"><img src="docs/images/games/nba-2k27-1.jpg" alt="NBA 2K27 running in PriSm5" width="400"><br>NBA 2K27</td>
<td align="center"><img src="docs/images/games/madden-nfl-27-1.jpg" alt="Madden NFL 27 running in PriSm5" width="400"><br>Madden NFL 27</td>
</tr>
<tr>
<td align="center"><img src="docs/images/games/ratchet-and-clank-1.jpg" alt="Ratchet &amp; Clank: Rift Apart running in PriSm5" width="400"><br>Ratchet &amp; Clank: Rift Apart</td>
<td align="center"><img src="docs/images/games/silent-hill-short-message-1.jpg" alt="SILENT HILL: The Short Message running in PriSm5" width="400"><br>SILENT HILL: The Short Message</td>
</tr>
</table>

These are single moments, not a promise of how a whole game looks or runs: several of these games are still slow or have picture faults. The newest ones (Marvel's Spider-Man 2, Ghost of Yōtei, Gran Turismo 7, NBA 2K27, Madden NFL 27 and SILENT HILL: The Short Message) are shown on development builds that are ahead of `main` and the current release.

The [GPU coverage page](docs/gpu-coverage.md) shows which of the PS5's GPU instructions and features PriSm5 handles.

Only Demon's Souls has a profile of its own so far, and most of these games have only run on Linux. Any other PS5 game can be chosen too: like them, it runs on the shared layer alone, with no fixes of its own, and the app says it is untested. A game gets a profile (its title ids, its tested version and any fixes it needs) once it has been dumped and played.

### Which games first

We work first on PS5 exclusives and the biggest titles. As of December 2026, Demon's Souls, Astro Bot, Marvel's Wolverine, Ghost of Yōtei, SAROS, God of War Sons of Sparta and Gran Turismo 7 have no official PC version, and Grand Theft Auto VI is out on consoles only so far. These games can't be had on a PC any other official way. They also use much of what makes the console special: ray tracing, the GPU's own instructions, its sound and its video decoding. The fixes they need go into the shared layer where possible, so they carry over to other games.

It is an order of work, not a limit. Galactic Racer, Ratchet & Clank: Rift Apart, Marvel's Spider-Man 2 and Madden NFL 27 also have PC versions, and their PS5 releases are tested here too. Sports and racing games are part of the list because they use the console differently from action games, and each one shows us something new to fix.

PriSm5 began as a fork of [Regaliant](https://github.com/SulphurS16/Regaliant) by SulphurS16 and the Regaliant contributors, a Windows port of Demon's Souls, and builds on their work under the same license.

PriSm5 is not affiliated with, endorsed or sponsored by Sony Interactive Entertainment or any game's developer, publisher or other rights holder. Game names are trademarks of their owners.

## Platform status

PriSm5 is early. Linux is where the work is focused: the aim is for every game to run there first. The platforms, from furthest along (with Demon's Souls):

| Platform | Graphics | Status |
|---|---|---|
| Linux (x86-64) | Vulkan | Furthest along: the main platform of PriSm5's own work |
| Windows (x86-64) | Vulkan | Inherited from Regaliant and built by CI; PriSm5's changes are not yet tested on Windows hardware |
| macOS (Apple silicon) | Metal | Experimental: Demon's Souls plays at low frame rates; other games are blocked (below) |

### Graphics cards

PriSm5 is developed and tested mainly on AMD Radeon cards: an RX 9070 XT (RDNA 4) and a Radeon 8060S (RDNA 3.5), on Linux with Mesa's RADV driver. A user has also [reported](https://github.com/andrewrduncan/PriSm5/pull/1) on an RX 6700 XT with 12 GB (RDNA 2, Fedora 45): Demon's Souls ran at 33 to 35 fps without frame generation, then stopped after about 19 minutes, out of graphics memory (2026-12-18). In a simulation of an 8 GB card in a PC with 16 GB of memory its picture was badly broken (2026-12-19). Version 0.3.0 has this fault; `main` has a fix since then, which has not been confirmed on a real card with 12 GB or less. The figures on this page come from our two cards unless they say otherwise.

**NVIDIA and Intel cards have not been tested with PriSm5's current work.** The projects it builds on did run Demon's Souls on NVIDIA cards, but much has changed since. Other cards should run through Vulkan, but expect bugs and lower speed. Two things cost more there: the PS5's groups of 64 shader lanes are emulated where a card works in groups of 32, and ray tracing is done in shader arithmetic (the patched driver for the card's own ray tests, still in development, is for AMD only).

**We are looking for feedback from NVIDIA users.** Please open a [compatibility report](https://github.com/andrewrduncan/PriSm5/issues/new?template=compatibility_report.yml) or a [bug report](https://github.com/andrewrduncan/PriSm5/issues/new?template=bug_report.yml) with your card, its driver version and the log file. Reports that a game works are just as useful.

### Linux (Vulkan)

Runs natively on x86-64 Linux with Vulkan graphics and SDL3 windowing, input and audio. No Wine or Proton is involved. It builds from source: see the [Linux guide](docs/linux.md).

Works:

- Gameplay and resuming saves.
- Fullscreen, including on fractional-scale displays.
- The full shader-preparation tour.
- Intro movies at their own 30 fps on any refresh rate.
- Optional [FSR3 frame generation](docs/linux-frame-generation.md).

In progress:

- Frame rate in busy areas. Uncapped at 4K on a Ryzen 7 9800X3D with a Radeon RX 9070 XT (RADV), Demon's Souls has run at up to 88 fps, and STAR WARS: Galactic Racer drives at about 45 to 48 fps and reaches its own limit of 60 when parked; other games' figures are in the [compatibility list](docs/compatibility.md).
- Stutter: short freezes, at worst over two seconds, where a game builds many large images at once with video memory nearly full (a crash or a camera cut in Galactic Racer), and at level loads. Galactic Racer now sends fewer large images to the card again at such moments, which has not removed the freezes. A track driven for the first time also stutters, most of all in its first lap, while its shaders are translated and compiled; they are kept for later runs. Wolverine shows a black screen for up to half a minute in its first run for the same reason.
- Memory: games with large data (Demon's Souls) use 2 to 3 GB more than before 2026-12-17, made ready ahead so that loads stutter less.
- Graphical glitches: faint flicker in places, a rare white-out at the start of a race in Galactic Racer, missing effects in the newer games.
- Audio dropouts in long sessions. Where a game runs slowly the sound now has far fewer gaps (Wolverine); in one long run there it stopped altogether.

### Windows (Vulkan)

The Windows build comes from Regaliant's mature Windows port: NVIDIA DLSS, AMD FSR and Intel XeSS, HDR, Windows Sonic and Dolby Atmos for Headphones, and DualSense support without Steam Input. CI builds it from every change, but PriSm5's own changes (the shared core, the renamed folders, the removed in-game PC tab, and the new app in place of the Windows launcher) have not been tested on a Windows PC yet.

### macOS (Metal): experimental

A native Metal backend: the game's x86-64 code runs under Rosetta 2, and its graphics go straight to Metal, with no MoltenVK. With Demon's Souls it renders correctly, with MetalFX upscaling and frame generation, and PriSm5 installs it as a Mac app, but at about 25 fps at 2560x1440 on an Apple M4 Max. Mac support is experimental and comes second to Linux for now.

The Mac is harder than a PC in ways that do not go away with tuning:

- **Rosetta translates the game's code.** A PS5 game is x86-64 code built for an AMD processor. On a PC it runs directly; on Apple silicon Rosetta translates it, which costs processor time, and the game's code and PriSm5's own share that budget.
- **Instructions Rosetta does not have.** PS5 games may use AMD-only instructions (SSE4A's `extrq` and `insertq`). Rosetta does not translate them, so PriSm5 has to rewrite each one before the game reaches it. Astro Bot uses them; Demon's Souls does not.
- **Fixed memory addresses.** Some games place their memory at fixed addresses. Under Rosetta, macOS keeps the program's main stack at one of them (12 GiB, where the PS5's own C library puts its heap), so those games cannot start yet.
- **A different GPU model.** The PS5's GPU is an AMD design and its command streams map closely onto Vulkan. Metal works differently, especially in how work on separate GPU queues waits for each other, and those waits, not raw GPU power, set the Mac's frame rate today.

## Features

What PriSm5 has so far. Most of it was made and tested with Demon's Souls; how much of it another game can use varies.

- No CPU emulation: the game's own x86-64 code runs directly on your processor (on a Mac, through Rosetta 2).
- The port's settings (window, resolution, upscaler and the rest) live outside the game: in [the PriSm5 app](docs/prism5-os.md), and in the Advanced Settings panel of the game's window (F2, ⌘, on macOS, or the controller's PS / Guide button), which changes them while you play, with a controller or the keyboard ([settings](docs/settings.md)). The game's own menus are left as they are ([content policy](docs/content-policy.md)).
- Windowed, borderless or exclusive fullscreen with a choice of monitor, resolution and refresh rate.
- 16:9 and 16:10 without stretching. A wider screen shows 16:9 with bars at the sides.
- HDR output through the game's own HDR mode.
- Upscalers fed the game's own motion vectors and jitter: NVIDIA DLSS, AMD FSR and Intel XeSS on Windows and MetalFX on macOS (Linux has none yet; it has FSR3 frame generation): upscaling to your screen's resolution (Quality, Balanced, Performance, Ultra Performance) or anti-aliasing at it (Native AA). DLSS needs NVIDIA's DLSS file, which PriSm5 can download for you.
- Every language of the game's releases, Thai, Korean and Chinese included.
- Render scale, sharpening, geometry detail, shadow distance, texture filtering, bloom and vignette.
- A frame rate limit of 30, 60, uncapped or automatic (60 where your machine holds it, else 30). The game is meant to keep its normal speed at any frame rate.
- On Windows, a performance overlay with the frame rate, its 1% and 0.1% lows, and the CPU, GPU and memory use (Linux and macOS: to come).
- Frame pacing meant to stay even at any refresh rate, with G-SYNC and FreeSync.
- Made for a controller. Basic keyboard controls exist, laid out for Demon's Souls, but some buttons have no key by default (R2 is one: attack in Demon's Souls, the throttle in Galactic Racer) and no other game's layout has been made. Keys can be set in `controls.txt` ([controls](docs/controls.md)). Games read no mouse.
- Xbox and PlayStation controllers. The game shows its own PlayStation button prompts. On Windows a DualSense works directly over USB or Bluetooth, without Steam Input.
- 5.1 and 7.1 sound, and headphone output of the game's 3D sound (on Windows also through Windows Sonic or Dolby Atmos for Headphones).
- Trophies recorded as achievements.
- [The PriSm5 app](docs/prism5-os.md) on Windows, Linux and macOS: your games as tiles, chosen with a controller, the keyboard or the mouse. It checks each game's files, installs a game as an app of your computer, adds it to Steam with its art, sets the display before the game starts, prepares the shaders ahead, and backs up, restores and imports saves.
- The game can also be one .zar archive, about two thirds of the folder's size and read in place. PriSm5 makes one from your game folder ([what you trade](docs/install.md#save-disk-space-with-a-zar-archive)).
- A debug (fake) PS5 package (.pkg) of a game is read in place too, and PriSm5 converts one into a .zar. Retail packages and patch images are not supported.

## Performance

Each platform's current figures are in [Platform status](#platform-status). On Windows (Regaliant's figures), the game runs at 60 fps or close to it in many places, and lower in the busiest ones: about 40 to 55 fps there on the main test PC (Ryzen 9 5900X, RTX 4090). The processor's single-core speed matters most.

Shader preparation happens once: a game's **Prepare shaders** in PriSm5 compiles its shaders in the background, and on Linux and macOS it can also play the game's levels by itself, hidden and silent, to learn the rest (about an hour on a fast PC, longer on others). After a graphics driver or port update it only compiles them again, without the self-play.

## Known issues

On all platforms:

- A full playthrough has not been tested.
- Online features are not available. The game plays offline.
- Shaders the preparation did not meet (rare effects, spells) still compile on first sight, and a level's first arrival can pause briefly.

On Windows (from Regaliant's testing):

- In a window on a 144 or 165 Hz screen the game shows an even 48 or 55 fps. Borderless or fullscreen with G-SYNC or FreeSync, or a 120 Hz screen, gives 60 ([more](docs/settings.md#frame-rate-and-refresh-rate)).
- AMD and Intel graphics cards, HDR screens and 16 GB of memory have not been tested.

On macOS:

- macOS support is experimental (see [macOS (Metal)](#macos-metal-experimental)).
- Games other than Demon's Souls that map memory at 12 GiB (as the PS5's own C library does for its heap) cannot run yet: under Rosetta, macOS puts the program's main stack there. Demon's Souls does not map there and is unaffected.
- Games that use AMD's SSE4A instructions (`extrq`, `insertq`) stop when they reach them: Rosetta does not translate them, and PriSm5 does not rewrite them yet. Astro Bot is one.

See [all known issues](docs/known-issues.md). Found a bug? Here is [how to report a bug](docs/report-a-bug.md).

## Roadmap

Goals, roughly in order. They are aims, not promises or dates.

- A steady 60 fps everywhere, the busiest places included, then higher frame rates for high-refresh screens.
- Shorter shader preparation, then none. Shaders get compiled in the background while you play, without stutter.
- Linux first: every game running, a steady frame rate in the busiest places, no graphical glitches, and testing on more graphics cards.
- macOS (experimental, after Linux): games that use fixed memory addresses and AMD-only instructions running, then playable frame rates on Apple silicon.
- Windows: PriSm5's changes tested on Windows hardware, and signed PriSm5 releases.
- The Advanced Settings panel tried on Windows and Linux as it was on macOS, and drawn there as it is on macOS.
- More games: each new dump played, its problems fixed in the shared layer where possible, and given a profile.
- Mod support: a mods folder whose files the game loads in place of its own, so mods never change your game files.
- Online play: messages, bloodstains, co-op and invasions through a community server. This is the biggest goal and the furthest off.

## Contributing

PriSm5 is developed by its author alone for now, and code contributions (pull requests, patches) are not accepted. Issues are how you can help: [bug reports, compatibility reports and ideas](CONTRIBUTING.md) are welcome.

## More

- [Install, update and uninstall](docs/install.md)
- [The PriSm5 app](docs/prism5-os.md): a console-style home screen for all your games
- [Controls](docs/controls.md)
- [Settings and saves](docs/settings.md)
- [System requirements](docs/requirements.md)
- [Compatibility list](docs/compatibility.md)
- [PS5 GPU coverage](docs/gpu-coverage.md)
- [How it works](docs/how-it-works.md)
- [Building from source](docs/building.md)
- [Contributing](CONTRIBUTING.md)
- [License](docs/license.md)

PriSm5 is free software under the GNU General Public License version 3 or later, with an additional permission for DLSS and XeSS. See [License](docs/license.md).

## Credits

PriSm5's reader of PS5 packages (`crates/ps5pkg`) is a Rust port of the package engine of [Packwright](https://github.com/itsmemac/Packwright) by itsmemac (GPL-3.0), a modified version of [PS5 PKG Tool](https://github.com/pearlxcore/PS5PkgTool) by pearlxcore (GPL-3.0). It builds on the format work and source of [LibProsperoPKG](https://github.com/SvenGDK/LibProsperoPKG) by SvenGDK (GPL-3.0-or-later), which contains code derived from [LibOrbisPkg](https://github.com/maxton/LibOrbisPkg) by maxton (GPL-3.0). Its Kraken decoder follows [ooz](https://github.com/powzix/ooz) by Powzix (GPL-3.0). The other third-party components and their licenses are listed in [THIRD_PARTY.md](THIRD_PARTY.md).

Please don't share game files, keys, decrypted files or download links in this project's issues or on the Discord.
