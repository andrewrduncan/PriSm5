<p align="center"><img src="assets/prism5-hero.webp" alt="Controller button shapes flow into a glowing prism, which splits them into three beams: Windows, Linux and macOS" width="900"></p>

<h1 align="center">PriSm5</h1>

<p align="center"><b>Boot up and grab your controller.</b></p>

<p align="center"><a href="https://discord.gg/f5nU8nqPpE"><b>Join the PriSm5 Discord</b></a> for news, help and to show us what you're playing.</p>

PriSm5 is a passion project. We'd like to see PS5 games playable on any computer: Windows, Mac or Linux. We start with the most popular PS5 games and exclusives. It is early: some games are playable, more of them reach gameplay, and many don't run yet. The [compatibility list](docs/compatibility.md) says how far each one gets.

- **Linux leads the way.** New games and fixes are made and tested here first.
- **Windows follows closely.** It shares the same Vulkan graphics engine, so the two should stay mostly in step. The main games are tested there too, on one PC with a Radeon card.
- **Mac is experimental and gaining ground.** Games are recompiled to run natively on Apple silicon, with no Rosetta needed, and drawn by a Metal engine written for PriSm5.

It sits somewhere between emulation and translation. The PS5 has an x86-64 processor like a PC's, so on Windows and Linux a game's own code runs directly, with no CPU emulation. On Apple silicon, PriSm5 recompiles it to run natively. The rest has to be translated or rewritten: the game's graphics commands and shaders become Vulkan, or Metal on a Mac, and the PS5's system libraries are written anew. That work is shared by all games, with a small profile for the fixes a single game needs. Nothing is added to the games themselves ([content policy](docs/content-policy.md)).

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

<p align="center"><img src="docs/images/app/in-game-panel.jpg" alt="PriSm5's settings panel open over Astro Bot, with frame rate limit, render scale, window mode, anti-aliasing, sharpening and texture memory" width="820"><br>Change settings without leaving the game</p>

Boot up, grab your controller and pick a game, like on a console. Point PriSm5 at your games folder once and they're all there, each with its own art.

- **Play straight from a .zar.** Pack a game into one compressed file and play it as it is, with nothing to unpack first. Demon's Souls takes 54 GB instead of 82 GB, at the same frame rate and with loads as fast or faster ([measured](docs/install.md#save-disk-space-with-a-zar-archive)). The app converts a game for you and checks the copy byte for byte.
- **Change settings while you play.** Press the PS / Guide button to open PriSm5's own panel over the running game: frame rate limit, render scale, window mode, anti-aliasing or upscaler, sharpening and texture memory. Changes take effect at once, with no restart. How much a setting does depends on the game: they were made with Demon's Souls.
- **Updates itself.** PriSm5 checks for new builds and shows them on the home screen. Nothing is installed until you choose **Install and restart**. Pick the Developer channel for every change, or Stable for releases.
- **Install a game as its own app**, or add it to Steam with its art.
- **Prepare shaders ahead**, for less stutter the first time you play.
- **Look after your saves:** back up, restore and import.
- **Get suggested display settings** for your computer.

[More about the app](docs/prism5-os.md)

## Games

**Playable so far:** Demon's Souls, God of War Sons of Sparta, STAR WARS: Galactic Racer, Astro Bot, NBA 2K27 and Madden NFL 27. Eight more reach gameplay, the newest being Resident Evil Requiem and Call of Duty: Modern Warfare 4.

**[See the full compatibility list](docs/compatibility.md)** for every game's status, best frame rate and known problems.

Captured from PriSm5's own game window. Click a game to see how far it gets, its speed and its known problems:

<table>
<tr>
<td align="center"><a href="docs/compatibility.md#demons-souls"><img src="docs/images/games/demons-souls-1.jpg" alt="Demon's Souls running in PriSm5" width="400"></a><br><b><a href="docs/compatibility.md#demons-souls">Demon's Souls</a></b><br>60 fps</td>
<td align="center"><a href="docs/compatibility.md#god-of-war-sons-of-sparta"><img src="docs/images/games/god-of-war-sons-of-sparta-1.jpg" alt="God of War Sons of Sparta running in PriSm5" width="400"></a><br><b><a href="docs/compatibility.md#god-of-war-sons-of-sparta">God of War Sons of Sparta</a></b><br>60 fps</td>
</tr>
<tr>
<td align="center"><a href="docs/compatibility.md#star-wars-galactic-racer"><img src="docs/images/games/galactic-racer-1.jpg" alt="STAR WARS: Galactic Racer running in PriSm5" width="400"></a><br><b><a href="docs/compatibility.md#star-wars-galactic-racer">STAR WARS: Galactic Racer</a></b><br>48 to 55 fps</td>
<td align="center"><a href="docs/compatibility.md#astro-bot"><img src="docs/images/games/astro-bot-1.jpg" alt="Astro Bot running in PriSm5" width="400"></a><br><b><a href="docs/compatibility.md#astro-bot">Astro Bot</a></b><br>36 to 60 fps</td>
</tr>
<tr>
<td align="center"><a href="docs/compatibility.md#nba-2k27"><img src="docs/images/games/nba-2k27-1.jpg" alt="NBA 2K27 running in PriSm5" width="400"></a><br><b><a href="docs/compatibility.md#nba-2k27">NBA 2K27</a></b><br>27 to 42 fps</td>
<td align="center"><a href="docs/compatibility.md#madden-nfl-27"><img src="docs/images/games/madden-nfl-27-1.jpg" alt="Madden NFL 27 running in PriSm5" width="400"></a><br><b><a href="docs/compatibility.md#madden-nfl-27">Madden NFL 27</a></b><br>40 to 50 fps</td>
</tr>
<tr>
<td align="center"><a href="docs/compatibility.md#resident-evil-requiem"><img src="docs/images/games/resident-evil-requiem-1.jpg" alt="Resident Evil Requiem running in PriSm5" width="400"></a><br><b><a href="docs/compatibility.md#resident-evil-requiem">Resident Evil Requiem</a></b><br>new: about 11 fps on an M4 Max Mac</td>
<td align="center"><a href="docs/compatibility.md#call-of-duty-modern-warfare-4"><img src="docs/images/games/call-of-duty-modern-warfare-4-1.jpg" alt="Call of Duty: Modern Warfare 4 running in PriSm5" width="400"></a><br><b><a href="docs/compatibility.md#call-of-duty-modern-warfare-4">Call of Duty: Modern Warfare 4</a></b><br>new: menus work, the first mission has heavy picture faults</td>
</tr>
<tr>
<td align="center"><a href="docs/compatibility.md#gran-turismo-7"><img src="docs/images/games/gran-turismo-7-1.jpg" alt="Gran Turismo 7 running in PriSm5" width="400"></a><br><b><a href="docs/compatibility.md#gran-turismo-7">Gran Turismo 7</a></b><br>25 to 34 fps</td>
<td align="center"><a href="docs/compatibility.md#ghost-of-yōtei"><img src="docs/images/games/ghost-of-yotei-2.jpg" alt="Ghost of Yōtei running in PriSm5" width="400"></a><br><b><a href="docs/compatibility.md#ghost-of-yōtei">Ghost of Yōtei</a></b><br>about 14 fps, opening only</td>
</tr>
<tr>
<td align="center"><a href="docs/compatibility.md#ratchet--clank-rift-apart"><img src="docs/images/games/ratchet-and-clank-1.jpg" alt="Ratchet &amp; Clank: Rift Apart running in PriSm5" width="400"></a><br><b><a href="docs/compatibility.md#ratchet--clank-rift-apart">Ratchet &amp; Clank: Rift Apart</a></b><br>about 33 fps</td>
<td align="center"><a href="docs/compatibility.md#marvels-wolverine"><img src="docs/images/games/wolverine-3.jpg" alt="Marvel's Wolverine running in PriSm5" width="400"></a><br><b><a href="docs/compatibility.md#marvels-wolverine">Marvel's Wolverine</a></b><br>about 16 fps</td>
</tr>
<tr>
<td align="center"><a href="docs/compatibility.md#marvels-spider-man-2"><img src="docs/images/games/spider-man-2-1.jpg" alt="Marvel's Spider-Man 2 running in PriSm5" width="400"></a><br><b><a href="docs/compatibility.md#marvels-spider-man-2">Marvel's Spider-Man 2</a></b><br>about 18 fps</td>
<td align="center"><a href="docs/compatibility.md#grand-theft-auto-vi"><img src="docs/images/games/gta-6-1.jpg" alt="Grand Theft Auto VI running in PriSm5" width="400"></a><br><b><a href="docs/compatibility.md#grand-theft-auto-vi">Grand Theft Auto VI</a></b><br>12 to 15 fps</td>
</tr>
<tr>
<td align="center"><a href="docs/compatibility.md#silent-hill-the-short-message"><img src="docs/images/games/silent-hill-short-message-1.jpg" alt="SILENT HILL: The Short Message running in PriSm5" width="400"></a><br><b><a href="docs/compatibility.md#silent-hill-the-short-message">SILENT HILL: The Short Message</a></b><br>14 to 39 fps</td>
<td align="center"><a href="docs/compatibility.md#saros"><img src="docs/images/games/saros-1.jpg" alt="SAROS running in PriSm5" width="400"></a><br><b><a href="docs/compatibility.md#saros">SAROS</a></b><br>menus and opening films</td>
</tr>
</table>

The speeds are the latest we measured, on a Ryzen 7 9800X3D with a Radeon RX 9070 XT unless a Mac is named, and only for the scenes we tested. The pictures are single moments, not a promise of how a whole game looks or runs: several of these games are still slow or have picture faults. Gran Turismo 7, Ghost of Yōtei, Resident Evil Requiem and Call of Duty: Modern Warfare 4 need a build newer than 0.2.2 (the app's Developer channel). Marvel's Spider-Man 2, SILENT HILL: The Short Message and SAROS are shown on development builds that are ahead of `main`.

The [GPU coverage page](docs/gpu-coverage.md) shows which of the PS5's GPU instructions and features PriSm5 handles.

Only Demon's Souls has a profile of its own so far, and most of these games have been tested mainly on Linux. Any other PS5 game can be chosen too: like them, it runs on the shared layer alone, with no fixes of its own, and the app says it is untested. A game gets a profile (its title ids, its tested version and any fixes it needs) once it has been dumped and played.

### Which games first

We work first on PS5 exclusives and the biggest titles. As of December 2026, Demon's Souls, Astro Bot, Marvel's Wolverine, Ghost of Yōtei, SAROS, God of War Sons of Sparta and Gran Turismo 7 have no official PC version, and Grand Theft Auto VI is out on consoles only so far. These games can't be had on a PC any other official way. They also use much of what makes the console special: ray tracing, the GPU's own instructions, its sound and its video decoding. The fixes they need go into the shared layer where possible, so they carry over to other games.

It is an order of work, not a limit. Galactic Racer, Ratchet & Clank: Rift Apart, Marvel's Spider-Man 2 and Madden NFL 27 also have PC versions, and their PS5 releases are tested here too. Sports and racing games are part of the list because they use the console differently from action games, and each one shows us something new to fix.

PriSm5 is not affiliated with, endorsed or sponsored by Sony Interactive Entertainment or any game's developer, publisher or other rights holder. Game names are trademarks of their owners.

## Platform status

Linux leads, and Windows shares its Vulkan engine. The Mac has an engine of its own. From furthest along:

| Platform | Graphics | Status |
|---|---|---|
| Linux (x86-64) | Vulkan | Furthest along: the main platform of PriSm5's own work |
| Windows (x86-64) | Vulkan | The same engine as Linux, built from every change to `main`. Tested on a Radeon RX 9070 XT with Demon's Souls, Astro Bot, Galactic Racer, NBA 2K27 and Madden NFL 27 |
| macOS (Apple silicon) | Metal | Experimental, and making steady progress: Demon's Souls plays at low frame rates; Astro Bot, Madden NFL 27 and Resident Evil Requiem reach gameplay |

### Graphics cards

PriSm5 is developed and tested mainly on AMD Radeon cards: an RX 9070 XT (RDNA 4) and a Radeon 8060S (RDNA 3.5), on Linux with Mesa's RADV driver. A user has also [reported](https://github.com/andrewrduncan/PriSm5/pull/1) on an RX 6700 XT with 12 GB (RDNA 2, Fedora 45): Demon's Souls ran at 33 to 35 fps without frame generation, then stopped after about 19 minutes, out of graphics memory (2026-12-18). In a simulation of an 8 GB card in a PC with 16 GB of memory its picture was badly broken (2026-12-19). A fix for the simulated memory limit has been included since the 0.1.0 release. It still needs testing on a real card with 12 GB or less. The figures on this page come from our two cards unless they say otherwise.

**NVIDIA and Intel cards have not been tested with PriSm5's current work.** Earlier builds ran Demon's Souls on NVIDIA cards, but much has changed since. Other cards should run through Vulkan, but expect bugs and lower speed. Two things cost more there: the PS5's groups of 64 shader lanes are emulated where a card works in groups of 32, and ray tracing is done in shader arithmetic (the patched driver for the card's own ray tests, still in development, is for AMD only).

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

- Frame rate in busy areas. Uncapped at 4K on a Ryzen 7 9800X3D with a Radeon RX 9070 XT (RADV), Demon's Souls has run at up to 88 fps, and STAR WARS: Galactic Racer races at about 48 to 55 fps; other games' figures are in the [compatibility list](docs/compatibility.md).
- Stutter: short freezes, at worst over two seconds, where a game builds many large images at once with video memory nearly full (a crash or a camera cut in Galactic Racer), and at level loads. Galactic Racer now sends fewer large images to the card again at such moments, which has not removed the freezes. A track driven for the first time also stutters, most of all in its first lap, while its shaders are translated and compiled; they are kept for later runs. Wolverine shows a black screen for up to half a minute in its first run for the same reason.
- Memory: games with large data (Demon's Souls) use 2 to 3 GB more than before 2026-12-17, made ready ahead so that loads stutter less.
- Graphical glitches: faint flicker in places, a rare white-out at the start of a race in Galactic Racer, missing effects in the newer games.
- Audio dropouts in long sessions. Where a game runs slowly the sound now has far fewer gaps (Wolverine); in one long run there it stopped altogether.

### Windows (Vulkan)

Windows uses the same Vulkan engine as Linux, so what is fixed for one should carry over to the other. It has NVIDIA DLSS, AMD FSR and Intel XeSS, HDR, Windows Sonic and Dolby Atmos for Headphones, and DualSense support without Steam Input. CI builds it from every change. Since 2026-12-23 we also test it on a PC with a Radeon RX 9070 XT: Galactic Racer ran at about 53 fps there and Madden NFL 27 at 40 to 50 (2026-12-26). NVIDIA and Intel cards have not been tested with current builds. A red flash can appear in Galactic Racer's opening flight ([#27](https://github.com/andrewrduncan/PriSm5/issues/27)).

### macOS (Metal): experimental

The Mac version is built around two pieces of its own:

- **Native recompilation, no Rosetta.** A PS5 game is x86-64 code. PriSm5 translates it into ARM code on your Mac, from your own copy, and keeps the result for the next start. PriSm5 itself is a native Apple silicon app.
- **A custom Metal engine.** Graphics go straight to Metal, with no MoltenVK in between, and with MetalFX upscaling and frame generation.

Demon's Souls plays, and Astro Bot, Madden NFL 27 and Resident Evil Requiem reach gameplay on an M4 Mac (2026-12-26). It is still experimental:

- Frame rates are low. Demon's Souls ran at about 25 fps at 2560x1440 on an M4 Max, measured on 2026-12-13 with the older Rosetta build. With the native build, Astro Bot's desert runs at 36 to 38 fps and Resident Evil Requiem's street at about 11 (2026-12-26, M4 Max).
- Madden NFL 27 loses the graphics device after some minutes of play.
- The PS5's GPU is an AMD design whose commands map closely onto Vulkan. Metal works differently, most of all in how separate GPU queues wait for each other, so more of the work has to be done anew there.

PriSm5 has run natively on Apple silicon since the 0.1.0 release. The Astro Bot and Madden NFL 27 results above come from a build made after 0.1.0.

## Features

What PriSm5 has so far. Most of it was made and tested with Demon's Souls; how much of it another game can use varies.

- No CPU emulation on Windows and Linux: the game's own x86-64 code runs directly on your processor. On a Mac it is recompiled to run natively.
- The port's settings (window, resolution, upscaler and the rest) live outside the game: in [the PriSm5 app](docs/prism5-os.md), and in the Advanced Settings panel of the game's window (the controller's PS / Guide button), which changes them while you play ([settings](docs/settings.md)). The game's own menus are left as they are ([content policy](docs/content-policy.md)).
- Windowed, borderless or exclusive fullscreen with a choice of monitor, resolution and refresh rate.
- 16:9 and 16:10 without stretching. A wider screen shows 16:9 with bars at the sides.
- HDR output through the game's own HDR mode.
- Upscalers fed the game's own motion vectors and jitter: NVIDIA DLSS, AMD FSR and Intel XeSS on Windows and MetalFX on macOS (Linux has none yet; it has FSR3 frame generation): upscaling to your screen's resolution (Quality, Balanced, Performance, Ultra Performance) or anti-aliasing at it (Native AA). DLSS needs NVIDIA's DLSS file, which PriSm5 can download for you.
- Every language of the game's releases, Thai, Korean and Chinese included.
- Render scale, sharpening, geometry detail, shadow distance, texture filtering, bloom and vignette.
- A frame rate limit of 30, 60, uncapped or automatic (60 where your machine holds it, else 30). The game is meant to keep its normal speed at any frame rate.
- On Windows, a performance overlay with the frame rate, its 1% and 0.1% lows, and the CPU, GPU and memory use (Linux and macOS: to come).
- Frame pacing meant to stay even at any refresh rate, with G-SYNC and FreeSync.
- Xbox and PlayStation controllers. The game shows its own PlayStation button prompts. On Windows a DualSense works directly over USB or Bluetooth, without Steam Input.
- 5.1 and 7.1 sound, and headphone output of the game's 3D sound (on Windows also through Windows Sonic or Dolby Atmos for Headphones).
- Trophies recorded as achievements.
- [The PriSm5 app](docs/prism5-os.md) on Windows, Linux and macOS: your games as tiles, made for a controller. It checks each game's files, installs a game as an app of your computer, adds it to Steam with its art, sets the display before the game starts, prepares the shaders ahead, and backs up, restores and imports saves.
- The game can also be one .zar archive, about two thirds of the folder's size and read in place. PriSm5 makes one from your game folder ([what you trade](docs/install.md#save-disk-space-with-a-zar-archive)).
- A debug (fake) PS5 package (.pkg) of a game is read in place too, and PriSm5 converts one into a .zar. Retail packages and patch images are not supported.

## Performance

Each platform's current figures are in [Platform status](#platform-status). The processor's single-core speed matters most.

Shader preparation happens once: a game's **Prepare shaders** in PriSm5 compiles its shaders in the background, and on Linux and macOS it can also play the game's levels by itself, hidden and silent, to learn the rest (about an hour on a fast PC, longer on others). After a graphics driver or port update it only compiles them again, without the self-play.

## Known issues

On all platforms:

- A full playthrough has not been tested.
- Online features are not available. The game plays offline.
- Shaders the preparation did not meet (rare effects, spells) still compile on first sight, and a level's first arrival can pause briefly.

On Windows (from earlier builds, not yet retested):

- In a window on a 144 or 165 Hz screen the game shows an even 48 or 55 fps. Borderless or fullscreen with G-SYNC or FreeSync, or a 120 Hz screen, gives 60 ([more](docs/settings.md#frame-rate-and-refresh-rate)).
- Intel graphics cards and 16 GB of memory have not been tested.

On macOS:

- macOS support is experimental (see [macOS (Metal)](#macos-metal-experimental)).
- Madden NFL 27 loses the graphics device after some minutes of play.

See [all known issues](docs/known-issues.md). Found a bug? Here is [how to report a bug](docs/report-a-bug.md).

## Roadmap

Goals, roughly in order. They are aims, not promises or dates.

- A steady 60 fps everywhere, the busiest places included, then higher frame rates for high-refresh screens.
- Shorter shader preparation, then none. Shaders get compiled in the background while you play, without stutter.
- Linux first: every game running, a steady frame rate in the busiest places, no graphical glitches, and testing on more graphics cards.
- macOS (experimental): more games in play with the native build, then playable frame rates on Apple silicon.
- Windows: testing on more graphics cards, and signed PriSm5 releases.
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

## Thank you

To the projects that inspired PriSm5 and helped guide its progress by example: [Regaliant](https://github.com/SulphurS16/Regaliant) by SulphurS16 and its contributors, where PriSm5 started out before it was rebuilt, [KytyPS5](https://github.com/KytyPS5/KytyPS5) and [AnyPS5](https://github.com/boykopovar/AnyPS5).

Please don't share game files, keys, decrypted files or download links in this project's issues or on the [Discord](https://discord.gg/f5nU8nqPpE).
