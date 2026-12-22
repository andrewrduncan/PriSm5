# Compatibility

[Back to the main page](../README.md)

The games PriSm5 is being worked on with, and how far each one gets. Last updated 2026-12-19.

You need your own games: PriSm5 contains no game data, and it decrypts nothing ([install guide](install.md)).

## What the status words mean

| Status | Meaning |
|---|---|
| **Playable** | You can start it, play its levels and resume saves. It has known problems, and a full playthrough has not been tested. |
| **In game** | It reaches gameplay. Only a short stretch has been tested, or problems get in the way of normal play. |
| **Menus** | Menus, setup screens or cutscenes work. Gameplay has not been reached. |
| **Boots** | It starts and shows a picture, but no working menu. |

## What this list is based on

Runs on the project's own test machines: their screenshots, logs and commit notes. Most were short scripted runs, not long play sessions. A run counts only for the scene it reached. The date is the day of the last check that backs the status, and older problems may have been fixed or changed since.

Test machines:

- **RX 9070 XT**: Ryzen 7 9800X3D with a Radeon RX 9070 XT, Linux (RADV).
- **Radeon 8060S**: Ryzen AI Max+ 395 with its built-in Radeon 8060S, Linux (RADV).
- **M4 Max**: Apple M4 Max, macOS (Metal).

A frame rate belongs to its machine and scene. Don't compare it with another row's. **Best fps** is the best one measured in the scene named, averaged over at least several seconds; the picture is 4K unless noted, though some games draw at a lower size and scale up themselves.

The screenshots are captures of PriSm5's own game window.

## Games

| Game | Title ID | Version | Status | Last check | Machine | Best fps |
|---|---|---|---|---|---|---|
| [Demon's Souls](#demons-souls) | PPSA01341, PPSA01342 | 01.007.000 | **Playable** | 2026-12-17 | Radeon 8060S, RX 9070 XT, M4 Max | 88 with the limit off, 60 with it on (RX 9070 XT) |
| [God of War Sons of Sparta](#god-of-war-sons-of-sparta) | PPSA28997 | 01.008.001 | **In game** | 2026-12-17 | RX 9070 XT, Radeon 8060S | 60, the game's limit (RX 9070 XT, Radeon 8060S) |
| [STAR WARS: Galactic Racer](#star-wars-galactic-racer) | PPSA28416 | 01.003.001 | **In game** | 2026-12-17 | RX 9070 XT, Radeon 8060S | 60 parked, the game's limit; about 48 driving (RX 9070 XT) |
| [Astro Bot](#astro-bot) | PPSA21567 | 01.019.000 | **In game** | 2026-12-16 | RX 9070 XT | 60, opening scenes (RX 9070 XT) |
| [Ratchet & Clank: Rift Apart](#ratchet--clank-rift-apart) | PPSA01474 | 01.005.003 | **In game** | 2026-12-16 | RX 9070 XT | About 25, city street (RX 9070 XT) |
| [Marvel's Wolverine](#marvels-wolverine) | PPSA03671 | 01.001.005 | **In game** | 2026-12-17 | RX 9070 XT, Radeon 8060S | 14, Trask Outpost (RX 9070 XT) |
| [Grand Theft Auto VI](#grand-theft-auto-vi) | PPSA38500 | 01.002.001 | **In game** | 2026-12-19 | RX 9070 XT | With ray tracing, on a development branch: about 12 at the cell window, up to 15 moving around in the cell (RX 9070 XT) |
| [Ghost of Yōtei](#ghost-of-yōtei) | PPSA26344 | 02.002.000 | **Menus** | 2026-12-17 | Radeon 8060S | Up to 6, opening cutscene (Radeon 8060S) |
| [SAROS](#saros) | PPSA07631 | 01.005.002 | **Menus** | 2026-12-18 | RX 9070 XT | 60, language screen (RX 9070 XT) |

Any other PS5 game can be chosen, but it is untested.

## Details

### Demon's Souls

<img src="images/games/demons-souls-1.jpg" alt="Demon's Souls: the start of the Outpost Passage" width="400"> <img src="images/games/demons-souls-2.jpg" alt="Demon's Souls: a fighter by a wooden door in the passage" width="400">

- **How far it gets:** gameplay, with saves resumed. It is the only game with a profile of its own.
- **Frame rate:** in the Outpost Passage, 60 fps on the RX 9070 XT (2026-12-16; 57 to 60 read from a .zar archive, 2026-12-17) and about 39 fps on the Radeon 8060S (2026-12-17). With the limit off it reached 88 fps on the RX 9070 XT (2026-12-13). 27.4 fps at 1080p, and 31.5 fps at 720p with MetalFX, on the M4 Max (2026-12-13).
- **Known problems:** a faint flicker in the first level's opening tunnel, now rare (RX 9070 XT, 2026-12-17). More are in [known issues](known-issues.md).
- **Memory:** the picture corruption seen with a simulated 8 GB graphics memory limit in v0.3.0 is fixed in `main` (`1f162087`). Two short gameplay runs passed at that limit; a third lost the graphics device. One 26-minute run passed with 11,800 MiB graphics memory and 15,900 MiB host graphics memory caps (2026-12-19). A real card at those limits has yet to be tested.
- **Builds:** `de726066` (Radeon 8060S), `8f8de606` (RX 9070 XT), `bb4ae772` (M4 Max).
- **Windows:** inherited from Regaliant. PriSm5's own changes have not been tested on Windows hardware.

### God of War Sons of Sparta

<img src="images/games/god-of-war-sons-of-sparta-1.jpg" alt="God of War Sons of Sparta: the fight with the Cyclops" width="400"> <img src="images/games/god-of-war-sons-of-sparta-2.jpg" alt="God of War Sons of Sparta: the title screen" width="400">

- **How far it gets:** from boot through the logos, title, save and difficulty menus and the opening scene to the fight with the Cyclops. Scripted button presses drove the runs. Nothing after that fight has been tested.
- **Frame rate:** a steady 60 fps from boot to the fight on the RX 9070 XT (2026-12-16), and 60 fps in the fight on the Radeon 8060S (2026-12-17).
- **Known problems:** the log reports graphics command buffers running out of space. No damage was seen in the screenshots, and the cause has not been looked into.
- **Builds:** `5e5bdd99` (RX 9070 XT), `de726066` (Radeon 8060S).

### STAR WARS: Galactic Racer

<img src="images/games/galactic-racer-1.jpg" alt="Galactic Racer: a speeder bike in an Arcade time trial" width="400"> <img src="images/games/galactic-racer-2.jpg" alt="Galactic Racer: an Arcade time trial on Jakku" width="400">

- **How far it gets:** the opening movies, the menus and races, which can be driven with a controller. Most tests drive the first lap of one track; every track open in Arcade was driven by hand on 2026-12-17, with a newer development build.
- **Frame rate:** on the RX 9070 XT, about 45 to 48 fps while driving at full throttle, and the game's own limit of 60 with the car parked (2026-12-17). The day before it ran at 9 to 15 fps there. About 20 fps parked on the Radeon 8060S (2026-12-16, not measured since). The game picks its own render size: the race was drawn at 1280x720 and scaled to 4K by the game.
- **Memory:** a simulated 8 GB graphics memory and 8,000 MiB host graphics memory limit produced black frames and broken races (2026-12-19). A fix is still being worked on.
- **Known problems:** short freezes, in some runs over a second, where the view cuts: a crash, and the start of a race; up to three seconds while a race loads or ends. A track driven for the first time stutters through its first lap while its shaders are translated (13 fps over the worst half minute, 2026-12-17), and less after it. The game now takes itself as fully installed, so the campaign is open in its menu (2026-12-17); it has not been played yet. In a few runs the picture turns white at the start of the race and stays so; the cause is not known. After a crash the car shows as a coarse grid of dots instead of a smooth fade. Digits of the speed display are missing at times. The flicker of shadows and lights seen until 2026-12-16 is mostly gone.
- **Builds:** `82eb611c` and a development build on top of `ff4d293c` (RX 9070 XT), `132ca7c2` (Radeon 8060S).

### Astro Bot

- **How far it gets:** title screen, opening scenes and the first steps on the crash-site desert (2026-12-12). A check on 2026-12-16 ran two minutes into the opening scenes without errors.
- **Frame rate:** 45 to 60 fps from the title through the opening scenes on the RX 9070 XT (2026-12-16).
- **Known problems, as of 2026-12-12 and not checked since:** a black sky in the desert, crashes in some runs, and no way found past the rock wall after the first walk. Ray tracing has been added since, but its effect in this game has not been checked ([GPU coverage](gpu-coverage.md#hardware-features)).
- **Builds:** `5e5bdd99` (2026-12-16), `48cd06c7` (2026-12-13).
- **macOS:** does not run yet (2026-12-22, M4 Max, native arm64 build). Its code now translates: the translation passed the recompiler's 128 MiB branch reach and needed F16C `vcvtps2ph`, and both are fixed. The blocker is memory layout. The PS5's C library maps its heap at fixed addresses from 12 GiB, where a native macOS process has the system library cache (about 11.8 to 13.4 GiB). With those maps moved (`DS_FIXED_MOVE=1`, an experiment), the game loads data and then reads a bad index in a worker thread. The likely cause is code that reaches the heap by its fixed address. A general fix would place guest memory at an offset from host addresses ([why](../README.md#known-issues)).

### Ratchet & Clank: Rift Apart

- **How far it gets:** title screen, save slot menu and, from a save, gameplay in a city street, where the character walks and jumps (2026-12-16; runs of 160 seconds).
- **Frame rate:** about 21 to 25 fps in that street on the RX 9070 XT, with ray tracing running (2026-12-16). The fault that cut an early update of the ray tracing tree short in some runs is fixed.
- **Known problems:** the character can fall through floors and walk through stairs; the cause is not known. Loading can stall: 15 and 35 seconds in two runs on 2026-12-16, while textures were created. Characters and the ground are far too dark. The large stretched triangles seen over the city in some builds are fixed (2026-12-16). Ray traced reflections stay empty, because their material shaders are not called yet ([GPU coverage](gpu-coverage.md#hardware-features)). The boot movies showed as plain green; the same fault was fixed for Marvel's Wolverine, and this game has not been checked since. Some menu sounds are silent, because their audio layout is not decoded yet (2026-12-13). A buzz in the sound was being worked on on 2026-12-15 and is not confirmed fixed.
- **Build:** `5e5bdd99`.

### Marvel's Wolverine

<img src="images/games/wolverine-1.jpg" alt="Marvel's Wolverine: the start of Trask Outpost" width="400"> <img src="images/games/wolverine-2.jpg" alt="Marvel's Wolverine: fire at Trask Outpost" width="400">

- **How far it gets:** the title screen, menus, the intro and free play at Trask Outpost, with a fight of two minutes (2026-12-16). It was read from a .zar archive throughout.
- **Frame rate:** about 5 fps on the Radeon 8060S, and 11 to 12.5 on the RX 9070 XT standing at the start of Trask Outpost (2026-12-17; 7.6 to 7.9 the same morning, 3 to 6 before that), then 14.4 with a change later that day (`5998c3f6`). Fights with many enemies and explosions are slower. In a first run the screen stays black for up to half a minute at a time while shaders are translated and compiled.
- **Known problems:** the sound stopped for good after about 145 seconds in one run; the cause is not known. Its gaps while the frame rate is low are nearly gone (0.6 seconds of the first two minutes, 10 before; 2026-12-17). Some plants may be missing: a vertex program that bends foliage writes to one of several images, which is not supported yet. Single frames of the boot movies are still green. Sound in Vorbis is silent, because it is not decoded yet. Scenes with the picture blurred show the seams of their tiles and small black squares. The longest ray tracing programs lost the graphics card in 10 of 13 runs until they were made to check the addresses they read (2026-12-16); the cause is not known, and a freeze around the title screen was still seen in some runs after that.
- **Builds:** `de726066`, `29ef23c7`, `7a7b95eb`, `5b2dc40d`, `9d9eb5dc`.

### Grand Theft Auto VI

<img src="images/games/gta-6-1.jpg" alt="Grand Theft Auto VI: the prison corridor, with ray tracing" width="400"> <img src="images/games/gta-6-2.jpg" alt="Grand Theft Auto VI: the cell window, with ray tracing" width="400"> <img src="images/games/gta-6-3.jpg" alt="Grand Theft Auto VI: a boat on open water, with ray tracing" width="400">

The support is in `main` and in version 0.3.0. Its speed, pictures and checks below are from a development branch that is ahead of both, which have not been measured with this game themselves.

- **How far it gets:** the intro video, the start screen, the pause menu and settings, the opening cutscenes and gameplay in the prison opening: the cell, the corridor and the common room. One run, driven by hand with ray tracing off, went on through the office cutscene into the next chapter's outdoor cutscenes (2026-12-19). Nothing after that has been tested.
- **Ray tracing:** the game is built around it for its lighting, so it is on by default in the development branch. On AMD it uses the card's own ray tests through a patched RADV driver; other Vulkan devices do the same tests with ordinary shader arithmetic, which is slower.
- **Setting it needs:** start it with `DS_GTA_SLOT_FIX=1` in the environment. Without it the game crashed shortly after its title screen in 3 of 8 runs (2026-12-18). The setting edits a few bytes of the game's code in memory, so it is off by default.
- **Frame rate:** on the RX 9070 XT with ray tracing on, about 12 fps standing at the cell window (10.8 with PriSm5's GPU profiling on), up to 15 while moving around in the cell and about 10 in the corridor (2026-12-19). With it off, 13 to 17 fps at the window. The picture is 3840x2160, drawn by the game at 2560x1440. The intro video and start screen run at 30.
- **Known problems:** it is slow throughout. The opening cutscenes run at 1 to 5 fps while shaders are compiled, and parts of a scene can arrive late: the bar's room was missing for the first seconds of its cutscene. The first start with a new build or graphics driver compiles for minutes. When graphics memory runs short the world can turn black with only the on-screen display left; it was seen on the 16 GB RX 9070 XT, and pausing the game brought the picture back. A memory-budget fix is in `main` (`c8d218a1`, 2026-12-19). It passed the four-game regression suite on the Radeon 8060S; the GTA VI case still needs confirmation on that build. With ray tracing on, the common room is dark apart from its lit walls; whether that is right is not known. With it off, eyes glow white, windows glow orange and floors show blotches; with it on, these are gone in the scenes compared (2026-12-19). The outdoor scenes have not been checked with it on.
- **Builds:** development builds of 2026-12-18 and 2026-12-19.

### Ghost of Yōtei

<img src="images/games/ghost-of-yotei-1.jpg" alt="Ghost of Yōtei: the brightness screen" width="400">

- **How far it gets:** the boot movies, the brightness screen, the difficulty and graphics setup screens, and the opening cutscene, whose characters and scenery now have their right shapes. It ran for 300 seconds without losing the graphics card. The title menu has not been reached. A crash at the start, over a sound stream whose header names a layout the decoder does not know, is fixed (2026-12-17).
- **Frame rate:** 1 to 6 fps in the opening cutscene on the Radeon 8060S (2026-12-16). Three runs of 137 seconds on 2026-12-17 reached the opening cutscene with no errors, at 2 to 3 fps.
- **Known problems:** the sky is black, the mountains are flat grey, and the characters are only partly lit. Tessellated geometry is skipped, and five shader programs are refused. Some runs freeze for good in the opening cutscene (about one run in nine: 5 of 45 on 2026-12-17, with older and newer builds alike): the game waits for one of its own jobs that never finishes, and the cause is not known.
- **Builds:** `29ef23c7`; the graphics notes are from `df0305da` (a development commit). It needs its base edition marked as owned in its options in the PriSm5 app ([Linux guide](linux.md)).

### SAROS

<img src="images/games/saros-1.jpg" alt="SAROS: a frame of the logo movie" width="400">

- **How far it gets:** the language screen, the Sony and SAROS logo movie, and the in-game pause menu (Resume, Settings, Tutorials, Credits, Photo Mode, Game Slots). Gameplay has not been reached.
- **Frame rate:** 60 fps at the language screen and about 26 fps while movies play, on the RX 9070 XT (2026-12-18).
- **Known problems:**
  - The 4K opening cinematic stays black. The game waits for the movie frame that matches its clock, and the software H.264 decoder manages about 40 of the movie's 60 frames a second, so the cinematic is skipped when it ends. The logo movie plays at about half speed for the same reason. A hardware decoder is in progress.
  - Some sounds are missing: an ATRAC9 stream whose header names channel layout 7, and Vorbis streams, are not decoded yet.
  - One shader instruction encoding is not translated yet.
- **Builds:** `f453a958`.

## Tell us about a game

Open a [compatibility report](https://github.com/andrewrduncan/PriSm5/issues/new?template=compatibility_report.yml), also when everything works. For a fault, see [how to report a bug](report-a-bug.md). Please don't share game files, keys or download links.
