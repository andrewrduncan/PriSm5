# Compatibility

[Back to the main page](../README.md)

The games PriSm5 is being worked on with, and how far each one gets. Last updated 2026-12-23.

You need your own games: PriSm5 contains no game data, and it decrypts nothing ([install guide](install.md)).

## What the status words mean

| Status | Meaning |
|---|---|
| **Playable** | It can be played with a controller, at or getting close to its full speed on our fastest test machine. It has known problems, and a full playthrough has not been tested. |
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

**Development builds.** Games marked † were tested on development builds that are ahead of `main` and the current release. Their fixes reach `main` once they have been checked against the other games, so until then these games may not get as far for you.

## Games

| Game | Title ID | Version | Status | Last check | Machine | Best fps |
|---|---|---|---|---|---|---|
| [Demon's Souls](#demons-souls) | PPSA01341, PPSA01342 | 01.007.000 | **Playable** | 2026-12-23 | Radeon 8060S, RX 9070 XT, M4 Max | 88 with the limit off, 60 with it on (RX 9070 XT) |
| [God of War Sons of Sparta](#god-of-war-sons-of-sparta) | PPSA28997 | 01.008.001 | **Playable** | 2026-12-17 | RX 9070 XT, Radeon 8060S | 60, the game's limit (RX 9070 XT, Radeon 8060S) |
| [STAR WARS: Galactic Racer](#star-wars-galactic-racer) | PPSA28416 | 01.003.001 | **Playable** | 2026-12-17 | RX 9070 XT, Radeon 8060S | 60 parked, the game's limit; about 48 driving (RX 9070 XT) |
| [Astro Bot](#astro-bot) | PPSA21567 | 01.019.000 | **Playable** | 2026-12-23 | RX 9070 XT | 60, opening scenes; 34 to 39 in Sky Garden (RX 9070 XT) |
| [Ratchet & Clank: Rift Apart](#ratchet--clank-rift-apart) | PPSA01474 | 01.005.003 | **In game** | 2026-12-23 | RX 9070 XT | About 32, city street (RX 9070 XT) |
| [Marvel's Wolverine](#marvels-wolverine) | PPSA03671 | 01.001.005 | **In game** | 2026-12-23 | RX 9070 XT, Radeon 8060S | About 15, Trask Outpost (RX 9070 XT) |
| [Grand Theft Auto VI](#grand-theft-auto-vi) | PPSA38500 | 01.002.001 | **In game** | 2026-12-23 | RX 9070 XT | With ray tracing, on a development build: about 12 at the cell window, up to 15 moving around in the cell (RX 9070 XT) |
| [Madden NFL 27](#madden-nfl-27) † | PPSA32904 | 01.007.000 | **In game** | 2026-12-23 | Radeon 8060S | 24 to 44 in play (Radeon 8060S) |
| [Gran Turismo 7](#gran-turismo-7) † | PPSA01317 | 01.710.000 | **In game** | 2026-12-23 | RX 9070 XT | About 31, driving in Music Rally (RX 9070 XT) |
| [SILENT HILL: The Short Message](#silent-hill-the-short-message) † | PPSA10112 | 01.000.001 | **In game** | 2026-12-23 | RX 9070 XT, Radeon 8060S | About 39, first room, with a setting still being tested; about 14 without it (RX 9070 XT) |
| [Marvel's Spider-Man 2](#marvels-spider-man-2) † | PPSA08338 | 01.005.001 | **In game** | 2026-12-23 | RX 9070 XT | About 18, street (RX 9070 XT) |
| [NBA 2K27](#nba-2k27) † | PPSA35889 | 01.007.000 | **In game** | 2026-12-23 | Radeon 8060S | 6 to 10 in play (Radeon 8060S) |
| [Ghost of Yōtei](#ghost-of-yōtei) † | PPSA26344 | 02.002.000 | **Menus** | 2026-12-23 | RX 9070 XT, Radeon 8060S | About 14, opening scenes (RX 9070 XT) |
| [SAROS](#saros) † | PPSA07631 | 01.005.002 | **Menus** | 2026-12-23 | RX 9070 XT | 60, language screen (RX 9070 XT) |

Any other PS5 game can be chosen, but it is untested.

## Details

### Demon's Souls

<img src="images/games/demons-souls-1.jpg" alt="Demon's Souls: the start of the Outpost Passage" width="400"> <img src="images/games/demons-souls-2.jpg" alt="Demon's Souls: a fighter by a wooden door in the passage" width="400">

- **How far it gets:** gameplay, with saves resumed. It is the only game with a profile of its own.
- **Frame rate:** in the Outpost Passage, 60 fps on the RX 9070 XT (2026-12-16, and again on 2026-12-23; 57 to 60 read from a .zar archive, 2026-12-17) and about 39 fps on the Radeon 8060S (2026-12-17). With the limit off it reached 88 fps on the RX 9070 XT (2026-12-13). 27.4 fps at 1080p, and 31.5 fps at 720p with MetalFX, on the M4 Max (2026-12-13).
- **Known problems:** a faint flicker in the first level's opening tunnel, now rare (RX 9070 XT, 2026-12-17). In some launches the plants in the passage are missing. The light in the first tunnel spreads wider than on a PS5. The graphics card was lost at the game's start in rare runs; the cause is not known. More are in [known issues](known-issues.md).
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

<img src="images/games/astro-bot-1.jpg" alt="Astro Bot: flying through Sky Garden" width="400"> <img src="images/games/astro-bot-2.jpg" alt="Astro Bot: choosing Sky Garden on the galaxy map" width="400">

- **How far it gets:** the opening, the crash-site desert, the first level, the galaxy map and the Sky Garden level. The opening and the first levels were played by hand on 2026-12-22, and the picture looked right throughout. Later levels have not been tested.
- **Frame rate:** 45 to 60 fps from the title through the opening scenes on the RX 9070 XT (2026-12-16). In Sky Garden, 34 to 39 fps there (2026-12-23), up from about 25 the day before. The game aims for 60 and slows down with the frame rate, so below 60 it plays slower than on a PS5.
- **Saves:** progress is kept since 2026-12-22 (`12e83f9f`). Before that a finished level was not saved.
- **Known problems:** short hitches now and then.
- **Builds:** `910e1d63` (2026-12-23), `5e5bdd99` (2026-12-16).
- **macOS:** the Mac team has it in game on Apple silicon, with settings of its own (2026-12-22). It has not been measured for this list.

### Ratchet & Clank: Rift Apart

<img src="images/games/ratchet-and-clank-1.jpg" alt="Ratchet & Clank: Rift Apart: Ratchet in a city street" width="400">

- **How far it gets:** title screen, save slot menu and, from a save, gameplay in a city street, where the character walks and jumps.
- **Frame rate:** 29 to 32 fps in that street on the RX 9070 XT, with ray tracing running (2026-12-23), up from 21 to 25 a week earlier.
- **Known problems:** the character can fall through some floors and walk through some stairs; the cause is not known. Some characters and the ground are too dark. Some finely shaped surfaces are left out, because drawing them is still too slow. Version 0.3.0 and `main` before 2026-12-23 could freeze while loading, about 25 seconds in, with too many open files; that is fixed (`1f34632e`). Ray traced reflections stay empty ([GPU coverage](gpu-coverage.md#hardware-features)).
- **Build:** `aa5b925c`, the program that is in `main` as `1f34632e`.

### Marvel's Wolverine

<img src="images/games/wolverine-3.jpg" alt="Marvel's Wolverine: an explosion at Trask Outpost" width="400"> <img src="images/games/wolverine-1.jpg" alt="Marvel's Wolverine: the start of Trask Outpost" width="400"> <img src="images/games/wolverine-2.jpg" alt="Marvel's Wolverine: fire at Trask Outpost" width="400">

- **How far it gets:** the title screen, menus, the intro and free play at Trask Outpost, with a fight of two minutes (2026-12-16). It was read from a .zar archive throughout.
- **Frame rate:** about 5 fps on the Radeon 8060S, and 11 to 12.5 on the RX 9070 XT standing at the start of Trask Outpost (2026-12-17; 7.6 to 7.9 the same morning, 3 to 6 before that), then 14.4 with a change later that day (`5998c3f6`), and 13.7 to 15.2 on 2026-12-23. Fights with many enemies and explosions are slower. In a first run the screen stays black for up to half a minute at a time while shaders are translated and compiled.
- **Known problems:** the sound stopped for good after about 145 seconds in one run (2026-12-16). A crash in the game's sound thread, from its longer echo effects, is fixed (`1f34632e`, 2026-12-23). Its gaps while the frame rate is low are nearly gone (0.6 seconds of the first two minutes, 10 before; 2026-12-17). Some plants may be missing: a vertex program that bends foliage writes to one of several images, which is not supported yet. Single frames of the boot movies are still green. Sound in Vorbis is silent, because it is not decoded yet. Scenes with the picture blurred show the seams of their tiles and small black squares. The longest ray tracing programs lost the graphics card in 10 of 13 runs until they were made to check the addresses they read (2026-12-16); the cause is not known, and a freeze around the title screen was still seen in some runs after that.
- **Builds:** `de726066`, `29ef23c7`, `7a7b95eb`, `5b2dc40d`, `9d9eb5dc`, `aa5b925c`.

### Grand Theft Auto VI

<img src="images/games/gta-6-1.jpg" alt="Grand Theft Auto VI: the prison corridor, with ray tracing" width="400"> <img src="images/games/gta-6-2.jpg" alt="Grand Theft Auto VI: the cell window, with ray tracing" width="400"> <img src="images/games/gta-6-3.jpg" alt="Grand Theft Auto VI: a boat on open water, with ray tracing" width="400">

The support is in `main` and in version 0.3.0. Its speed, pictures and checks below are from a development branch that is ahead of both, which have not been measured with this game themselves.

- **How far it gets:** the intro video, the start screen, the pause menu and settings, the opening cutscenes and gameplay in the prison opening: the cell, the corridor and the common room. One run, driven by hand with ray tracing off, went on through the office cutscene into the next chapter's outdoor cutscenes (2026-12-19). Nothing after that has been tested.
- **Ray tracing:** the game is built around it for its lighting, so it is on by default in the development branch. On AMD it uses the card's own ray tests through a patched RADV driver; other Vulkan devices do the same tests with ordinary shader arithmetic, which is slower.
- **Setting it needs:** start it with `DS_GTA_SLOT_FIX=1` in the environment. Without it the game crashed shortly after its title screen in 3 of 8 runs (2026-12-18). The setting edits a few bytes of the game's code in memory, so it is off by default.
- **Frame rate:** on the RX 9070 XT with ray tracing on, about 12 fps standing at the cell window (10.8 with PriSm5's GPU profiling on), up to 15 while moving around in the cell and about 10 in the corridor (2026-12-19). With it off, 13 to 17 fps at the window. The picture is 3840x2160, drawn by the game at 2560x1440. The intro video and start screen run at 30.
- **Known problems:** it is slow throughout. The opening cutscenes run at 1 to 5 fps while shaders are compiled, and parts of a scene can arrive late: the bar's room was missing for the first seconds of its cutscene. The first start with a new build or graphics driver compiles for minutes. When graphics memory runs short the world can turn black with only the on-screen display left; it was seen on the 16 GB RX 9070 XT, and pausing the game brought the picture back. A memory-budget fix is in `main` (`c8d218a1`, 2026-12-19). It passed the four-game regression suite on the Radeon 8060S; the GTA VI case still needs confirmation on that build. With ray tracing on, the common room is dark apart from its lit walls; whether that is right is not known. With it off, eyes glow white, windows glow orange and floors show blotches; with it on, these are gone in the scenes compared (2026-12-19). The outdoor scenes have not been checked with it on.
- **Latest check:** on 2026-12-23 a development build started it with no shaders stored and reached the office scene and a shore. There the ground and the water were black.
- **Builds:** development builds of 2026-12-18, 2026-12-19 and 2026-12-23.

### Madden NFL 27

<img src="images/games/madden-nfl-27-1.jpg" alt="Madden NFL 27: a snap near the goal line" width="400"> <img src="images/games/madden-nfl-27-2.jpg" alt="Madden NFL 27: the stadium at the end of the first quarter" width="400">

- **How far it gets:** the title, the menus and Quick Play into a match: run and pass plays, a field goal and a play in defence, steered with the controller.
- **Frame rate:** 24 to 44 fps in play on the Radeon 8060S (2026-12-23).
- **Known problems:** in one pass play the picture became far too bright for about ten seconds. White figures on black for a few seconds at a scene change were seen until a fix on 2026-12-23. Online play and EA sign-in are not available.
- **Builds:** development builds of 2026-12-23.
- **macOS:** the Mac team has it in game on Apple silicon (2026-12-22). It has not been measured for this list.

### Gran Turismo 7

<img src="images/games/gran-turismo-7-1.jpg" alt="Gran Turismo 7: driving a Porsche 356 in Music Rally" width="400"> <img src="images/games/gran-turismo-7-2.jpg" alt="Gran Turismo 7: the title screen" width="400">

- **How far it gets:** the title, the World Map, Used Cars and Music Rally, where the car drives with the controller.
- **Frame rate:** about 31 fps driving on the RX 9070 XT (2026-12-23).
- **Known problems:** the sky is black and the light is too hard. Both are thought to come from finely shaped surfaces that are left out for now, because drawing them covers the view. The World Map's background is black.
- **Builds:** development builds of 2026-12-23.

### SILENT HILL: The Short Message

<img src="images/games/silent-hill-short-message-1.jpg" alt="SILENT HILL: The Short Message: the first room by torchlight" width="400">

- **How far it gets:** the opening and the first room, where you can walk, look around and use the phone and its light.
- **Frame rate:** about 39 fps in the first room on the RX 9070 XT with a new way of telling which objects are hidden, which is still being tested and off by default; about 14 without it (2026-12-23).
- **Known problems:** it has not been played past the first room.
- **Builds:** development builds of 2026-12-22 and 2026-12-23.

### Marvel's Spider-Man 2

<img src="images/games/spider-man-2-1.jpg" alt="Marvel's Spider-Man 2: the laboratory in the opening" width="400"> <img src="images/games/spider-man-2-2.jpg" alt="Marvel's Spider-Man 2: Harry in the opening" width="400">

- **How far it gets:** the opening scenes, the first swing and the street after it.
- **Frame rate:** 17 to 18 fps in the street on the RX 9070 XT (2026-12-23).
- **Known problems:** from the classroom on, everything in shade is black, because part of the ray traced light is left out. It stands still for a while when new materials appear. One development build lost the graphics card.
- **Builds:** development builds of 2026-12-23.

### NBA 2K27

<img src="images/games/nba-2k27-1.jpg" alt="NBA 2K27: Spurs at Knicks, first quarter" width="400"> <img src="images/games/nba-2k27-2.jpg" alt="NBA 2K27: the starting lineups" width="400">

- **How far it gets:** the menus, the team screen, the introductions and a match in its first quarter, steered with the controller.
- **Frame rate:** 6 to 10 fps in play on the Radeon 8060S (2026-12-23), up from 2 to 3 earlier that day.
- **Known problems:** in many launches players, parts of their bodies or the crowd are missing. The cause is being looked for. The game uses about 10 GB of memory.
- **Builds:** development builds of 2026-12-23. The pictures are from a launch where everyone was drawn.

### Ghost of Yōtei

<img src="images/games/ghost-of-yotei-2.jpg" alt="Ghost of Yōtei: masked figures by torchlight in the opening" width="400"> <img src="images/games/ghost-of-yotei-3.jpg" alt="Ghost of Yōtei: the burning camp in the opening" width="400">

- **How far it gets:** the boot movies, the setup screens, the title with its burning tree, the whole opening scene and the ink film. Then it asks you to write names with the touchpad: the strokes arrive, but no ink shows and the scene does not go on. Free play has not been reached.
- **Frame rate:** about 14 fps in the opening scenes on the RX 9070 XT, and about 4 in the burning scene (2026-12-23).
- **Known problems:** in the opening, the ground and the flowers are missing in places, and odd strokes show on skin.
- **Builds:** development builds of 2026-12-23. It needs its base edition marked as owned in its options in the PriSm5 app ([Linux guide](linux.md)).

### SAROS

<img src="images/games/saros-1.jpg" alt="SAROS: a frame of the logo movie" width="400">

- **How far it gets:** the language screen, the logo movie, the pause menu and, on a development build, both opening films to their ends. After them the screen stays black while the game goes on running. Gameplay has not been reached.
- **Frame rate:** 60 fps at the language screen on the RX 9070 XT (2026-12-18).
- **Known problems:** the black screen after the second film; the cause is being looked for. Controller vibration that the game sends as sound is not played.
- **Builds:** `f453a958`, development builds of 2026-12-23.

## Tell us about a game

Open a [compatibility report](https://github.com/andrewrduncan/PriSm5/issues/new?template=compatibility_report.yml), also when everything works. For a fault, see [how to report a bug](report-a-bug.md). Please don't share game files, keys or download links.
