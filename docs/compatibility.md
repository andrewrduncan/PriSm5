# Compatibility

[Back to the main page](../README.md)

The games PriSm5 is being worked on with, and how far each one gets. Last updated 2026-12-26.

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

- **RX 9070 XT**: Ryzen 7 9800X3D with a Radeon RX 9070 XT, Linux (RADV) unless Windows is named.
- **Radeon 8060S**: Ryzen AI Max+ 395 with its built-in Radeon 8060S, Linux (RADV).
- **M4 Max**: Apple M4 Max, macOS (Metal).

A frame rate belongs to its machine and scene. Don't compare it with another row's. **Best fps** is the best one measured in the scene named, averaged over at least several seconds; the picture is 4K unless noted, though some games draw at a lower size and scale up themselves.

The screenshots are captures of PriSm5's own game window.

**Which build.** Unmarked games were tested with what is in the current release, 0.2.15, or older builds.

- **†** was tested on development builds that are ahead of `main`. Until their fixes reach `main`, these games may not get as far for you.

## Games

| Game | Title ID | Version | Status | Last check | Machine | Best fps |
|---|---|---|---|---|---|---|
| [Demon's Souls](#demons-souls) | PPSA01341, PPSA01342 | 01.007.000 | **Playable** | 2026-12-30 | Radeon 8060S, RX 9070 XT, M4 Max | 88 with the limit off, 60 with it on (RX 9070 XT) |
| [God of War Sons of Sparta](#god-of-war-sons-of-sparta) | PPSA28997 | 01.008.001 | **Playable** | 2026-12-28 | RX 9070 XT, Radeon 8060S, M4 Max | 60, the game's limit (all three) |
| [STAR WARS: Galactic Racer](#star-wars-galactic-racer) | PPSA28416 | 01.003.001 | **Playable** | 2026-12-30 | RX 9070 XT, Radeon 8060S, M4 Max | About 43 to 55 in a race; 60, the game's limit, in quiet places (RX 9070 XT) |
| [Astro Bot](#astro-bot) | PPSA21567 | 01.019.000 | **Playable** | 2026-12-26 | RX 9070 XT, M4 Max | 60, opening scenes; about 36 in Sky Garden (RX 9070 XT) |
| [Madden NFL 27](#madden-nfl-27) | PPSA32904 | 01.007.000 | **Playable** | 2026-12-26 | RX 9070 XT, Radeon 8060S | 40 to 50 in a match (RX 9070 XT, Windows) |
| [NBA 2K27](#nba-2k27) | PPSA35889 | 01.007.000 | **Playable** | 2026-12-30 | RX 9070 XT, Radeon 8060S | About 27 to 42 in a match (RX 9070 XT) |
| [Ratchet & Clank: Rift Apart](#ratchet--clank-rift-apart) | PPSA01474 | 01.005.003 | **In game** | 2026-12-26 | RX 9070 XT | About 33, city street (RX 9070 XT) |
| [Marvel's Wolverine](#marvels-wolverine) | PPSA03671 | 01.001.005 | **In game** | 2026-12-26 | RX 9070 XT, Radeon 8060S | About 16, Trask Outpost (RX 9070 XT) |
| [Grand Theft Auto VI](#grand-theft-auto-vi) | PPSA38500 | 01.002.001 | **In game** | 2027-01-01 | RX 9070 XT | With ray tracing: about 15 in the opening film, about 12 on the boat (RX 9070 XT) |
| [Gran Turismo 7](#gran-turismo-7) | PPSA01317 | 01.710.000 | **In game** | 2026-12-26 | RX 9070 XT | 25 to 34, driving in Music Rally (RX 9070 XT) |
| [SILENT HILL: The Short Message](#silent-hill-the-short-message) † | PPSA10112 | 01.000.001 | **In game** | 2027-01-02 | RX 9070 XT, Radeon 8060S | About 28, first room (RX 9070 XT) |
| [Marvel's Spider-Man 2](#marvels-spider-man-2) † | PPSA08338 | 01.005.001 | **In game** | 2026-12-23 | RX 9070 XT | About 18, street (RX 9070 XT) |
| [Resident Evil Requiem](#resident-evil-requiem) | PPSA31246 | 01.310.000 | **In game** | 2026-12-27 | RX 9070 XT, M4 Max | About 14 to 17, city street (RX 9070 XT) |
| [Call of Duty: Modern Warfare 4](#call-of-duty-modern-warfare-4) | PPSA01649 | 01.113.000 | **In game** | 2026-12-27 | Radeon 8060S, RX 9070 XT | About 6, first mission (RX 9070 XT) |
| [Assassin's Creed Black Flag Resynced](#assassins-creed-black-flag-resynced) | PPSA28183 | 01.006.038 | **In game** | 2027-01-01 | M4 Max, RX 9070 XT | About 14, first ship scene, in Performance mode (M4 Max) |
| [Metal Gear Solid: Master Collection Vol. 1](#metal-gear-solid-master-collection-vol-1) | PPSA14363 | 03.000.000 | **In game** | 2027-01-01 | RX 9070 XT | 60, the first area (RX 9070 XT) |
| [Jak and Daxter: The Lost Frontier](#jak-and-daxter-the-lost-frontier) | PPSA14325 | 01.000.002 | **In game** | 2026-12-29 | M4 Max | 30, the first area; the game's own rate (M4 Max) |
| [Street Fighter 6](#street-fighter-6) | PPSA02633 | 01.000.034 | **In game** | 2027-01-01 | M4 Max | About 17 to 27 in a fight, 60 in the menus (M4 Max) |
| [Ghost of Yōtei](#ghost-of-yōtei) | PPSA26344 | 02.002.000 | **In game** | 2027-01-01 | RX 9070 XT, Radeon 8060S | About 14, opening scenes (RX 9070 XT) |
| [SAROS](#saros) † | PPSA07631 | 01.005.002 | **Menus** | 2026-12-23 | RX 9070 XT | 60, language screen (RX 9070 XT) |

Any other PS5 game can be chosen, but it is untested.

## Details

### Demon's Souls

<img src="images/games/demons-souls-1.jpg" alt="Demon's Souls: the start of the Outpost Passage" width="400"> <img src="images/games/demons-souls-2.jpg" alt="Demon's Souls: a fighter by a wooden door in the passage" width="400">

- **How far it gets:** gameplay, with saves resumed. It is the only game with a profile of its own.
- **Frame rate:** in the Outpost Passage, 60 fps on the RX 9070 XT (2026-12-16, and again on 2026-12-27; 57 to 60 read from a .zar archive, 2026-12-17) and about 39 fps on the Radeon 8060S (2026-12-17). With the limit off it reached 88 fps on the RX 9070 XT (2026-12-13). 27.4 fps at 1080p, and 31.5 fps at 720p with MetalFX, on the M4 Max (2026-12-13).
- **Known problems:** a faint flicker in the first level's opening tunnel, now rare (RX 9070 XT, 2026-12-17). In some launches the plants in the passage are missing. The graphics card was lost at the game's start in rare runs; the cause is not known. More are in [known issues](known-issues.md).
- **Memory:** the 0.1.0 release includes a fix for picture corruption under a simulated 8 GB graphics memory limit (`1f162087`). Two short gameplay runs passed at that limit; a third lost the graphics device. One 26-minute run passed with 11,800 MiB graphics memory and 15,900 MiB host graphics memory caps (2026-12-19). A real card at those limits has yet to be tested.
- **What has improved:** the light in the first tunnel is as narrow as on a PS5 (2026-12-27).
- **Builds:** `de726066` (Radeon 8060S), `4426a3b8` (RX 9070 XT), `bb4ae772` (M4 Max).
- **Windows:** tested on the RX 9070 XT since 2026-12-23. A player also [reports](https://github.com/andrewrduncan/PriSm5/issues/64) finishing the game on Linux with an RX 6700 XT.

### God of War Sons of Sparta

<img src="images/games/god-of-war-sons-of-sparta-1.jpg" alt="God of War Sons of Sparta: the fight with the Cyclops" width="400"> <img src="images/games/god-of-war-sons-of-sparta-2.jpg" alt="God of War Sons of Sparta: the title screen" width="400">

- **How far it gets:** from boot through the logos, title, save and difficulty menus and the opening scene to the fight with the Cyclops. Scripted button presses drove the runs. Nothing after that fight has been tested.
- **Frame rate:** a steady 60 fps from boot to the fight on the RX 9070 XT (2026-12-16), and 60 fps in the fight on the Radeon 8060S (2026-12-17). 60 from the title to the fight on the M4 Max; about 104 in the fight with the limit off (2026-12-28).
- **Known problems:** the log reports graphics command buffers running out of space. No damage was seen in the screenshots, and the cause has not been looked into.
- **Builds:** `5e5bdd99` (RX 9070 XT), `de726066` (Radeon 8060S).

### STAR WARS: Galactic Racer

<img src="images/games/galactic-racer-1.jpg" alt="Galactic Racer: a speeder bike in an Arcade time trial" width="400"> <img src="images/games/galactic-racer-2.jpg" alt="Galactic Racer: an Arcade time trial on Jakku" width="400">

- **How far it gets:** the opening movies, the menus and races, which can be driven with a controller. Most tests drive the first lap of one track; every track open in Arcade was driven by hand on 2026-12-17, with a newer development build.
- **Frame rate:** on the RX 9070 XT, about 48 to 55 fps in a race on Linux and Windows, and 48 to 52 standing at the start line (2026-12-26). It reaches the game's own limit of 60 in the menus and in quiet places. About 20 fps parked on the Radeon 8060S (2026-12-16, not measured since). 18 to 20 standing at the start line on the M4 Max (2026-12-28; first runs there, not driven yet). The game picks its own render size: the race was drawn at 1280x720 and scaled to 4K by the game.
- **Memory:** a simulated 8 GB graphics memory and 8,000 MiB host graphics memory limit produced black frames and broken races (2026-12-19). A fix is still being worked on.
- **Known problems:** short freezes, in some runs over a second, where the view cuts: a crash, and the start of a race; up to three seconds while a race loads or ends. A track driven for the first time stutters through its first lap while its shaders are translated (13 fps over the worst half minute, 2026-12-17), and less after it. The game now takes itself as fully installed, so the campaign is open in its menu (2026-12-17); it has not been played yet. In a few runs the picture turns white at the start of the race and stays so; the cause is not known. After a crash the car shows as a coarse grid of dots instead of a smooth fade. Digits of the speed display are missing at times. The flicker of shadows and lights seen until 2026-12-16 is mostly gone.
- **Builds:** `82eb611c` and a development build on top of `ff4d293c` (RX 9070 XT), `132ca7c2` (Radeon 8060S).

### Astro Bot

<img src="images/games/astro-bot-1.jpg" alt="Astro Bot: flying through Sky Garden" width="400"> <img src="images/games/astro-bot-2.jpg" alt="Astro Bot: choosing Sky Garden on the galaxy map" width="400">

- **How far it gets:** the opening, the crash-site desert, the first level, the galaxy map and the Sky Garden level. The opening and the first levels were played by hand on 2026-12-22, and the picture looked right throughout. Later levels have not been tested.
- **Frame rate:** 45 to 60 fps from the title through the opening scenes on the RX 9070 XT (2026-12-16). In Sky Garden, about 36 fps there (2026-12-26). Some starts used to run at half that speed, because the game's data ended up outside the graphics card's memory; that is fixed. The game aims for 60 and slows down with the frame rate, so below 60 it plays slower than on a PS5.
- **Saves:** progress is kept since 2026-12-22 (`12e83f9f`). Before that a finished level was not saved.
- **Known problems:** short hitches now and then.
- **Builds:** `910e1d63` (2026-12-23), `5e5bdd99` (2026-12-16).
- **macOS:** the desert after the intro runs at 36 to 38 fps on the M4 Max (2026-12-26).

### Ratchet & Clank: Rift Apart

<img src="images/games/ratchet-and-clank-1.jpg" alt="Ratchet & Clank: Rift Apart: Ratchet in a city street" width="400">

- **How far it gets:** title screen, save slot menu and, from a save, gameplay in a city street, where the character walks and jumps.
- **Frame rate:** 31 to 34 fps in that street on the RX 9070 XT, with ray tracing running (2026-12-26), up from 21 to 25 ten days earlier. About 28 with 8 GB of graphics memory simulated.
- **Known problems:** the character can fall through some floors and walk through some stairs; the cause is not known. Some characters and the ground are too dark. Some finely shaped surfaces are left out, because drawing them is still too slow. The 0.1.0 release predates the fix for a freeze about 25 seconds into loading, caused by too many open files (`1f34632e`). Ray traced reflections stay empty ([GPU coverage](gpu-coverage.md#hardware-features)).
- **Build:** `aa5b925c`, the program that is in `main` as `1f34632e`.

### Marvel's Wolverine

<img src="images/games/wolverine-3.jpg" alt="Marvel's Wolverine: an explosion at Trask Outpost" width="400"> <img src="images/games/wolverine-1.jpg" alt="Marvel's Wolverine: the start of Trask Outpost" width="400"> <img src="images/games/wolverine-2.jpg" alt="Marvel's Wolverine: fire at Trask Outpost" width="400">

- **How far it gets:** the title screen, menus, the intro and free play at Trask Outpost, with a fight of two minutes (2026-12-16). It was read from a .zar archive throughout.
- **Frame rate:** about 5 fps on the Radeon 8060S, and 11 to 12.5 on the RX 9070 XT standing at the start of Trask Outpost (2026-12-17; 7.6 to 7.9 the same morning, 3 to 6 before that), then 14.4 with a change later that day (`5998c3f6`), 13.7 to 15.2 on 2026-12-23 and 15 to 17 on 2026-12-26. Fights with many enemies and explosions are slower. In a first run the screen stays black for up to half a minute at a time while shaders are translated and compiled.
- **Known problems:** the sound stopped for good after about 145 seconds in one run (2026-12-16). A crash in the game's sound thread, from its longer echo effects, is fixed (`1f34632e`, 2026-12-23). Its gaps while the frame rate is low are nearly gone (0.6 seconds of the first two minutes, 10 before; 2026-12-17). Some plants may be missing: a vertex program that bends foliage writes to one of several images, which is not supported yet. Single frames of the boot movies are still green. Sound in Vorbis is silent, because it is not decoded yet. Scenes with the picture blurred show the seams of their tiles and small black squares. The longest ray tracing programs lost the graphics card in 10 of 13 runs until they were made to check the addresses they read (2026-12-16); the cause is not known, and a freeze around the title screen was still seen in some runs after that.
- **Builds:** `de726066`, `29ef23c7`, `7a7b95eb`, `5b2dc40d`, `9d9eb5dc`, `aa5b925c`.

### Grand Theft Auto VI

<img src="images/games/gta-6-1.jpg" alt="Grand Theft Auto VI: the prison corridor, with ray tracing" width="400"> <img src="images/games/gta-6-2.jpg" alt="Grand Theft Auto VI: the cell window, with ray tracing" width="400"> <img src="images/games/gta-6-3.jpg" alt="Grand Theft Auto VI: a boat on open water, with ray tracing" width="400">

The 0.1.0 release includes support for GTA VI. The timings, pictures and checks below come from a separate development branch. We have no measurements for the 0.1.0 package itself.

- **How far it gets:** the intro video, the start screen, the pause menu and settings, the opening cutscenes and gameplay in the prison opening: the cell, the corridor and the common room. One run, driven by hand with ray tracing off, went on through the office cutscene into the next chapter's outdoor cutscenes (2026-12-19). Nothing after that has been tested.
- **Ray tracing:** the game is built around it for its lighting, so it is on by default in the development branch. On AMD it uses the card's own ray tests through a patched RADV driver; other Vulkan devices do the same tests with ordinary shader arithmetic, which is slower.
- **Settings:** none needed since 0.2.11. Earlier it crashed shortly after its title screen in 3 of 8 runs (2026-12-18) without `DS_GTA_SLOT_FIX=1`; about 30 starts without it on 2026-12-29 and 2026-12-30 had no crash (RX 9070 XT, Linux). The setting edits a few bytes of the game's code in memory, so it stays off on Linux and Windows; on the Mac it is on by itself.
- **Frame rate:** on the RX 9070 XT with ray tracing on, about 12 fps standing at the cell window (10.8 with PriSm5's GPU profiling on), up to 15 while moving around in the cell and about 10 in the corridor (2026-12-19). With it off, 13 to 17 fps at the window. The picture is 3840x2160, drawn by the game at 2560x1440. The intro video and start screen run at 30.
- **Known problems:** it is slow throughout. The opening cutscenes run at 1 to 5 fps while shaders are compiled, heads or clothes can be missing for a whole film ([#94](https://github.com/andrewrduncan/PriSm5/issues/94); a likely cause is repaired in 0.2.10), and parts of a scene can arrive late: the bar's room was missing for the first seconds of its cutscene. The first start with a new build or graphics driver compiles for minutes. When graphics memory runs short the world can turn black with only the on-screen display left; it was seen on the 16 GB RX 9070 XT, and pausing the game brought the picture back. A memory-budget fix is in `main` (`c8d218a1`, 2026-12-19). It passed the four-game regression suite on the Radeon 8060S; the GTA VI case still needs confirmation on that build. With ray tracing on, the common room is dark apart from its lit walls; whether that is right is not known. With it off, eyes glow white, windows glow orange and floors show blotches; with it on, these are gone in the scenes compared (2026-12-19). The outdoor scenes have not been checked with it on.
- **Latest check:** on 2026-12-30 `main` ran for seven minutes with ray tracing and no settings of ours, through the opening films and into driving the boat, without a crash, at about 9 fps on the boat. The opening films ran at 10 to 11 the same day. On 2027-01-01 `main` ran at about 15 in the opening film and 12 on the boat. Trees far away are too bright a green.
- **Builds:** development builds of 2026-12-18, 2026-12-19 and 2026-12-23.

### Madden NFL 27

<img src="images/games/madden-nfl-27-1.jpg" alt="Madden NFL 27: a kickoff in Seattle" width="400"> <img src="images/games/madden-nfl-27-2.jpg" alt="Madden NFL 27: the line-up before a snap" width="400">

- **How far it gets:** the title, the menus and Quick Play into a match, played with the controller: kickoffs, run and pass plays, field goals and defence.
- **Frame rate:** 40 to 50 fps for ten minutes of a match on the RX 9070 XT in Windows, and 27 to 46 in a short check on Linux (2026-12-26). 24 to 44 on the Radeon 8060S (2026-12-23). It no longer gets slower the longer a match lasts.
- **Known problems:** the frame rate goes up and down ([#31](https://github.com/andrewrduncan/PriSm5/issues/31)). In rare starts the game closes while a match loads; starting the match again helps ([#37](https://github.com/andrewrduncan/PriSm5/issues/37)). Online play and EA sign-in are not available.
- **Builds:** `bfb179b7` and the builds before 0.2.1.
- **macOS:** in game on Apple silicon (2026-12-22). It has not been measured for this list.

### Gran Turismo 7

<img src="images/games/gran-turismo-7-1.jpg" alt="Gran Turismo 7: driving a Porsche 356 in Music Rally" width="400"> <img src="images/games/gran-turismo-7-2.jpg" alt="Gran Turismo 7: the Alsace track before the drive" width="400">

- **How far it gets:** the title, the World Map, Used Cars and Music Rally, where the car drives with the controller.
- **Frame rate:** 25 to 34 fps driving on the RX 9070 XT (2026-12-26).
- **What has improved:** the sky, the light, the trees, the signs, the course map and all text are drawn now, and the windscreen's frame and the mirror's rim are whole.
- **Known problems:** the driver's hands and gloves are black. The first drive stutters while its shaders are prepared.
- **Builds:** `172a2f0b`, `c609a9f4`, `27d6feaa`.

### SILENT HILL: The Short Message

<img src="images/games/silent-hill-short-message-1.jpg" alt="SILENT HILL: The Short Message: the first room by torchlight" width="400">

- **How far it gets:** the opening and the first room, where you can walk, look around and use the phone and its light.
- **Frame rate:** about 39 fps in the first room on the RX 9070 XT with a new way of telling which objects are hidden, which is still being tested and off by default (2026-12-23); about 27 without it (2027-01-01).
- **Known problems:** it has not been played past the first room. In some starts, small bright blocks show along the lower edge for a few seconds after the first room appears.
- **What has improved:** with HDR on, red and blue are no longer swapped.
- **Builds:** 0.2.21 and development builds since 2026-12-22.

### Marvel's Spider-Man 2

<img src="images/games/spider-man-2-1.jpg" alt="Marvel's Spider-Man 2: the laboratory in the opening" width="400"> <img src="images/games/spider-man-2-2.jpg" alt="Marvel's Spider-Man 2: Harry in the opening" width="400">

- **How far it gets:** the opening scenes, the first swing and the street after it.
- **Frame rate:** 17 to 18 fps in the street on the RX 9070 XT (2026-12-23).
- **Known problems:** materials can be missing in what rays hit, as in reflections. It stands still for a while when new materials appear. One development build lost the graphics card.
- **Builds:** development builds of 2026-12-23.

### NBA 2K27

<img src="images/games/nba-2k27-1.jpg" alt="NBA 2K27: a jump shot in Spurs at Knicks, first quarter" width="400"> <img src="images/games/nba-2k27-2.jpg" alt="NBA 2K27: a close-up during a break in play" width="400">

- **How far it gets:** the menus, the team screen, the introductions and a match, played with the controller.
- **Frame rate:** about 27 to 42 fps through a first quarter on the RX 9070 XT (2026-12-26). Close-ups and cutscenes are slower ([#21](https://github.com/andrewrduncan/PriSm5/issues/21)). On 2026-12-23 a match ran at 6 to 10 on the Radeon 8060S; it has not been measured there since the changes.
- **What has improved:** it has sound, clear glass at the club boxes, and pictures on the scoreboard and the boards along the court.
- **Known problems:** at some camera cuts parts of a player break for a frame or two ([#42](https://github.com/andrewrduncan/PriSm5/issues/42)). Right after the first load the player in the main menu is torn for a few pictures ([#84](https://github.com/andrewrduncan/PriSm5/issues/84)). The first starts after an update are slow while its shaders are prepared.
- **Builds:** `71b44509` (2026-12-27) on Linux; an older one also started on Windows.

### Resident Evil Requiem

<img src="images/games/resident-evil-requiem-1.jpg" alt="Resident Evil Requiem on a Mac: a street in the rain" width="400">

- **How far it gets:** the opening's city street, in play, on Linux and on the Mac.
- **Frame rate:** in that street about 14 fps in third person and 16 to 17 in first person on the RX 9070 XT, about 9 on the Radeon 8060S (Linux, 2026-12-27), and about 11 on the M4 Max (2026-12-26).
- **Known problems:** the first picture after a camera cut can lack a few parts, and leaves on the street blur ([#83](https://github.com/andrewrduncan/PriSm5/issues/83)). On Linux a person's clothing is torn into long spikes for a single picture now and then ([#81](https://github.com/andrewrduncan/PriSm5/issues/81)). The hair and the wet ground do not match a PS5 yet; on the Mac a few coloured specks remain.
- **Windows:** not tried yet.
- **What has improved:** the shadows on the title screen no longer flicker, the opening office scene keeps its floor and its rooms at camera cuts and shows no dark rectangle there, faces show in close-ups, parts of the street no longer go missing for single pictures, and the lit banner there no longer flickers (2027-01-02).
- **Builds:** `4426a3b8` on Linux, `c609a9f4` on the Mac.

### Call of Duty: Modern Warfare 4

<img src="images/games/call-of-duty-modern-warfare-4-1.jpg" alt="Call of Duty: Modern Warfare 4: the campaign menu" width="400">

- **How far it gets:** the campaign menu, the opening film and the first mission, offline and without signing in.
- **Frame rate:** about 6 fps in the shop of the first mission on the RX 9070 XT with the standard settings (2026-12-27).
- **Known problems:** the shop's ceiling, and for a while whatever newly comes into view, can be black, products go black for a moment, and it is too slow to really be played yet ([#68](https://github.com/andrewrduncan/PriSm5/issues/68)). A first start on the Radeon 8060S went through to the shop (2027-01-01), with long stops for shaders. It has lost the graphics card in some test runs.
- **What has improved:** the giant pieces that covered the picture are gone, so is the dark block at the lower right, and the products in the shop have their colours.
- **Builds:** `71b44509` (2026-12-27).

### Assassin's Creed Black Flag Resynced

- **How far it gets:** the menus, the opening at sea, the wreck, swimming, and the shore after it on foot, played with a controller. Saving, loading and photo mode work.
- **Frame rate:** on the M4 Max about 14 fps in Performance mode in the first ship scene (2026-12-30), and about 8 to 9 in Fidelity mode on the shore (2026-12-31). The game lowers its own render size while it is slow: most of both was drawn at 1280x720.
- **Known problems:** too slow to really be played yet. Eyes can be red in close-ups and there are glitches under water and at the water's edge. It has lost the graphics card in a few test runs.
- **Linux:** on the RX 9070 XT a new game reaches the first ship scene, at about 12 fps (2027-01-01). The opening films and notices no longer flash, and the loading page shows no old picture. Edward's legs and the ship's deck can be missing in the ship scene, and after "New Game" the screen stays black for about a minute.
- **Windows:** not tried yet.

### Metal Gear Solid: Master Collection Vol. 1

- **How far it gets:** the collection's menu, and in Metal Gear Solid the opening film, the radio call and the first area at the dock, where the character can be steered. Nothing after that has been tested, and none of the collection's other games.
- **Frame rate:** 60 fps from the menu to the dock on the RX 9070 XT (2027-01-01).
- **What has improved:** the sounds that were missing at first play now, the main menu's music among them (2027-01-01).
- **Windows and macOS:** not tried yet.

### Jak and Daxter: The Lost Frontier

<img src="images/games/jak-and-daxter-the-lost-frontier-1.jpg" alt="Jak and Daxter: The Lost Frontier: the first area" width="400"> <img src="images/games/jak-and-daxter-the-lost-frontier-2.jpg" alt="Jak and Daxter: The Lost Frontier: the scene before it" width="400">

- **What it is:** a PS5 release that runs the 2009 PSP game in Sony's own PSP emulator, with the films replaced by HD ones.
- **How far it gets:** the opening film, the title screen, the first scene and the first area. Moving, jumping, fighting and the camera work. Nothing after the first area was tried.
- **Frame rate:** a steady 30 fps in the first area on the M4 Max, the PSP game's own rate (2026-12-29).
- **Controls:** the left half of the touchpad is SELECT, the right half START. In a film, START pauses it and Triangle then skips it.
- **Linux and Windows:** not tried yet.

### Street Fighter 6

- **How far it gets:** in game, offline. Fighting Ground (arcade, versus, the tutorial) and World Tour, from its opening through the Avatar Creator into the city. Both modes are add-ons: their packages (`SF6DLC0000000001` Fighting Ground, `SF6DLC0000000002` World Tour) go into an Add-ons folder (docs/linux.md, Add-ons); without them the game answers "Cannot play as the required add-on content was not found". Training is not tried with the packages yet.
- **Frame rate:** 60 fps in the menus, about 17 to 27 fps in a fight on the M4 Max (2027-01-01), held by the GPU.
- **Known problems:** fights are slow; a character's first appearance stops the picture while its shaders are built.
- **Linux and Windows:** not tried yet.

### Ghost of Yōtei

<img src="images/games/ghost-of-yotei-2.jpg" alt="Ghost of Yōtei: a masked figure in the opening" width="400"> <img src="images/games/ghost-of-yotei-3.jpg" alt="Ghost of Yōtei: the ink film" width="400">

- **How far it gets:** the setup screens, the title with its burning tree, the opening scene, the ink film and the scene where you write names on cloth with the touchpad. After it, play in the open begins; only its first minutes have been tested.
- **Frame rate:** about 14 fps in the opening scenes on the RX 9070 XT, and 4 to 8 in the heaviest ones (2026-12-26).
- **What has improved:** faces look like skin instead of fur, the ground is drawn, and so are fire, torches and clothes, and people no longer vanish for a single picture when the fire and smoke layer changes its size. On an HDR screen the game uses HDR, and the grey veil over the picture is gone.
- **Known problems:** dark blotches can show in smoke, one scene lacks its flowers and firelight, and it can stand still for up to 24 seconds in the opening.
- **Builds:** `19c884b2` (2026-12-27). It needs its base edition marked as owned in its options in the PriSm5 app ([Linux guide](linux.md)).

### SAROS

<img src="images/games/saros-1.jpg" alt="SAROS: a frame of the logo movie" width="400">

- **How far it gets:** the language screen, the logo movie, the pause menu and, on a development build, both opening films to their ends. After them the screen stays black while the game goes on running. Gameplay has not been reached.
- **Frame rate:** 60 fps at the language screen on the RX 9070 XT (2026-12-18).
- **Known problems:** the black screen after the second film; the cause is being looked for. Controller vibration that the game sends as sound is not played.
- **Builds:** `f453a958`, development builds of 2026-12-23.

## Tell us about a game

Open a [compatibility report](https://github.com/andrewrduncan/PriSm5/issues/new?template=compatibility_report.yml), also when everything works. For a fault, see [how to report a bug](report-a-bug.md). Please don't share game files, keys or download links.
