# Changelog

## 0.2.21

### SILENT HILL: The Short Message

- **Red and blue are no longer swapped with HDR on.** The whole picture had them the wrong way round: yellow paper looked blue-green and skin looked blue. Without HDR the colors were already right.
- Still wrong: in some starts, small bright blocks show along the lower edge of the picture for a few seconds after the first room appears. The cause is found.

### Demon's Souls

- **The game no longer keeps the processor busy for nothing.** In 0.2.20 and 0.2.19, a dozen of its threads kept looking for work at full speed while the game held 60 fps. That cost no frames that we know of, but it meant more heat, fan noise and power. The same 105 seconds of play now take about 6 minutes of processor time on a Ryzen 7 9800X3D, where 0.2.20 took up to 18.

### All games

- A little less work for the processor: shaders are no longer prepared early at a point where that turned out to gain nothing.

## 0.2.20

### Assassin's Creed Black Flag Resynced

- **The sound of the opening films and the menus no longer cuts out** ([#108](https://github.com/andrewrduncan/PriSm5/issues/108)).
- Faster on Linux: about 5 ms a frame less in the first ship scene in our side-by-side tests (RX 9070 XT).
- Still wrong on Linux: Edward's legs and the ship's deck can be missing, and after "New Game" the screen stays black for about a minute.

### Resident Evil Requiem

- The lit banner in the first street no longer flickers between bright and dark.
- In the opening office, the monitor no longer goes missing in some starts, and the newspaper is no longer smeared. (Both seen and checked on a Radeon 8060S. The cause was in code all games share.)

### Marvel's Wolverine

- Short gaps in the sound are gone.

### Demon's Souls

- On Linux and Windows, five waits for the graphics card made only for this game are gone, and nine changes to its picture size that no longer did anything. The game's own waiting is enough now that our answers come at the right time.

### Windows

- The code for DLSS, FSR and XeSS is gone. No setting offered them any more.

## 0.2.19

### Grand Theft Auto VI

- Faster: about 3 ms a frame less on the boat in our side-by-side tests (at about 60 ms a frame, RX 9070 XT, Linux).

### Assassin's Creed Black Flag Resynced

- People's bodies no longer come and go in the first ship scene on Linux.
- Still wrong on Linux: Edward's legs and the ship's deck can be missing, and the sound of the opening films and the menus cuts out ([#108](https://github.com/andrewrduncan/PriSm5/issues/108)). A repair for the sound is being tested.

### Resident Evil Requiem

- A dark block that could cover part of the picture in the opening, in some starts, is gone.

### Demon's Souls

- On Linux and Windows, three of the changes made only for this game are gone. Code that works for every game does the same job now: a game's threads that only look for work, over and over, are put to rest.

### Known fault

- Resident Evil Requiem: a lit banner in the first street can flicker between bright and dark. We have seen it on a Radeon 8060S and are looking for the cause.

## 0.2.18

### The app

- **Settings are now in six tabs:** Console, Display, Controller, Folders, System and Advanced. Every setting counts for all games.
- **Settings that did nothing in most games are gone:** render resolution, upscaler and output resolution. A new one, TV resolution, tells the game what your TV can do, as a PS5 does. It reaches only games that ask for it.
- **Several folders for games and for add-ons.** Add-ons are found by what is in them, whatever their folder is called.
- **Optimize** packs the game and its add-ons into one file each. It removes the originals only if you ask for it, and only after the packed file has been compared with them.
- Window mode is the one setting for full screen; Borderless is the default.

### Marvel's Spider-Man 2

- The classroom is lit: it was almost black before.

### Marvel's Wolverine

- Faster: a frame takes about 6 ms less in our test scene (about 64 instead of 70 ms, RX 9070 XT, Linux).

### Call of Duty: Modern Warfare 4

- People and the floor in the first mission's shop are no longer black (since 0.2.15).
- More shaders are built before you play.
- Still wrong: ceilings, and for a while whatever newly comes into view, can be black.

### Assassin's Creed Black Flag Resynced

- The loading page no longer shows an old green picture.
- Still wrong on Linux: people's bodies come and go in the first ship scene, and the ship's deck can be missing.

### Grand Theft Auto VI

- A little faster: about 1 ms a frame less on the boat (RX 9070 XT, Linux).

### Known fault

- Resident Evil Requiem: a lit banner in the first street can flicker between bright and dark. We have seen it on a Radeon 8060S and are looking for the cause.

## 0.2.17

### Assassin's Creed Black Flag Resynced

- **The opening films and the notices on black no longer flash.** Every few pictures showed the brightness of an older one. The cause was in the code all systems share; we have checked the repair on Linux, not yet on a Mac.
- Still wrong on Linux: people's bodies come and go from picture to picture in the first ship scene, and some loading text turns green.

### Metal Gear Solid: Master Collection Vol. 1

- The missing sounds play now: the main menu has its music from the first moment.

### Ghost of Yōtei

- The far mountains show in the Quality and Ray Tracing modes too.
- 263 more shaders are built before you play, so fewer have to be built during the game.
- Still wrong: dark blotches can show in smoke, and one scene lacks its flowers.

### Grand Theft Auto VI

- Giving back memory could hold up the whole game for a moment. That is gone in our test starts.

### SILENT HILL: The Short Message

- Waits that ask for no time at all cost much less, which leaves the processor freer and adds a little speed (about 28 frames a second in the first room, RX 9070 XT, Linux).

### Known fault

- Resident Evil Requiem: since 0.2.16 a lit banner in the first street can flicker between bright and dark. We have seen it on a Radeon 8060S and are looking for the cause.

## 0.2.16

### All games

- **The first start of each game builds its shaders again, once.** The way they are translated has changed. After that, starts are as quick as before.

### Metal Gear Solid: Master Collection Vol. 1

- New: it runs at 60 frames a second through the menu, the opening film and the first area of Metal Gear Solid (RX 9070 XT, Linux). Four sounds are still missing, one of them right at the main menu.

### Assassin's Creed Black Flag Resynced

- On Linux a new game now reaches the first ship scene, at about 12 frames a second (RX 9070 XT). Loading that scene could crash the graphics driver before; our latest starts went through.
- Still wrong there: people's bodies come and go from picture to picture. We have a repair in testing.
- We have not tried it on Windows yet.

### Ghost of Yōtei

- The valley no longer turns dark when you switch between the graphics modes.
- Still wrong: in the Quality and Ray Tracing modes the far mountains can be missing. Performance mode shows them.

### SILENT HILL: The Short Message

- Faster in the first room: about 27 frames a second on the RX 9070 XT. The game also no longer keeps several processor cores busy for nothing after a pause for shaders.

### Grand Theft Auto VI

- Two long stops in the opening film are gone, and driving the boat no longer hitches when memory is given back.
- A little faster: about 15 frames a second in the opening film and 12 on the boat (RX 9070 XT, Linux). Still slow, and in some starts the film still stops for a few seconds.

## 0.2.15

### Ghost of Yōtei

- The lake has its water again.

### Assassin's Creed Black Flag Resynced

- The first ship scene runs on a Mac (M4 Max), at about 14 frames a second in Performance mode.
- Linux and Windows: loading the first scene of a new game can crash the graphics driver.

### Grand Theft Auto VI

- About 1.5 ms less work a frame on our Linux test machine (RX 9070 XT). It is still slow: about 14 frames a second in the opening film and 12 on the boat.

### All games

- Games can load the add-ons you have installed. Street Fighter 6 needs this for its add-on content; we have not been able to try it with a real add-on yet.
- With HDR off, a game's start screens no longer fill only a quarter of the screen. We saw this in GTA VI.
- The pause in which shaders are built before play is shorter.

## 0.2.14

### Ghost of Yōtei

- White blocks and white edges around people and things are gone.
- Land no longer goes missing in the distance, for example when you look through the spyglass.
- The old man's face in the opening is drawn right.

### Grand Theft Auto VI

- About 2 ms less work a frame on our Linux test machine (RX 9070 XT). It is still slow: about 13 frames a second in the opening film and 12 on the boat.

### Windows

- PriSm5 sets aside less memory: about 4 GB less in GTA VI. Windows could run out of it although the RAM was not full.

## 0.2.13

### Ghost of Yōtei

- The ponytail stays on her head when she moves. It used to fly far behind her.

### Loading

- Long stops while a game loads are gone where they came from PriSm5's own bookkeeping. Star Wars: Galactic Racer stood still for up to 13 seconds on Windows; the longest stop is now about 2 seconds.

### Shaders

- The lists of shaders built before you play know 963 more for Demon's Souls, Galactic Racer, Ghost of Yōtei, GTA VI and NBA 2K27, so fewer are built while you play. They now include what our Windows starts use.

## 0.2.12

An important fix for Windows. If you play on Windows, please skip 0.2.11 and use this version.

### Windows

- **Your saved games are found again.** 0.2.11 looked for every game's saves in the wrong folder, so games started as if you had never played. Your saves were not changed. The same mistake gave games the wrong region, add-on folder and shader list.
- Did you play with 0.2.11 on Windows? What you saved then is in the folder `saves/1/PPSA01341`, whatever the game. Keep a copy of it before you move anything out of there.

### All systems

- Ghost of Yōtei: houses no longer tear apart while the picture moves. Hair can still drag behind.
- Work is handed to AMD graphics cards in fewer pieces on Linux. If your system limits this, the log names the command that lifts the limit.

## 0.2.11

Games now build their shaders before you play instead of while you play, and a controller without a touch pad can play the PS5's touch pad.

The first start of each game after this update takes longer, because its shaders are prepared again once.

### Shaders

- When a game hands over its shaders, PriSm5 stops the game, builds them on all processor cores and then goes on. You can go on at once from the progress window, or turn this off with **Build shaders before playing** in the settings.
- PriSm5 now comes with lists of the shaders that nine games really use, so those are built up front: Demon's Souls, Galactic Racer, Ghost of Yōtei, GTA VI, Jak and Daxter, NBA 2K27, Resident Evil Requiem, SILENT HILL and Street Fighter 6. The lists hold only fingerprints and settings, no game code.
- In a game with a list, PriSm5 no longer builds guesses in the background.
- PriSm5 remembers the shaders you use beyond those lists and builds them ahead at the next start. New places can still stutter the first time.
- Starting a game writes much less to your drive. A repeated start of GTA VI wrote 0.6 GB instead of 4.3.

### Controller

- **Touch pad with sticks:** hold View and the two sticks become two fingers on the touch pad. Pushing a stick touches the pad and letting go lifts the finger, the d-pad swipes and Cross clicks. It is new, and we would like to hear how it works for you.
- Prefer to place a finger before it touches? Turn off **Auto touch** in the settings; L2 and R2 then touch.
- The in-game menu takes the controller in every game: in Ghost of Yōtei it opened and then could not be used or closed.
- A new **Controller** page in PriSm5's settings: choose or record the buttons that open the menu and the touch pad, and try the touch pad there.

### Grand Theft Auto VI

- It no longer needs `DS_GTA_SLOT_FIX=1`: about 30 starts without it on our Linux test machine all went through. If yours crashes near the start screen, set it and tell us.
- It is still slow: about 10 to 11 frames a second in the opening films and about 9 on the boat on an RX 9070 XT.
- Two causes of stops of about two seconds on the boat are gone: large lighting shaders were built again in play whenever other textures lay in their tables, and handing work to the graphics card could wait for memory. Some stops are left.
- Ray tracing costs the graphics card a little less, about 1 ms a frame.
- If the picture turns white or people have no faces, the game's files are being read too slowly. We still see that when our test machine's SSD drops to about 50 MB/s for some minutes.

### Ghost of Yōtei

- With little free memory the picture could stand still for minutes while small shaders waited to be built. It no longer waits.
- Its shader list has grown from 2,881 to 6,237 entries.
- One shader of the opening needs about 9 GB of free memory to be built. With less, the opening film crawls. A repair is ready for the next version.
- Known: buildings can vanish or tear into trails when the camera turns; both are repaired in the next version. Atsu's ponytail can hang in the air behind her, flames show strips, and in Performance mode white blocks can appear.

### Films and sound

- More game films are decoded by the graphics card on Linux, and no picture is shown twice or left out to catch up.
- Sound is steadier, and it comes back by itself when the output device stops.
- Linux: a repair for games that hung when the TV or receiver dropped its HDMI connection for a moment. We have not been able to try it with a real receiver yet; tell us if it still happens. The sound now goes straight to the system's sound server; `DS_SOUND_SERVER=0` brings the old way back.

### Mac

- New: STAR WARS: Galactic Racer, God of War Sons of Sparta, Jak and Daxter: The Lost Frontier and the menus of Street Fighter 6 run on Apple silicon.

## 0.2.10

The shader notice now tells you what is really being built, and Grand Theft Auto VI draws its opening films much closer to the PS5. GTA VI is still experimental.

The first start of each game after this update takes longer, because its shaders are prepared again once.

### Grand Theft Auto VI

- It still needs `DS_GTA_SLOT_FIX=1` in the environment. Without it this version crashed near the start screen in both of our
  starts. We are working on making it start without that.
- With our test settings, a patched graphics driver and its shaders already built, the film in the parole office runs at about 18 to
  19 frames a second on an RX 9070 XT, up from about 10. The scenes after it are still slow (5 to 14), and so is play. Expect
  less, and a first start that stutters for minutes while shaders are built.
- In some starts the prison cell ran at half speed, about 6 frames a second instead of 11. Game memory was given back while
  ray tracing was still reading it. That is fixed.
- The light in the parole office and the water are right again.
- Heads, hands or clothes could be missing for a whole film. A likely cause is repaired, but we have not proven the cure yet
  ([#94](https://github.com/andrewrduncan/PriSm5/issues/94)).
- If people have no faces and places are empty, the game's files are being read too slowly. We saw it when our test machine's SSD
  dropped to about 50 MB/s. Give the drive a few minutes and start again.

### Shaders

- The shader notice shows how many shaders are to be built, counts only those, and closes when the last one is done.
- **Shader progress** in the settings has three choices: **Building only**, **Loading and building**, or **Off**.
- Preparing a game's shaders before play now builds the graphics shaders too, and large shaders are built side by side.

### Pause

- A game now stops, sound included, while PriSm5's settings are open over it. Turn off **Pause while this panel is open** for online play.
- **Pause when another app is in front** does the same when you switch away from the game. It is off unless you turn it on.

### Sound

- Deep bass from a game's surround mix is no longer lost on stereo output.

### Mac

- Gran Turismo 7 reaches about 22 frames a second while driving (from about 7) and NBA 2K27 about 23 in a match (from about 12), on an M4 Max.

## 0.2.9

Starting a second game no longer takes away the first game's saves. If that happened to you, update before you play on.

### Updating

Open **Settings > Updates**, choose the **Stable** channel and select **Check now**. Settings and
saves stay where they are.

### Saves

- Starting a game could take another game's save folder for a stray copy: its saves were copied into the game
  being started, and the folder was renamed to `<title ID> (imported <date>)`. The other game then started without its progress.
  Every game now keeps its own folder ([#86](https://github.com/andrewrduncan/PriSm5/issues/86)).
- Saves set aside this way come back by themselves. When a game has no saves of its own, PriSm5 copies back the newest
  folder set aside for it, at the game's next start. Nothing is deleted, and saves that are there are never replaced.
- If you have started a new game since then, your old saves are not brought back by themselves. They are still in the save folder
  (a game's options, **Saves > Open the save folder**), in the folder with `(imported ...)` in its name, and **Import saves** brings them back.

### Steam

- **Settings > Add PriSm5 to Steam** puts the PriSm5 app itself in your Steam library, with its own cover, banner, background, logo and icon.
  If you had added PriSm5 to Steam by hand, the same row adds the artwork.
- Pictures you choose in Steam (**Manage > Set custom artwork**) stay when PriSm5 updates an entry. Until now they were replaced.

## 0.2.8

The light in Demon's Souls' first tunnel now looks as it does on a PS5, and the dark rectangle after camera cuts in Resident Evil Requiem is gone.

### Updating

Open **Settings > Updates**, choose the **Stable** channel and select **Check now**. Settings and
saves stay where they are.

The first start of each game after this update takes longer or stutters more than usual: its shaders are prepared again, once.

### Demon's Souls

- The light at the end of the Outpost Passage no longer spreads through the walls ([#28](https://github.com/andrewrduncan/PriSm5/issues/28)).
  The game ships the shadows of its walls ready-made, and PriSm5 now uses them. The frame rate there stays at 60 fps on an RX 9070 XT.

### Resident Evil Requiem

- In the opening office scene, the dark rectangle at the top left right after a camera cut is gone.
- Still wrong: the first close-up starts with one white picture ([#82](https://github.com/andrewrduncan/PriSm5/issues/82)), and the first picture
  after a cut can lack a few parts. Leaves on the street blur ([#83](https://github.com/andrewrduncan/PriSm5/issues/83)).

### All games

- Work already done to prepare a draw is kept instead of being thrown away and done again. This happened most in NBA 2K27 and Resident Evil Requiem.
- Two address checks that shaders make very often take less time.
- Some shaders whose last group of threads is only partly filled now compute the right result. Call of Duty: Modern Warfare 4 has 22 of them.
- Shadow comparisons against 8-bit and 16-bit depth images follow the hardware's rule.

## 0.2.7

The flickering strip on Resident Evil Requiem's title screen is gone, and Ghost of Yōtei shows its proper colours on an HDR screen.

### Updating

Open **Settings > Updates**, choose the **Stable** channel and select **Check now**. Settings and
saves stay where they are.

Coming from 0.2.6, the translated shaders are kept, but the first start of a game can stutter more than usual:
part of the preparation is done again. Coming from an older version, the first start is slower, because all of
a game's shaders are prepared again.

### Resident Evil Requiem

- On the title screen, the shadows on the pinboard beside the menu text no longer flicker ([#85](https://github.com/andrewrduncan/PriSm5/issues/85)).
- Still wrong in the opening office scene: one white picture in the first close-up, and right after a camera cut single
  pictures can lack a few parts or show a dark rectangle at the top left. Leaves on the street blur
  ([#83](https://github.com/andrewrduncan/PriSm5/issues/83)).

### Ghost of Yōtei

- On an HDR screen the game now sees that HDR is on and uses it. The grey veil over the picture is gone.
- Still wrong: hair comes loose from the head in motion ([#73](https://github.com/andrewrduncan/PriSm5/issues/73)). We are working on it now.

## 0.2.6

Resident Evil Requiem's opening office scene flickers far less, faces show in close-ups, and Call of Duty: Modern Warfare 4
loses two picture faults.

### Updating

Open **Settings > Updates**, choose the **Stable** channel and select **Check now**. Settings and
saves stay where they are.

**The first start of a game after this update is slower**: PriSm5 has to prepare the game's shaders
again. A small box in the corner shows that it is at work. Big games take longest; let it finish, what is prepared is kept.

### Resident Evil Requiem

- In the opening office scene, the floor and objects no longer go missing for single pictures ([#82](https://github.com/andrewrduncan/PriSm5/issues/82)).
- When the camera cuts to another view, the room is there at once instead of one picture late.
- Faces show in close-ups. Until now a white area stood in their place for the whole shot.
- Still wrong: one white picture in the first close-up, a strip beside the menu text flickers on the title
  screen, and leaves on the street blur ([#83](https://github.com/andrewrduncan/PriSm5/issues/83)). We are working on the title screen now.

### Call of Duty: Modern Warfare 4

- The dark block at the lower right of the picture is gone.
- The floor and the lamps of the first mission's shop are drawn; the floor is still too bright.
- Still wrong: black patches on the ceiling ([#68](https://github.com/andrewrduncan/PriSm5/issues/68)). It is slow, and it can still lose the graphics card.

### NBA 2K27

- Still wrong: right after the first load, the player in the main menu is torn for a few pictures ([#84](https://github.com/andrewrduncan/PriSm5/issues/84)).

## 0.2.5

Call of Duty: Modern Warfare 4 gets into its first mission without any test options, Resident Evil Requiem no
longer loses parts of its street, and Ghost of Yōtei flickers less.

### Updating

Open **Settings > Updates**, choose the **Stable** channel and select **Check now**. Settings and
saves stay where they are.

**The first two starts of a game after this update are slower**, as after 0.2.4: PriSm5 has to prepare the game's shaders
again. A small box in the corner shows that it is at work. Big games take longest; let it finish, what is prepared is kept.

### Resident Evil Requiem

- Parts of the street no longer go missing for single pictures ([#80](https://github.com/andrewrduncan/PriSm5/issues/80)).
- Still wrong: small things such as leaves on the ground flicker, and it flickers in the opening office scene; we are
  working on that now. Now and then a person's clothing is torn into long spikes for a single picture ([#81](https://github.com/andrewrduncan/PriSm5/issues/81)).

### Call of Duty: Modern Warfare 4

- **The first mission now starts with the standard settings.** Up to 0.2.4 the game stopped before it unless test options
  were on; the 0.2.4 notes should have said so. PriSm5 now turns on what this game needs by itself.
- The products on the shelves of the first mission's shop have their colours; most were black ([#68](https://github.com/andrewrduncan/PriSm5/issues/68)).
- Still wrong: black patches on the ceiling and a dark block at the lower right of the picture. It is slow, and it can
  still lose the graphics card.

### Ghost of Yōtei

- One cause of the flicker is repaired: people and haze could vanish for a single picture when the game changed the
  size of its fire and smoke layer.
- Bark and other surfaces no longer show coloured patches for a moment while their textures load.
- Still wrong: hair trails behind the head in motion ([#73](https://github.com/andrewrduncan/PriSm5/issues/73)), and dark blotches can show in smoke
  ([#74](https://github.com/andrewrduncan/PriSm5/issues/74)). Free play is still not reached.

### Other games

- When the graphics card's memory had been full for a moment, a game could stay slow until it was restarted. It now
  moves its data back once there is room.

## 0.2.4

Ghost of Yōtei has its faces and its ground back, and Call of Duty: Modern Warfare 4 loses the giant pieces that covered
the picture.

### Updating

Open **Settings > Updates**, choose the **Stable** channel and select **Check now**. Settings and
saves stay where they are.

**The first two starts of a game after this update are slower**, as after 0.2.3: PriSm5 has to prepare the game's shaders
again. A small box in the corner shows that it is at work. Big games take longest; let it finish, what is prepared is kept.

### Ghost of Yōtei

- Faces look like skin instead of fur ([#72](https://github.com/andrewrduncan/PriSm5/issues/72)).
- The ground is drawn in the opening scenes where it was missing.
- Still wrong: hair comes loose from the head for a moment when the camera or a head moves
  ([#73](https://github.com/andrewrduncan/PriSm5/issues/73)), the picture flickers in places, and one scene lacks its
  flowers and firelight. Free play is still not reached.

### Call of Duty: Modern Warfare 4

- The giant pieces that covered the picture in the first mission are gone, and many objects that were black have their
  colours ([#68](https://github.com/andrewrduncan/PriSm5/issues/68)). Some are still black, and it is slow.

### Resident Evil Requiem

- On Linux: the opening's city street, in play, at about 14 to 17 frames per second on a Radeon RX 9070 XT.
- Still wrong: now and then one person or object is torn into long spikes for a single picture.

### Other games

- Gran Turismo 7: the windscreen's frame and the mirror's rim are drawn whole.
- Resident Evil Requiem on the Mac: each picture takes slightly less time on the graphics chip
  ([#70](https://github.com/andrewrduncan/PriSm5/pull/70)).

## 0.2.3

Gran Turismo 7 drives, Ghost of Yōtei plays its opening, and Resident Evil Requiem reaches its first street on the Mac.

### Updating

Open **Settings > Updates**, choose the **Stable** channel and select **Check now**. Settings and
saves stay where they are.

**The first two starts of a game after this update are slower.** PriSm5 has to prepare the game's shaders again; a small
box in the corner shows that it is at work. Big games take longest: NBA 2K27 on Windows can stand still for one to three
minutes at a time, and its first start may take more than 15 minutes to reach a match. Let it finish: what is prepared is
kept. Making this much shorter is what we work on next.

### Gran Turismo 7

- Music Rally can be driven, at about 25 to 34 frames per second on a Radeon RX 9070 XT. 0.2.2 only reached the title.
- The sky, the light, the trees, the signs, the course map and all text are drawn.
- Still wrong: the driver's hands and gloves are black.

### Ghost of Yōtei

- Plays through its opening, at about 14 frames per second on a Radeon RX 9070 XT. Fire, torches and clothes are drawn.
- The touchpad works. The game uses it to write names on cloth; that scene can't be finished yet, so free play is not
  reached.
- Still wrong: faces and hair look furry, and dark shapes cross the picture.

### Resident Evil Requiem

- On the Mac: the opening's city street, in play, at about 11 frames per second on an M4 Max. A few coloured specks
  remain, and hair and wet ground do not match a PS5 yet.
- On Linux: all setup screens and the main menu, with clean text, and a new game starts. The street has not been reached
  there yet.

### Call of Duty: Modern Warfare 4

- The campaign menu, the opening film and the first mission start, offline. In the mission giant pieces still cover much
  of the picture, so it can't really be played yet ([#68](https://github.com/andrewrduncan/PriSm5/issues/68)).

### Every game

- Prepared shaders are kept when a setting of the graphics card changes. Before, such a change threw them away and the
  next start prepared them all again.
- The graphics card is lost less easily: some reads past the end of our graphics memory now give zeros instead. If it is
  still lost, the log says more clearly where.
- Demon's Souls: the bright specks in the picture have a likely cause and a fix ([#29](https://github.com/andrewrduncan/PriSm5/issues/29)). Tell us if you still see
  them.

## 0.2.2

NBA 2K27 has sound, a repaired arena and a much better frame rate. Games also make better use of video memory.

### Updating

Open **Settings > Updates**, choose the **Stable** channel and select **Check now**. Settings and
saves stay where they are.

**The first two starts of a game after this update are slower.** PriSm5 has to prepare the game's shaders again. In
NBA 2K27 on Windows the picture can stand still for up to a minute or so while the sound goes on; a small box in the
corner shows that shaders are being prepared. Let it finish: what is prepared is kept, and in our test the third start
ran without a stop longer than three seconds.

### New games that start

- Gran Turismo 7 now reaches its title screen, Marvel's Spider-Man 2 its first setup menu and SILENT HILL: The Short
  Message its opening notice. None of them is ready to play yet.

### NBA 2K27

- Has sound: music, commentary and the crowd ([#57](https://github.com/andrewrduncan/PriSm5/issues/57)).
- The glass of the club boxes is clear instead of green and garbled ([#50](https://github.com/andrewrduncan/PriSm5/issues/50)).
- The scoreboard and the boards along the court show their pictures ([#58](https://github.com/andrewrduncan/PriSm5/issues/58)).
- Runs at around 30 frames per second in play on a Radeon RX 9070 XT, with drops below that. Close-ups and cutscenes are
  slower ([#21](https://github.com/andrewrduncan/PriSm5/issues/21)).

### Every game

- A small box in the corner shows when PriSm5 is preparing shaders and how far along it is, also while the picture waits
  for one. **Shader progress** in the settings turns it off.
- Later starts no longer prepare the same shaders again. In NBA 2K27 on Windows this stopped the picture for more than
  ten minutes in all, in every start.
- Uses video memory better. Astro Bot sometimes ran at half its speed because of this: in those starts it went from
  about 18 to 36 frames per second on a Radeon RX 9070 XT.
- Linux: about 700 MB more video memory for images on a 16 GB card.
- Linux with a recent kernel and 20 GB of memory or more: data written by the graphics card could be lost.
- A save that is interrupted while it is written no longer damages the old one.
- HDR: peak, full-screen and black level can be set under **Settings**, and there is a calibration screen in the in-game
  panel.

### Known issues

- NBA 2K27 can look paler on an HDR TV than on a PS5 ([#54](https://github.com/andrewrduncan/PriSm5/issues/54)), and the hair of some players sparkles
  ([#51](https://github.com/andrewrduncan/PriSm5/issues/51)).
- Marvel's Wolverine is still slow ([#22](https://github.com/andrewrduncan/PriSm5/issues/22)).
- With 8 GB of video memory Galactic Racer is slow, about 14 frames per second in our test
  ([#24](https://github.com/andrewrduncan/PriSm5/issues/24)).
- Windows: a red flash can appear in Galactic Racer's opening flight ([#27](https://github.com/andrewrduncan/PriSm5/issues/27)).
- Ratchet & Clank: the character can fall through some floors ([#23](https://github.com/andrewrduncan/PriSm5/issues/23)).
- Madden NFL 27 can close while a match loads. It is rare; start the match again ([#37](https://github.com/andrewrduncan/PriSm5/issues/37)).
- All known issues, sorted by game, are in the [issue list](https://github.com/andrewrduncan/PriSm5/issues).

## 0.2.1

This version mainly fixes Madden NFL 27.

### Updating from 0.2.0

Open **Settings > Updates**, choose the **Stable** channel and select **Check now**. Settings and
saves stay where they are.

### Madden NFL 27

- Starts on Windows. With 0.2.0 it didn't ([#38](https://github.com/andrewrduncan/PriSm5/issues/38)).
- No longer gets slower the longer a match lasts. In our matches on a Radeon RX 9070 XT it ran at about 43 to 47
  frames per second ([#31](https://github.com/andrewrduncan/PriSm5/issues/31)).
- Shaded parts of the stadium are lit instead of nearly black
  ([#20](https://github.com/andrewrduncan/PriSm5/issues/20)).
- Pictures no longer turn plain gray when the camera changes
  ([#34](https://github.com/andrewrduncan/PriSm5/issues/34)).
- Letters in the score bar no longer go missing
  ([#36](https://github.com/andrewrduncan/PriSm5/issues/36)).
- Windows and Linux: red and blue are no longer swapped.

### Other games

- NBA 2K27 reaches a match on Windows and Linux, but it is far too slow to play, and in many starts the players
  are missing ([#21](https://github.com/andrewrduncan/PriSm5/issues/21),
  [#35](https://github.com/andrewrduncan/PriSm5/issues/35)).
- Fixed a rare crash in any game when the graphics card needed more than two seconds for one piece of work.

### Known issues

- Madden NFL 27 can close while a match loads. It is rare; start the match again
  ([#37](https://github.com/andrewrduncan/PriSm5/issues/37)).
- In Madden NFL 27, players can glow white for a moment when the camera changes, and small red or green
  glares can appear ([#34](https://github.com/andrewrduncan/PriSm5/issues/34)).
- The picture fixes above were tested on Windows and Linux, not yet on a Mac.
- Ratchet & Clank can run very slowly at the start of a new game, and the character can fall through some
  floors ([#23](https://github.com/andrewrduncan/PriSm5/issues/23)).
- The known issues of 0.2.0 with Galactic Racer and Astro Bot are still there.
- All known issues, sorted by game, are in the [issue list](https://github.com/andrewrduncan/PriSm5/issues).

## 0.2.0

> On Windows, Madden NFL 27 doesn't start with this version. 0.2.1 fixes it.

### Updating from 0.1.0

Open **Settings > Updates**, choose the **Stable** channel and select **Check now**. If you are on
**Developer**, you get the same changes there. Settings and saves stay where they are.

### Starting games

- Vulkan (Linux and Windows): the graphics card is asked for one 84 GB range of addresses, and the
  driver chooses where it lies. PriSm5 no longer depends on a fixed place. The range is address space, not memory.
- Windows on AMD: if a driver refuses or crashes on the request, a separate check finds out first and the game takes
  a slower way instead of ending. The check is repeated, so one failed try is not remembered.
- Windows: a game's own address range is claimed before anything else in its process can take part of it. When
  Windows had put something there, a game could run very slowly for the whole session.
- Fixed a start of STAR WARS Galactic Racer that could end at once.

### Video memory

- A limit on the video memory a game uses. It follows the card and what the driver grants.
- Images that only the graphics card has written keep their contents when they are removed to make
  room. Galactic Racer's picture could turn white and stay that way.
- Memory used by other programs is counted correctly on Windows.

### Advanced settings

- **Settings > Show advanced settings** shows settings most players never need: the graphics address
  range and the video memory limit. Each is automatic until you choose a value, and
  **Reset all to Automatic** takes your choices back.

### Games

- Astro Bot saves progress again, and waits less for the CPU.
- Fixed a loading stall in Ratchet & Clank caused by running out of open files, and an audio crash
  in Marvel's Wolverine.
- Fewer long pauses while shaders compile: PriSm5 looks further ahead for the ones a game needs, and
  a slow disk no longer holds up drawing.
- On Apple silicon, Astro Bot and Madden NFL 27 can reach gameplay. Madden NFL 27 can still lose the
  graphics device after a few minutes.
- On Apple silicon, Madden NFL 27's field and players keep their sunlight from every camera.

### The app

- The mouse pointer hides while you play with a controller, and comes back when you move the mouse.
- A progress bar shows a game starting, up to its first frame.
- The Xbox Guide button opens the in-game panel on Windows, and you can choose which buttons open it.

### Known issues

- Windows: a red flash can appear in Galactic Racer's opening flight over the track ([#27](https://github.com/andrewrduncan/PriSm5/issues/27)).
- Astro Bot can close on the way from the galaxy map into a level ([#19](https://github.com/andrewrduncan/PriSm5/issues/19)).
- The droid is missing in Galactic Racer's main menu ([#26](https://github.com/andrewrduncan/PriSm5/issues/26)).
- With 12 GB of video memory Galactic Racer runs at about half its speed. Smaller cards are still
  being tested ([#24](https://github.com/andrewrduncan/PriSm5/issues/24)).
- Madden NFL 27 still has picture faults. Shaded parts of the stadium are nearly black on every system
  ([#20](https://github.com/andrewrduncan/PriSm5/issues/20)). On Windows and Linux some colors are also swapped, and
  single pictures can turn blank or glaring ([#34](https://github.com/andrewrduncan/PriSm5/issues/34)). The Developer
  channel already has newer Madden fixes.
- All known issues, sorted by game, are in the [issue list](https://github.com/andrewrduncan/PriSm5/issues).

[Join the PriSm5 Discord](https://discord.gg/f5nU8nqPpE)

## Development notes before 0.1.0 (numbered 0.3.0 then, never published)

### One app

- PriSm5 takes in the setup app and, on Windows, the launcher: every package now holds
  PriSm5 and the game (`prism5-os.exe` and `prism5.exe` on Windows, PriSm5.app on macOS,
  `prism5-os` and `prism5` on Linux). `prism5-setup` and `prism5-launcher.exe` are gone.
- A game's options: **Install as an app** (a Mac app, a Linux app-menu entry or a Windows
  Start menu entry, with its own copy of the game, Compact or Folder copy), **Add to Steam**
  (a non-Steam game with the game's icon and background; it starts the installed app, or plays
  the copy in place with `prism5-os --play`; Steam is closed and reopened for it after asking),
  **Prepare shaders** (progress, stop and resume, threads, level tour, prepare after an update),
  **Saves** (restore backups, import, open the folders) and ownership of add-on content.
- Settings: the saves folder shared by every way of playing, **Display settings** (window mode,
  resolution and refresh rate, upscaler, render resolution, frame rate cap, settings suggested
  for this computer, reset), **This computer**, Open logs. On Windows also the NVIDIA DLSS
  download, moving the shader cache folder, and Uninstall PriSm5.
- Lists move with the controller and keyboard: choices change with left and right.
- Windows: PriSm5 starts games (with `--app`), reads controllers through SDL3 and comes back
  to the front when a game ends.
- Command line: `--play`, `--check`, `--prepare`, `--convert`.

### Ray tracing

- On AMD cards under RADV with the patch in `drivers/radv-bvh`, PS5 ray tests run as the card's
  own instruction (`VK_MESAX_shader_bvh_intersect_ray`) instead of arithmetic: Galactic Racer
  +2.5 to +3.9 % on a Radeon 8060S, GTA 6's ray-traced scenes +14 % on an RX 9070 XT (RDNA 4).
  Without the patched driver nothing changes. `DS_RT_HW=0` or `tune rt_hw 0` turns it off;
  `prism5 --bvh-check N` compares both ways on random rays. See docs/ray-tracing.md.

### Games and the shared layer

- Queues start in the clear-state context; null texture records read zero on every path.
- The PS5's `_a` image samples and gathers, and the VOP3 16-bit interpolations, are translated.
- Draws take the vertex index offset from GE_INDX_OFFSET too.
- MP3 sound decodes without an initialize job; the command processor submits before a REWIND
  stall; programs with more than 64 resources and pixel stages by target format share fewer
  translations wrongly; precompiled translations take less memory.
- A draw whose pixel stage does nothing runs without one, whatever pixel program the registers
  still hold (`tune noop_ps 0`: as before).
- A buffer a program writes through two views at once is written in place, so one view's copy no
  longer undoes the other's stores. Words a program reads beside the ones it writes count for the
  barriers.
- Image tables picked by records and pools, written image tables, 64-bit image atomics on float
  images, clip and cull distances, gathers on 3D images and stores to cube images are translated.
- Opus sound decodes (libopus); the audio convolution (ACM) runs FFT and reverb jobs.
- Faster recording: textures of a stage looked up together, per-draw questions answered from each
  thread's own memo, program analysis that shares its parts and is made once per program.
- Video memory: batch-start copies go back while it is short. Buffers whose length only the GPU
  knows are bound up to that length.
- Grand Theft Auto VI's support is in: the shared layer's part is always on, its own workarounds only
  when asked for (`DS_GTA_SLOT_FIX=1` avoids a crash at its title screen). See docs/compatibility.md.

### The app and packages

- The app is called PriSm5 now (it was PriSm5 OS), with a new icon. On a Mac it is PriSm5.app:
  delete the old PriSm5 OS.app, and add games again that you had added to Steam without
  installing them, as those entries start the old app. Program names, settings, saves and
  prepared shaders stay where they are.
- The controller acts only while PriSm5 has the focus; `--games` no longer replaces the saved
  games folder; a saves folder inside the games folder is refused (games could not start).
- Moving the shader cache folder and Uninstall PriSm5 wait for every running game, also one
  started from Steam or the Start menu, and never touch the games folder or installed games.
  Uninstall asks again before it deletes saves, and takes PriSm5's own Steam entries out.
- Saves in a folder you chose yourself are never removed: Uninstall PriSm5 keeps them and says where
  they are, and an installed game is not uninstalled while saves are kept in its folder.
- "Stop using per-game folders" asks first, and Settings can turn them on again.
- `--play` (what Steam entries run) says why a game did not start, and a crash is no longer
  reported as success. Windows: PriSm5 has its icon, a Monitor choice, and prints in a terminal.
- Packages read in order are read ahead fully, for several files at once; a damaged package with
  a huge block count is refused instead of stopping a debug build.

## Development notes before 0.1.0 (numbered 0.2.0 then, never published)

### PriSm5 OS

- In the release packages: PriSm5 OS.app beside PriSm5.app on macOS, `prism5-os` beside the game
  on Linux (not yet on Windows, where the game does not take `--app`). CI builds and tests it on
  all three.
- One copy at a time: starting it again brings the open one to the front.
- The game row fills the screen before it scrolls, with arrows and a count when there are more
  games than fit.
- `.pkg` games (debug, "fake" packages of a full game) are listed with their art and play in
  place, and a folder or `.pkg` game can be converted to a `.zar` (Triangle, then Convert to
  .zar), checked byte for byte, with the choice to keep or delete the original.
- When a game started from PriSm5 OS ends, PriSm5 OS comes back to the front (macOS too).
- Start games fullscreen only chooses how a game opens: its Window Mode setting still changes it.

### In the game

- The in-game menu opens on a Quit tab (Quit Game, or Quit to PriSm5 OS, and Return to Game,
  with a confirmation); L1 and R1 switch to Settings.
- macOS: Window Mode offers Fullscreen (the display taken directly, no Space) beside Borderless
  Fullscreen and Windowed.
- `.pkg` packages are read in place everywhere a `.zar` is: the setup app, its check, and the
  game (`prism5-setup --convert` makes a `.zar` from a folder or package). The package reader is
  PriSm5's own, in Rust (crates/ps5pkg); its sources are credited in THIRD_PARTY.md.

### Games and the shared layer

- Movies: H.264 with B-frames, levels above 5.2, and movies named relative to the engine's
  folder.
- Functions and imports newer games need (GTA 6, SAROS), sound queue and AJM fixes, and PlayGo
  chunks read from the package.
- GPU: many command processor, memory and texture fixes and speedups; Metal draws NGG primitive
  shaders as mesh pipelines. Linux builds can use profile-guided optimization.
- Progress in SAROS, Ghost of Yotei, Marvel's Wolverine and STAR WARS Galactic Racer: see the
  compatibility list.

## 0.1.0

The first release of PriSm5. It runs PS5 games natively: on Linux and Windows through Vulkan,
and on macOS (experimental) through Metal. Linux comes first; Windows is built by CI but not yet
tested on Windows hardware.

### Games

- Any PS5 game can be added: a game profile names a title's settings, and the libraries a game
  ships are loaded from its own files.
- Demon's Souls (PPSA01341, and the US release PPSA01342) is playable.
- Astro Bot, Ratchet & Clank: Rift Apart and STAR WARS Galactic Racer are in early bring-up: they
  start, but are not playable yet.

### Setup app

- A new setup app for Linux, macOS and Windows: Play, and Install a game as an app of the system.
- Settings page: window mode, output and render resolution, upscaler, and a frame rate cap whose
  Automatic setting holds 60 where the game can, else 30.
- Saves page: saves by game, backups, restore, import, and where the saves are kept.
- Prepare shaders: compiles a game's shaders in the background, with progress, time left, Stop
  and resume, so play starts without compile stutter.

### PriSm5 OS

- A console-style home screen for all your games (`prism5-os`, Linux first): a row of tiles with
  each game's own icon and background from your copy, recently played first, Play and the game's
  options with a controller, Settings for the games folder, a saves folder of each game's own,
  and the PriSm5 program. The other way to play stays the setup app's one app per game.

### In the game

- Nothing is added to the game any more: the PC tab in its SETTINGS screen, the trophy pop-up
  and the added menu items are gone (docs/content-policy.md). Settings live in the Advanced
  Settings panel of the game's window. Wide screens show 16:9 with bars.
- Fullscreen toggles with Ctrl+F (⌘F on macOS).

### Linux

- Guest memory reaches the GPU as dma-bufs where amdgpu refuses host pointers.
- Video memory and the GTT are kept within their combined room, which avoids lost GPU devices
  on cards with less memory.
- HDR output follows the system's HDR state; fullscreen works under Gaming Mode (gamescope);
  controllers are found again when plugged in later.
- FSR 3 frame generation builds and runs (scripts/linux-build-framegen.py).
- Faster submission to the GPU (batches coalesced into fewer kernel calls).

### macOS (experimental)

- A native Metal 4 renderer replaces MoltenVK, with MetalFX upscaling and frame generation and
  a memory budget for unified memory. The game's own code runs under Rosetta 2.

### Compatibility

- Much wider coverage of the PS5's GPU programs: 16-bit and packed math, 64-bit atomics, wave64
  programs, the global data share, calls and computed jumps, 3D and linear textures, more
  surface formats and tiling modes, depth bounds, polygon modes and MSAA resolves.
- More of the PS5's system libraries: fonts, JSON, save data (both APIs), video playback with
  H.264 (OpenH264), audio decoding, and many smaller calls the new games need.

### Moving from Regaliant

- PriSm5 began as a fork of Regaliant (see the README's credits). On the first start, settings,
  saves and prepared shaders move from the Regaliant folders to the PriSm5 ones.
- The launcher's update check is off until PriSm5's releases have a signing key of their own.
