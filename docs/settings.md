# Settings and saves

[Back to the main page](../README.md)

## Settings

- The port adds nothing to the game's own menus ([content policy](content-policy.md)); the game's SETTINGS screen has the game's own settings only. The port's settings are kept in `pcsettings.txt` in the settings folder.
- In the game's window: **Advanced Settings** sets the port's settings while the game runs. Open and close it with F2, with **Settings…** in the app menu (⌘,) on macOS, with the controller's PS / Guide button, or by holding View and Menu together for a second (Create and Options on a PlayStation controller). It is drawn over the game's picture, never into the game's menus; the game keeps running behind it and gets no controller or keyboard input while it is open. See [Controls](controls.md#advanced-settings) for moving in it.
- Its tabs are the app's (below) but Folders: Quit Game, Console (HDR and Calibrate HDR), Display (Frame Rate Limit, Window Mode, Sharpening, Texture Memory; on Windows also the monitor and the screen's refresh rate), Controller (touch mode), System and Advanced. A tab with nothing on this system is left out. L1 and R1 move between them; Apply applies the changes waiting on every tab. macOS and Linux have Windowed and Borderless Fullscreen.
- Every change takes effect at once, with no restart, and is kept in `pcsettings.txt`, the same file the app writes. Changed values are marked until you apply them; closing the panel drops changes not applied.
- Every setting is global: one value for all games.

### The PriSm5 app's Settings

In [the PriSm5 app](prism5-os.md), Settings has six tabs. L1 and R1 (LB and RB; Q and E or Page Up and Page Down on a keyboard) move between them.

**Console**: what PriSm5 tells games about your console and TV. Each game decides what to do with it; changes take effect the next time a game starts.

- **TV resolution** (4K or 1080p): only some games ask for this; at 1080p some of them may draw less and run faster, others look the same or softer. A game asks when its `sce_sys/param.json` has bit 4 of `attribute3` set (likely, not proven on a real PS5); any other game always hears 4K.
- **HDR**: Automatic or Off. While it is not Off, **HDR range maximum**, **HDR peak brightness**, **HDR full-screen brightness** and **HDR black level** tell games that use HDR about your screen; find them with Calibrate HDR in the in-game menu.
- **Reset**: these back to their defaults, nothing else.

**Display**: how games are shown on this screen.

- **Window mode**: a window, borderless fullscreen (the default) or (Windows) exclusive fullscreen. Safe mode always starts in a window. It is the only fullscreen setting: the app's old "Start games fullscreen" was moved to it once (on: your fullscreen kind, else borderless; off: a window).
- **Monitor**: the monitor games open on, when there is more than one.
- **Screen refresh rate** (Windows, exclusive fullscreen): your screen's own refresh rate; games are not told about it. Games always run at the desktop's resolution.
- **Frame rate limit**: 60 fps is the game's own. 30 gives a steadier picture and less heat if a game can't hold 60; it doesn't make a slow game faster. Uncapped: some games may run too fast. Automatic keeps 60 where this computer holds it and 30 where it does not.
- **Sharpening**: changes the finished picture only.
- **Texture memory**: smaller textures, less video memory.
- **Reset**: these back to their defaults, nothing else.

**Controller**: touch mode and the buttons that open the in-game menu ([Controls](controls.md)).

**Folders**: games, add-ons and saves folders, and on Windows the shader cache folder.

**System**: Shader progress, Build shaders before playing, the two pause settings, This computer, Updates, Add PriSm5 to Steam, logs and Quit.

**Advanced**: change these only if a game has problems; a wrong choice can stop games from working. Graphics address range, Video memory limit and Shaders still compiling (Windows and Linux), and the PriSm5 program. **Reset all to Automatic** resets only these.

Every setting is global: one value for all games. A game with a folder of its own (per-game folders from older versions) keeps only its saves and shaders there; PriSm5 gives it the shared settings at each start, and what its in-game panel changed becomes the shared setting when it ends.

PriSm5 has no render resolution, upscaler or output resolution setting: a PS5 game chooses its own render size. Values an older version kept for them, or for frame generation, aspect ratio and menu size, are not used.

## Frame rate and refresh rate

The game runs at the same speed at every frame rate. With the 60 limit each frame stays on the screen for the same number of refreshes, so motion stays even:

- At 60, 120 or 240 Hz the game shows 60 frames a second.
- With G-SYNC or FreeSync it shows 60 in borderless or exclusive fullscreen.
- In a window on a 165 Hz or 144 Hz screen it shows an even 55 or 48 (G-SYNC is often on only for fullscreen). For 60 there, use borderless or exclusive fullscreen with G-SYNC or FreeSync, or set the screen to 120 Hz.
- Exclusive fullscreen with Screen refresh rate on Automatic picks a rate where 60 fits, unless the screen has G-SYNC or FreeSync.

## Saves and files

- Settings and saves are in '%APPDATA%\PriSm5'. Before a session first changes a save, the game copies it to 'save-backups' there. A game's **Saves** page in PriSm5 (the game's options) restores a backup.
- Saves made in another program, or a decrypted PS5 save: on a game's **Saves** page in PriSm5, **Import saves…** asks for the folder that holds them, such as that program's own folder. Save folders copied into the save folder by hand are found at the next start too. The saves an import replaces are kept in 'save-backups'.
- To play on with a decrypted PS5 save: put its folder (for example 'PPSA01341', holding 'SAVEDATA0PlayerProfile0' and 'SAVEDATA0OptionsProfile0', each with a 'USR-DATA' file, or the same folders named 'sdimg_SAVEDATA...') into a folder named 'PS5 Saves' in '%APPDATA%\PriSm5'. Set `Setting_PC_ImportSaves = 1` in 'pcsettings.txt' in the settings folder, then start the game. The saves it replaces are kept in 'save-backups'.
- The pre-order and Digital Deluxe add-ons: put your own add-on packages (the .pkg files, such as 'EP9000-PPSA01341_00-DEMONSSOULSGIFT1.pkg' and '...GIFT2.pkg', or the folders unpacked from them) into a folder named 'Add-ons' in your settings folder, '%APPDATA%\PriSm5\Add-ons' (that is 'AppData\Roaming\PriSm5\Add-ons' in your user folder). Typing '%APPDATA%\PriSm5' into File Explorer's address bar opens that 'Roaming\PriSm5' folder. An 'Add-ons' folder in '%LOCALAPPDATA%\PriSm5' (under 'AppData\Local') or next to 'prism5.exe' works too. The game finds them when it starts, and its log says what it found. Without them it finds none.
- The add-ons' items go to Stockpile Thomas's storage in the Nexus when a character loads (Organise storage). The pre-order's weapon is under the weapons tab, not under items. The game gives the Digital Deluxe items only to characters created while the add-ons are in place: a character made before you added them gets the pre-order's weapon but not those.
- Logs and prepared shaders are in '%LOCALAPPDATA%\PriSm5'. PriSm5's **Settings > Open logs** opens them.
- An empty file named 'portable.txt' next to 'prism5.exe' keeps everything in a 'user' folder beside it.
- When the game cannot go on, it says so and names its log folder. Logs leave out your user name, your computer's name and your profile folder.
