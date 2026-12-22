# Install, update and uninstall

[Back to the main page](../README.md)

## What you need

- Windows 10 or 11, 64-bit.
- A graphics card with a Vulkan 1.3 driver.
- A processor with AVX2: Intel from the Haswell generation (2013) on, or AMD Ryzen.
- Your own copy of Demon's Souls for PS5 (PPSA01341, or the US release PPSA01342) at version 01.007.000, as a folder that holds sce_sys, the game's data folders and eboot.bin, or as a .zar archive of that folder (see [Save disk space](#save-disk-space-with-a-zar-archive)). The executable eboot.bin and the libraries libc.prx and libSceNpCppWebApi.prx in sce_module must be decrypted (in the folder itself or in its decrypted folder), as plain ELF files or in their SELF containers with the segments decrypted.
- Up to 5 GB of disk space for prepared shaders.

See [System requirements](requirements.md) for what was tested.

## Install

1. Download `PriSm5-<version>.zip` from the [latest release](https://github.com/andrewrduncan/PriSm5/releases/latest).
2. Right click the zip, choose **Extract All...**, and pick a folder, for example 'C:\Games\PriSm5'.
3. Start 'prism5-os.exe', [the PriSm5 app](prism5-os.md). If Windows says "Windows protected your PC" (the programs are not code-signed), click **More info**, then **Run anyway**.
4. Choose the folder that holds your games: game folders, .zar archives or debug .pkg packages. PriSm5 shows each game as a tile, and greys out one it cannot use, with the reason.
5. Choose the game and press Cross / A (or Enter) to play. To prepare its shaders ahead, open the game's options (Triangle / Y, or Tab) and choose **Prepare shaders**: it compiles the shaders the game's store knows, in the background. It can be stopped and continued later.

The game's options also **Install as an app** (a copy of the game with its own Start menu entry) and **Add to Steam** ([the PriSm5 app](prism5-os.md#install)).

## Save disk space with a .zar archive

PriSm5 can pack a game folder or package into one .zar archive, which the game reads in place. With the tested copy the archive takes 54 GB instead of the folder's 82 GB.

1. In the game's options, choose **Convert to .zar**. The archive is made beside the game, so that drive needs about two thirds of the folder's size free.
2. Wait. On the tested PC it took about 3 to 4 minutes. You can stop it, and quitting PriSm5 stops it too. An unfinished archive is removed.
3. When it is done, PriSm5 asks whether to keep the original or delete it. The archive takes the game's place in the list. Prepared shaders, settings and saves carry over.

An archive made by another tool should work too if it holds the game folder (the one with eboot.bin and sce_sys) at its top or one folder down. Put it in the games folder.

**PS5 packages (.pkg).** PriSm5 also reads a debug ("fake") package of a full game in place, with its executable and libraries decrypted: put it in the games folder like a .zar archive. Retail packages (encrypted with a key that is not available) and patch or update images are not supported. PriSm5 (**Convert to .zar** in the game's options, or `prism5-os --convert <file.pkg>`) converts a package into a .zar archive, checked byte for byte against the package, which is kept until you delete it. The archive can be larger than the package.

**What you trade.** Measured on the tested PC (Ryzen 9 5900X, RTX 4090, both copies on the same NVMe drive):

| | Game folder | .zar archive |
| --- | --- | --- |
| Disk space | 82 GB | 54 GB |
| Starting the game | | about 2 s faster |
| A level's first load in a session | | the same or faster: up to 3 s on one level, 0.5 s on average |
| Reloading a level whose data is still in memory | 8.0 s | 8.3 s |
| Frame rate while playing | 47.6 fps | 47.7 fps |
| Stutter | the same | the same |

The processor decompresses the archive while the game reads it. From the drive it still loads at least as fast, because there is a third less to read and one file instead of thousands. When Windows still holds the data in memory, decompressing makes a reload about 0.3 s slower. Slower drives and processors were not measured.

## Update

PriSm5 updates itself: **Settings > Updates** chooses the channel (Developer or Stable) and checks; a newer build shows on the home screen and installs when you choose **Install and restart** ([how it works](prism5-os.md#updates)). By hand: unzip the new release over the old one or into a new folder, and start its 'prism5-os.exe'. (Versions up to 0.2 had 'prism5-launcher.exe' instead: delete it.) Settings, key bindings and saves are in '%APPDATA%\PriSm5', which every version uses. Prepared shaders in '%LOCALAPPDATA%\PriSm5' carry on too.

## Uninstall

In PriSm5, **Settings > Uninstall PriSm5…** removes PriSm5's settings, logs and prepared shaders (your saves too only if you ask), then shows the folder to delete. Or delete the folder yourself. Settings and saves are in '%APPDATA%\PriSm5', logs and prepared shaders in '%LOCALAPPDATA%\PriSm5'.

To keep everything in one place instead, put an empty file named 'portable.txt' next to 'prism5.exe'. Settings, saves, logs and prepared shaders then go to a 'user' folder beside it, and deleting the game's folder removes them all. To keep your saves and settings, first copy what '%APPDATA%\PriSm5' holds into that 'user' folder.
