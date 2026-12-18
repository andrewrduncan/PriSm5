# Changelog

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
