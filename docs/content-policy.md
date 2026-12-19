# Content policy: the port does not change the game's content

[Back to the main page](../README.md)

PriSm5 runs the game's own code and data. What it changes is limited to **translation variables**: how our layer runs the game on a PC. These cover the render and output size, upscaler, sharpening, frame rate limit, window mode, HUD size, the game's own render values (for example shadow distance), audio output and the input mapping. Each one is a value our layer reads (`pcsettings.txt`, environment variables). None of them is drawn into the game or added to its files.

The port **does not add content to the game**:

- no menu items, tabs or pages added to the game's menus,
- no edited copies of the game's UI files, text or glyph textures,
- no pop-ups or buttons drawn into the game's HUD,
- no button prompts other than the game's own.

Where players set translation variables:

- **The PriSm5 app** picks the defaults for a game build (Settings > Display settings).
- **Advanced Settings**, in the game's window (the app menu's Settings…, ⌘, on macOS, F2, the controller's PS / Guide button, or View and Menu held together), changes them while the game runs. It is drawn by the port as a window panel, never into the game's own UI.
- **Fullscreen**: F11, Alt+Enter, ⌘F on macOS or Ctrl+F on Linux and Windows.

Both share `pcsettings.txt`.

Compatibility fixes are a separate thing: byte-checked hooks that make the PS5 code run correctly on a PC (file system, threads, timing). They keep the game's behaviour and are listed in the log (`title fixes:`), each switchable with `DS_TITLEFIX`.

Until 2026-12-10 the port built a PC tab into the game's SETTINGS screen and also added:

- trophy pop-ups,
- an Exit Game item and a Save and Quit button,
- keyboard and Xbox glyphs,
- wide-screen UI layouts,
- quality presets.

All of these are removed. Wider-than-16:9 screens now show 16:9 with bars, because a wider view needs the game's UI files rewritten.
