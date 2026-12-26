# Known issues

[Back to the main page](../README.md)

These are known issues of Demon's Souls, the first title, and of the platforms. Other games' are in the [compatibility list](compatibility.md).

- The frame rate is below 60 in the busiest places: about 40 to 55 fps on the tested PC.
- In a window on a 144 or 165 Hz screen the game shows an even 48 or 55 fps. Borderless or fullscreen with G-SYNC or FreeSync, or a 120 Hz screen, gives 60 ([more](settings.md#frame-rate-and-refresh-rate)).
- The shader preparation covers what the game meets while it plays itself: the levels, their enemies and bosses, and the cutscenes. Shaders it did not meet (rare effects, spells) still compile on first sight, and some of those compiles stutter. On a slower PC the preparation takes longer than an hour, and PriSm5 says how long. A level's first arrival can pause briefly. Later visits do not compile them again.
- Areas, bosses and the story were reached by the developer's shortcuts in testing. A full playthrough has not been made.
- Water outside the Nexus can show bands. Some other rare picture faults are known.
- The sky in the opening cutscene is a little darker than on PS5. Some light shafts look softer too.
- On Linux the picture can look pale on an HDR TV, depending on how the desktop and the TV handle HDR. On Windows it looked right on the same TV. The black, peak and full-screen levels can be set under **Settings**.
- On Linux, AMD graphics are what PriSm5 is tested on (Radeon RX 9070 XT and 8060S). On Windows, the RX 9070 XT is tested. Intel graphics have not been tested on either.
- On graphics cards with 12 GB or less the game can run short of graphics memory in busy places. It then keeps some textures in system memory, and the frame rate there can drop. Earlier Linux builds showed picture corruption under a simulated 8 GB limit and a stop on a 12 GB card. The 0.1.0 release includes a memory fix that still needs testing on real cards of those sizes.
- On cards with 6 GB or less, large textures are drawn at half resolution so they fit. On cards with 4 or 5 GB the game also keeps its large images in system memory from the start. It runs, but slowly. Cards with less than 4 GB have not been tested.
- PCs with 16 GB of memory have not been tested on a real PC. A simulation of one played the tested levels. 32 GB is recommended.
- Online features (messages, bloodstains, co-op and invasions) are not available. The game plays offline.
- Linux runs natively ([guide](linux.md)), built from source. Proton and the Steam Deck have not been tested.
- The macOS 0.1.0 release already runs natively on Apple silicon, avoiding the address conflict with Rosetta at 12 GiB. Astro Bot and Madden NFL 27 reached gameplay in a later build. Madden can still lose the graphics device.

Found a bug that is not here? See [how to report a bug](report-a-bug.md).
