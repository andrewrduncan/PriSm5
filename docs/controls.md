# Controls

[Back to the main page](../README.md)

Xbox and other XInput controllers work like the PS5 pad, with their own button prompts. PlayStation controllers (DualSense, DualSense Edge and DUALSHOCK 4) work directly over USB or Bluetooth, without Steam Input, with the game's own button prompts, vibration and light bar. Connect controllers at any time. All connected controllers play as one pad, so Steam Input can stay on with its default layout. If you remapped buttons in Steam Input or DS4Windows, turn it off for this game: the game also reads the controller itself, so the original buttons press too.

## Keyboard

A controller is the way to play. The keyboard is a basic fallback: its default keys were laid out for Demon's Souls, some buttons have no key until you set one (R2 and L3 among them), and no other game's layout has been made or tested.

The game reads no mouse: the PS5 game does not support one, so neither does the port. The mouse works only in the port's own Advanced Settings panel and save list.

Defaults, Dark Souls III-style:

| Action | Keys |
| --- | --- |
| Move | W A S D |
| Walk | Left Alt |
| Camera | I J K L |
| Dash (hold), roll, back in menus | Space |
| Parry | Left Ctrl |
| Two-hand | F |
| Use item | R |
| Interact, confirm | E or Enter |
| Lock on | Q |
| Tool belt | G |
| Menu | Escape |
| Switch spells, items and weapons | Arrow keys |
| R1 / L1 (also next and previous page in menus) | Shift + Right / Shift + Left |
| Advanced Settings (the port's settings) | F2, ⌘, (macOS) |
| Fullscreen | F11, Alt+Enter, ⌘F (macOS) or Ctrl+F |

Attack, strong attack and guard were on the mouse buttons and have no other default key: bind them (`r1`, `r2`, `l1`) in `controls.txt` in the settings folder, where all keys are set. Mouse lines in an older `controls.txt` are ignored.

Your character's name is typed into a box in the game's window. With a controller the box shows a keyboard: the d-pad moves, A types, X erases and Menu confirms.

## Advanced Settings

The port's own settings panel (frame rate limit, render scale, window mode, upscaler, sharpening: [Settings](settings.md)) works fully with a controller, as well as with the keyboard and mouse (the mouse works here, not in the game).

| | Controller | Keyboard and mouse |
| --- | --- | --- |
| Open or close | PS / Guide button (a tap: holding it, to switch the controller off, does not open the panel), or hold View and Menu (Create and Options) for a second | F2, or ⌘, and **Settings…** in the app menu on macOS |
| Choose a setting | D-pad or left stick up and down | Up and Down (W, S), mouse wheel, click a row |
| Change its value | D-pad or left stick left and right | Left and Right (A, D), click the arrows |
| Apply the changes | Cross / A | Enter (Space, E), the Apply button |
| Close (drops changes not applied) | Circle / B | Esc (Backspace), the Close button, right click |

While the panel is open the game keeps running and gets no input. Clicking in it works on macOS and Linux.

The PS / Guide button may also belong to the system:

- **Steam** (SteamOS's Gaming Mode, Big Picture, or a game started from Steam): Steam's overlay opens on the same press, so there the PS / Guide button is left to Steam and **holding View and Menu opens the panel** (the Automatic choice, below).
- **Windows:** Xbox Game Bar may open on the same press. Turn that off in Settings, Gaming, Game Bar ("Allow your controller to open Game Bar"), or choose View + Menu only. An Xbox controller's Guide button needs XInput 1.4 (every Windows 10 and 11 PC has it); without it, hold View and Menu.
- **macOS:** the system may take the PS button for itself (System Settings, Game Controllers).

**Which buttons open the panel** is a choice in PriSm5 OS, Settings, **Open the in-game menu with**:

| Choice | Opens the panel |
|---|---|
| Automatic (the default) | Under Steam: View + Menu held. Elsewhere: the PS / Guide button, or View + Menu held |
| PS / Guide or View + Menu | Either, also under Steam |
| PS / Guide button only | The PS / Guide button; View and Menu held together reach the game as usual |
| View + Menu only | View + Menu held, everywhere |

Games started without PriSm5 OS use Automatic.
