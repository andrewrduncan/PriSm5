//! Main-thread SDL Wayland/X11 window, surface creation and input for the shared renderer.
#[cfg(gpu_vulkan)]
use ash::vk;
use sdl3::event::{Event, WindowEvent};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

#[derive(Default, Debug)]
pub struct Input {
    pub keys: HashSet<sdl3::keyboard::Scancode>,
    /// The mouse over the window (logical points): for the port's own panel and save list
    /// only. The mouse is not the game's.
    pub pointer: (f32, f32),
    pub pad_buttons: HashSet<sdl3::gamepad::Button>,
    pub pad_axes: HashMap<sdl3::gamepad::Axis, i16>,
}

// The cursor follows `crate::cursor` (hidden from the start and while the controller is in use;
// in fullscreen after three seconds without mouse activity). Ignore small stick noise when
// choosing the last input device, so a resting controller cannot hide a mouse being used in the
// port's panel.
fn cursor_pad_axis(old: i16, value: i16) -> bool {
    (value as i32).abs() > 8000 && ((old as i32).abs() <= 8000 || (value as i32 - old as i32).abs() > 512)
}

struct State {
    hidden: bool,
    cursor_visible: bool,
    focused: bool,
    text_active: bool,
    swallowed: HashSet<sdl3::keyboard::Scancode>,
    pub window: sdl3::video::Window,
    events: sdl3::EventPump,
    pads: HashMap<sdl3::joystick::JoystickId, sdl3::gamepad::Gamepad>,
    gamepads: sdl3::GamepadSubsystem,
    active_pad: Option<sdl3::joystick::JoystickId>,
    /// When the gamepads SDL lists were last checked for ones not open (`rescan_pads`).
    pad_scan: std::time::Instant,
    _video: sdl3::VideoSubsystem,
    _sdl: sdl3::Sdl,
    pub input: Input,
    /// The title as made, and the last frame-rate sample (time, flips): the title shows the
    /// game's frames per second, once a second.
    title: String,
    fps_at: (std::time::Instant, u64),
}

impl State {
    /// Once a second, opens the gamepads SDL lists that are not open. An open at the hotplug
    /// event can fail: a controller powered off and on again (or a receiver replugged) comes back
    /// as a new device whose node udev makes readable a moment later, and the game then ignored
    /// it for the rest of the session (2026-12-13, an 8BitDo on SteamOS).
    fn rescan_pads(&mut self) {
        if self.pad_scan.elapsed() < std::time::Duration::from_secs(1) {
            return;
        }
        self.pad_scan = std::time::Instant::now();
        let Ok(ids) = self.gamepads.gamepads() else { return };
        for id in ids {
            if self.pads.contains_key(&id) {
                continue;
            }
            if let Ok(pad) = self.gamepads.open(id) {
                crate::info!("SDL gamepad opened on a later try: {:?}", pad.name());
                self.pads.insert(id, pad);
            }
        }
    }
    pub fn new(hidden: bool, title: &str, width: u32, height: u32) -> Result<Self, String> {
        let sdl = sdl3::init().map_err(|e| e.to_string())?;
        let video = sdl.video().map_err(|e| e.to_string())?;
        // SDL's default selects the available compositor backend; SDL_VIDEO_DRIVER can force
        // wayland or x11. No protocol code, mouse grab or focus request lives in this backend.
        // (The window's place and size when it last closed, while it is still on a display.)
        // (Not in a gamescope session (SteamOS Gaming Mode): the place kept is the desktop's, and
        // gamescope fits the window to the screen, so a desktop-shaped one shows black bars.)
        let placed = if hidden || gaming_session() { None } else { placement::restore(&video, width, height) };
        let (width, height) = placed.map_or((width, height), |p| (p.w, p.h));
        // (Opened at the output's aspect: a window kept in another shape (tall and narrow, a
        // user-reported portrait one) takes the output's height for its width. Not a maximized one,
        // which takes the display's shape.)
        let (width, height) = if placed.is_some_and(|p| p.maximized) { (width, height) } else { output_aspect_size(width, height) };
        let mut builder = video.window(title, width, height);
        if let Some(p) = placed {
            builder.position(p.x, p.y);
            if p.maximized {
                builder.maximized();
            }
        }
        #[cfg(all(gpu_vulkan, not(all(target_os = "macos", feature = "metal-native"))))]
        builder.vulkan();
        #[cfg(gpu_metal)]
        builder.set_flags(builder.flags() | sdl3::video::WindowFlags::METAL);
        builder.resizable().high_pixel_density();
        if hidden {
            builder.hidden();
        }
        let window = builder.build().map_err(|e| e.to_string())?;
        // The app menu's Settings… item (⌘,) opens the Advanced Settings panel.
        #[cfg(target_os = "macos")]
        if !hidden {
            app_menu::install();
        }
        // The Metal presenter's layer: a Metal view on the window (kept for the process).
        #[cfg(gpu_metal)]
        unsafe {
            let view = sdl3::sys::metal::SDL_Metal_CreateView(window.raw());
            if view.is_null() {
                return Err(format!("SDL_Metal_CreateView: {}", sdl3::get_error()));
            }
            METAL_LAYER.store(sdl3::sys::metal::SDL_Metal_GetLayer(view), Ordering::Release);
        }
        // Finish fallible SDL initialization before transferring Vulkan ownership to Self.
        let input = (|| {
            let events = sdl.event_pump().map_err(|e| e.to_string())?;
            let gamepads = sdl.gamepad().map_err(|e| e.to_string())?;
            let pads = gamepads
                .gamepads()
                .map_err(|e| e.to_string())?
                .into_iter()
                .filter_map(|id| gamepads.open(id).ok().map(|pad| (id, pad)))
                .collect();
            Ok::<_, String>((events, gamepads, pads))
        })();
        let (events, gamepads, pads) = input?;
        Ok(Self {
            hidden,
            cursor_visible: true,
            focused: false,
            text_active: false,
            swallowed: HashSet::new(),
            window,
            events,
            pads,
            gamepads,
            active_pad: None,
            pad_scan: std::time::Instant::now(),
            _video: video,
            _sdl: sdl,
            input: Input::default(),
            title: title.to_string(),
            fps_at: (std::time::Instant::now(), crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed)),
        })
    }

    /// Pumps on the main thread. Returns false on a window-close request.
    pub fn poll(&mut self) -> bool {
        if self.hidden || crate::input::SYSTEM_OFF.load(Ordering::Relaxed) {
            // Relay windows neither consume physical controls nor send controller rumble.
            return !self
                .events
                .poll_iter()
                .any(|e| matches!(e, Event::Quit { .. } | Event::Window { win_event: WindowEvent::CloseRequested, .. }));
        }
        let dt = self.fps_at.0.elapsed().as_secs_f64();
        if dt >= 1.0 {
            let flips = crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed);
            let fps = flips.saturating_sub(self.fps_at.1) as f64 / dt;
            self.fps_at = (std::time::Instant::now(), flips);
            // With frame generation: the frames shown too (the title's plus the generated ones).
            static GENERATED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let g = crate::gpu::framegen::telemetry()[0];
            let shown = g.saturating_sub(GENERATED.swap(g, Ordering::Relaxed)) as f64 / dt;
            let title = if shown > 0.5 { format!("{} — {fps:.1} fps, {:.1} shown with frame generation", self.title, fps + shown) } else { format!("{} — {fps:.1} fps", self.title) };
            let _ = self.window.set_title(&title);
        }
        placement::save_if_due(&self.window, false);
        for event in self.events.poll_iter() {
            match event {
                Event::Quit { .. }
                | Event::Window {
                    win_event: WindowEvent::CloseRequested,
                    ..
                } => {
                    placement::save_if_due(&self.window, true);
                    return false;
                }
                Event::Window {
                    win_event: WindowEvent::FocusLost,
                    ..
                } => {
                    self.focused = false;
                    crate::userpause::focus(false);
                    self.swallowed.clear();
                    self.input.keys.clear();
                }
                Event::Window {
                    win_event: WindowEvent::FocusGained,
                    ..
                } => {
                    self.focused = true;
                    crate::userpause::focus(true);
                    crate::hle::libs::savedata::note_activation();
                }
                Event::Window { win_event: WindowEvent::DisplayChanged(_), .. } => {
                    note_display(&self.window);
                    RESIZED.store(true, Ordering::Release);
                }
                Event::Window { win_event: WindowEvent::PixelSizeChanged(_, _), .. } => {
                    RESIZED.store(true, Ordering::Release);
                    note_window_event(&self.window, "pixel size changed");
                }
                Event::Window { win_event: e @ (WindowEvent::Moved(..) | WindowEvent::Resized(..) | WindowEvent::Maximized), .. } => {
                    placement::changed();
                    if !matches!(e, WindowEvent::Moved(..)) {
                        note_window_event(&self.window, if matches!(e, WindowEvent::Maximized) { "maximized" } else { "resized" });
                    }
                }
                // (Hidden from view: macOS stops returning the window's drawables, so presents
                // block; they are skipped meanwhile, `gpu::vk::present`.)
                Event::Window { win_event: e @ (WindowEvent::Occluded | WindowEvent::Hidden | WindowEvent::Minimized), .. } => {
                    if !OCCLUDED.swap(true, Ordering::AcqRel) {
                        note_window_event(&self.window, &format!("out of view ({e:?})"));
                    }
                }
                Event::Window { win_event: e @ (WindowEvent::Exposed | WindowEvent::Shown | WindowEvent::Restored), .. } => {
                    if OCCLUDED.swap(false, Ordering::AcqRel) {
                        note_window_event(&self.window, &format!("in view again ({e:?})"));
                    }
                }
                Event::TextInput { text, .. } => {
                    for c in text.encode_utf16() {
                        crate::hle::libs::ime_dialog::char_typed(c, false, 0);
                    }
                }
                Event::KeyDown {
                    scancode: Some(k),
                    repeat,
                    keymod,
                    ..
                } => {
                    use sdl3::keyboard::{Mod, Scancode as K};
                    if self.swallowed.contains(&k) {
                        continue;
                    }
                    let ctrl = keymod.intersects(Mod::LCTRLMOD | Mod::RCTRLMOD);
                    let alt = keymod.intersects(Mod::LALTMOD | Mod::RALTMOD);
                    let vk = virtual_key(k).unwrap_or(0);
                    if !alt && crate::gpu::buildfirst::key_down(vk, repeat) {
                        self.swallowed.insert(k);
                        continue;
                    }
                    if crate::hle::libs::ime_dialog::key_down(vk, repeat, ctrl, k as u16) {
                        if !crate::hle::libs::ime_dialog::active() {
                            self.swallowed.insert(k);
                        }
                        continue;
                    }
                    if crate::hle::libs::savedata::list_key_down(vk, repeat) {
                        crate::input::note_device(crate::input::DEVICE_KBM);
                        if !crate::hle::libs::savedata::list_active() {
                            self.swallowed.insert(k);
                        }
                        continue;
                    }
                    // Fullscreen: F11, Alt+Enter, and ⌘F on macOS / Ctrl+F elsewhere.
                    let cmd = keymod.intersects(Mod::LGUIMOD | Mod::RGUIMOD);
                    let fs_chord = k == K::F && if cfg!(target_os = "macos") { cmd && !ctrl && !alt } else { ctrl && !alt };
                    if !repeat && (k == K::F11 || (k == K::Return && alt) || fs_chord) {
                        set_fullscreen(None);
                        let _ = crate::pcsettings::store::set_by_name(
                            "Setting_PC_WindowMode",
                            &REQUESTED_MODE.load(Ordering::Relaxed).to_string(),
                        );
                        self.swallowed.insert(k);
                        continue;
                    }
                    // Advanced Settings (`crate::panel`): F2, and ⌘, on macOS (when the app
                    // menu's Settings… item does not take it first); every key while it is open.
                    if cfg!(target_os = "macos") && cmd && !ctrl && !alt && k == K::Comma {
                        if !repeat {
                            crate::panel::toggle_settings("Cmd+,");
                        }
                        continue;
                    }
                    if crate::panel::key_down(vk, repeat) {
                        continue;
                    }
                    if !repeat && k == K::F9 && crate::gpu::capture::scene_probe_enabled() {
                        crate::gpu::capture::arm_scene_probe();
                        self.swallowed.insert(k);
                        continue;
                    }
                    if !repeat && k == K::F8 && crate::bench::hotkey() {
                        self.swallowed.insert(k);
                        continue;
                    }
                    if !repeat && k == K::F10 {
                        if ctrl { crate::stacks_hotkey(); }
                        else { crate::hle::libs::videoout::burst_hotkey(); }
                        continue;
                    }
                    self.input.keys.insert(k);
                    crate::input::note_device(crate::input::DEVICE_KBM);
                }
                Event::KeyUp {
                    scancode: Some(k), ..
                } => {
                    self.swallowed.remove(&k);
                    self.input.keys.remove(&k);
                }
                // The mouse: the cursor shows again, and the port's own panel and save list take
                // clicks and the wheel. None of it reaches the game.
                Event::MouseMotion { x, y, xrel, yrel, .. } => {
                    if xrel != 0.0 || yrel != 0.0 { crate::cursor::mouse_moved(); }
                    self.input.pointer = (x, y);
                }
                Event::MouseButtonDown { mouse_btn, .. } => {
                    crate::cursor::mouse_moved();
                    use sdl3::mouse::MouseButton as B;
                    if !matches!(mouse_btn, B::Left | B::Right) {
                        continue;
                    }
                    if crate::panel::active() {
                        // (The panel's: a click on a row, its arrows or its buttons.)
                        let (px, py) = pointer_pixels_at(self.input.pointer, self.window.size(), self.window.size_in_pixels());
                        crate::panel::click(px, py, mouse_btn == B::Left);
                    } else if mouse_btn == B::Left && {
                        let (px, py) = pointer_pixels_at(self.input.pointer, self.window.size(), self.window.size_in_pixels());
                        crate::shaderprog::click(px, py)
                    } {
                        crate::input::note_device(crate::input::DEVICE_KBM);
                    } else if crate::hle::libs::savedata::list_active() {
                        crate::input::note_device(crate::input::DEVICE_KBM);
                        crate::hle::libs::savedata::list_click(mouse_btn == B::Left);
                    }
                }
                Event::MouseButtonUp { .. } => crate::cursor::mouse_moved(),
                Event::MouseWheel { y, .. } => {
                    crate::cursor::mouse_moved();
                    if crate::panel::active() {
                        crate::panel::wheel((y * 120.0) as i32);
                    } else if crate::hle::libs::savedata::list_active() {
                        crate::input::note_device(crate::input::DEVICE_KBM);
                        crate::hle::libs::savedata::list_wheel((y * 120.0) as i32);
                    }
                }
                Event::GamepadAdded { which, .. } => match self.gamepads.open(which) {
                    Ok(pad) => {
                        crate::info!("SDL gamepad added: {:?}", pad.name());
                        self.pads.insert(which, pad);
                    }
                    // (Tried again each second: `rescan_pads`.)
                    Err(e) => crate::warn!("SDL gamepad added but not opened (tried again): {e}"),
                },
                Event::GamepadRemoved { which, .. } => {
                    if self.active_pad == Some(which) { crate::input::clear_pad_touches(); }
                    if let Some(p) = self.pads.remove(&which) {
                        crate::info!("SDL gamepad removed: {:?}", p.name());
                    }
                    self.input.pad_axes.clear();
                    self.input.pad_buttons.clear();
                }
                Event::GamepadButtonDown { button, .. } => {
                    crate::cursor::pad_used();
                    self.input.pad_buttons.insert(button);
                }
                Event::GamepadButtonUp { button, .. } => {
                    crate::cursor::pad_used();
                    self.input.pad_buttons.remove(&button);
                }
                // (Both fingers of the first touch pad, the game's touch data: `input::pad_touch`.)
                Event::GamepadTouchpadDown { touchpad: 0, which, finger, x, y, .. } if (0..2).contains(&finger) && self.pads.keys().min().copied() == Some(which) => crate::input::pad_touch_finger(finger as usize, true, Some((x, y))),
                Event::GamepadTouchpadMotion { touchpad: 0, which, finger, x, y, .. } if (0..2).contains(&finger) && self.pads.keys().min().copied() == Some(which) => crate::input::pad_touch_finger(finger as usize, false, Some((x, y))),
                Event::GamepadTouchpadUp { touchpad: 0, which, finger, .. } if (0..2).contains(&finger) && self.pads.keys().min().copied() == Some(which) => crate::input::pad_touch_finger(finger as usize, false, None),
                Event::GamepadAxisMotion { axis, value, .. } => {
                    if cursor_pad_axis(*self.input.pad_axes.get(&axis).unwrap_or(&0), value) { crate::cursor::pad_used(); }
                    self.input.pad_axes.insert(axis, value);
                }
                _ => {}
            }
        }
        let active = crate::hle::libs::ime_dialog::active();
        if active != self.text_active {
            if active {
                self._video.text_input().start(&self.window);
            } else {
                self._video.text_input().stop(&self.window);
            }
            self.text_active = active;
        }
        // (The app menu's Settings… item, macOS.)
        #[cfg(target_os = "macos")]
        if app_menu::REQUESTED.swap(false, Ordering::Relaxed) {
            crate::panel::toggle_settings("app menu Settings…");
        }
        let visible = crate::cursor::visible(self.window.has_mouse_focus(), self.focused,
            self.window.fullscreen_state() != sdl3::video::FullscreenType::Off);
        if visible != self.cursor_visible {
            self._sdl.mouse().show_cursor(visible);
            self.cursor_visible = visible;
        }
        self.rescan_pads();
        // SDL's standardized positional mapping works for Xbox and DualSense. Sample
        // one pad, never merge one controller's buttons with another's axes.
        let selected = self.pads.keys().min().copied();
        self.input.pad_buttons.clear();
        self.input.pad_axes.clear();
        crate::platform::controller::set_touchpad(selected.and_then(|id| self.pads.get(&id)).is_some_and(|pad| pad.touchpads_count() > 0));
        if let Some(pad) = selected.and_then(|id| self.pads.get(&id)) {
            use sdl3::gamepad::{Axis::*, Button::*};
            crate::platform::controller::set_type(pad.r#type());
            if self.active_pad != selected { crate::info!("SDL active gamepad: {:?}, type {:?}, prompt style {}; mapping {:?}", pad.name(), pad.r#type(), crate::platform::controller::prompt_style(), pad.mapping()); }
            for b in [South, East, West, North, LeftShoulder, RightShoulder, LeftStick, RightStick, Back, Touchpad, Start, Guide, DPadUp, DPadDown, DPadLeft, DPadRight] {
                if pad.button(b) { self.input.pad_buttons.insert(b); }
            }
            for a in [LeftX, LeftY, RightX, RightY, TriggerLeft, TriggerRight] { self.input.pad_axes.insert(a, pad.axis(a)); }
        }
        self.active_pad = selected;
        publish(&self.input, selected.is_some());
        if let Some([r, g, b]) = crate::platform::frontend::take_lightbar() {
            if let Some(pad) = selected.and_then(|id| self.pads.get_mut(&id)) { let _ = pad.set_led(r, g, b); }
        }
        let rumble = crate::platform::frontend::rumble();
        if rumble != 0 {
            if let Some(pad) = selected.and_then(|id| self.pads.get_mut(&id)) {
                let _ = pad.set_rumble(rumble as u16, (rumble >> 16) as u16, 100);
            }
        }
        true
    }
}

use std::cell::RefCell;
use std::sync::OnceLock;
thread_local! { static STATE: RefCell<Option<State>> = const { RefCell::new(None) }; }
pub struct Window {
    pub hwnd: isize,
    pub hinstance: isize,
}
static WINDOW: OnceLock<Window> = OnceLock::new();
pub static CLOSED: AtomicBool = AtomicBool::new(false);
pub static RESIZED: AtomicBool = AtomicBool::new(false);
pub static CLIENT_W: AtomicU32 = AtomicU32::new(1280);
pub static CLIENT_H: AtomicU32 = AtomicU32::new(720);
pub static KEYS: [AtomicBool; 256] = [const { AtomicBool::new(false) }; 256];
pub static FULLSCREEN: AtomicBool = AtomicBool::new(false);
pub fn create(title: &str, width: u32, height: u32) -> Result<&'static Window, String> {
    if let Some(w) = WINDOW.get() {
        return Ok(w);
    }
    STATE.with(|cell| {
        let hidden = std::env::var("DS_LINUX_HIDDEN").ok().as_deref() == Some("1");
        let (width, height) = std::env::var("DS_LINUX_WINDOW_SIZE")
            .ok()
            .and_then(|s| {
                let (w, h) = s.split_once('x')?;
                Some((
                    w.parse::<u32>().ok()?.clamp(320, 7680),
                    h.parse::<u32>().ok()?.clamp(180, 4320),
                ))
            })
            .unwrap_or((width, height));
        let state = State::new(hidden, title, width, height)?;
        if !hidden && gaming_session() && !MODE_CHOSEN.load(Ordering::Relaxed) {
            REQUESTED_MODE.store(1, Ordering::Relaxed);
            crate::info!("gamescope session: fullscreen by default, the desktop's window place not used");
        }
        note_display(&state.window);
        let (w, h) = state.window.size_in_pixels();
        crate::info!("SDL drawable: logical {:?}, pixels {w}x{h} (high pixel density enabled)", state.window.size());
        CLIENT_W.store(w, Ordering::Relaxed);
        CLIENT_H.store(h, Ordering::Relaxed);
        let hwnd = state.window.raw() as isize;
        let _ = WINDOW.set(Window { hwnd, hinstance: 0 });
        *cell.borrow_mut() = Some(state);
        crate::info!(
            "SDL renderer window created (hidden={hidden}); no focus or pointer-grab request"
        );
        Ok(WINDOW.get().unwrap())
    })
}
pub fn create_hidden() -> Result<(isize, isize), String> {
    if std::env::var("DS_LINUX_HIDDEN").ok().as_deref() != Some("1") {
        return Err("hidden helper requires the main-thread hidden SDL window".into());
    }
    let w = create("PriSm5", 1280, 720)?;
    Ok((w.hwnd, w.hinstance))
}
/// The window's `CAMetalLayer` (null before the window exists).
#[cfg(gpu_metal)]
static METAL_LAYER: std::sync::atomic::AtomicPtr<std::ffi::c_void> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// The window's `CAMetalLayer` if the window exists (any thread; never makes the window).
#[cfg(gpu_metal)]
pub fn metal_layer_now() -> Option<*mut std::ffi::c_void> {
    let l = METAL_LAYER.load(Ordering::Acquire);
    (!l.is_null()).then_some(l)
}

/// The window's `CAMetalLayer`, the window made first when it is not yet (main thread).
#[cfg(gpu_metal)]
pub fn metal_layer() -> Result<*mut std::ffi::c_void, String> {
    create("PriSm5", 1280, 720)?;
    let l = METAL_LAYER.load(Ordering::Acquire);
    if l.is_null() { Err("no Metal layer on the window".into()) } else { Ok(l) }
}

#[cfg(gpu_vulkan)]
pub fn instance_extensions() -> Result<Vec<std::ffi::CString>, String> {
    create("PriSm5", 1280, 720)?;
    STATE.with(|s| {
        s.borrow()
            .as_ref()
            .ok_or("SDL must be initialized on the main thread".to_string())?
            .window
            .vulkan_instance_extensions()
            .map(|v| {
                v.iter()
                    .map(|s| std::ffi::CString::new(s.as_str()).unwrap())
                    .collect()
            })
            .map_err(|e| e.to_string())
    })
}
#[cfg(gpu_vulkan)]
pub unsafe fn surface(
    c: &crate::gpu::vk::Ctx,
    _hwnd: isize,
    _hinstance: isize,
) -> Result<vk::SurfaceKHR, String> {
    STATE.with(|s| {
        unsafe {
            s.borrow()
                .as_ref()
                .ok_or("SDL surface must be created on the main thread".to_string())?
                .window
                .vulkan_create_surface(c.instance.handle())
        }
        .map_err(|e| e.to_string())
    })
}
/// `w`x`h` (points) at the output's aspect (`dispmode::output_size`, 16:9 before it is known):
/// the width kept, the height made to match; within 1% left as it is.
fn output_aspect_size(w: u32, h: u32) -> (u32, u32) {
    let (ow, oh) = crate::dispmode::output_size();
    let (ow, oh) = if ow == 0 || oh == 0 { (16, 9) } else { (ow, oh) };
    let want = ((w as u64 * oh as u64 + ow as u64 / 2) / ow as u64).max(180) as u32;
    if want.abs_diff(h) * 100 <= h.max(1) {
        return (w, h);
    }
    crate::info!("window: {w}x{h} opened as {w}x{want}, the output's aspect ({ow}:{oh})");
    (w, want)
}

/// SDL's window events that change the window's shape or visibility, logged with its size in
/// points and pixels (the first 64, then every 64th): what a window that shows the wrong part of
/// the frame went through.
fn note_window_event(window: &sdl3::video::Window, what: &str) {
    static N: AtomicU32 = AtomicU32::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    if n < 64 || n % 64 == 0 {
        crate::info!("SDL window {what}: size {:?}, pixels {:?}, position {:?} (event {})", window.size(), window.size_in_pixels(), window.position(), n + 1);
    }
}

fn note_display(window: &sdl3::video::Window) {
    use sdl3::sys::video::*;
    let mode = unsafe { SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(window.raw())) };
    if let Some(mode) = unsafe { mode.as_ref() } {
        if mode.refresh_rate > 1.0 {
            crate::displayclock::MODE_MILLIHZ.store((mode.refresh_rate as f64 * 1000.0).round() as u32, Ordering::Relaxed);
            crate::info!("SDL display: {}x{} {:.3} Hz (nominal, not measured vblank)", mode.w, mode.h, mode.refresh_rate);
        }
    }
}

/// The session ends and PriSm5 OS started it: the window goes away at once (the saves and
/// caches are still written behind it), and on macOS this app gives PriSm5 OS (its parent) the
/// right to come forward: since macOS 14 an app is brought forward only when the active one
/// yields to it (`yieldActivationToApplication:`), so PriSm5 OS's own request alone did nothing
/// (2026-12-18). Nothing for a game started otherwise.
pub fn return_to_launcher() {
    if !crate::panel::launched_by_os() {
        return;
    }
    #[cfg(target_os = "macos")]
    app_menu::yield_to_parent();
    STATE.with(|cell| {
        if let Some(s) = cell.borrow_mut().as_mut() {
            let _ = s.window.set_fullscreen(false);
            s.window.hide();
            s.hidden = true;
        }
    });
}

/// Relay-only synthetic window close, delivered through the same SDL event path as the WM.
pub fn request_close() -> Result<(), String> {
    STATE.with(|cell| {
        let state = cell.borrow();
        let s = state.as_ref().ok_or("no SDL window")?;
        s._sdl.event().map_err(|e| e.to_string())?.push_event(Event::Window { timestamp: 0, window_id: s.window.id(), win_event: WindowEvent::CloseRequested }).map_err(|e| e.to_string())
    })
}

pub fn poll() -> bool {
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let Some(s) = s.as_mut() else { return false };
        let requested = REQUESTED_MODE.load(Ordering::Relaxed);
        if !s.hidden && requested != APPLIED_MODE.load(Ordering::Relaxed) {
            match apply_mode(&mut s.window, requested, APPLIED_MODE.load(Ordering::Relaxed)) {
                Ok(()) => {
                    APPLIED_MODE.store(requested, Ordering::Relaxed);
                    FULLSCREEN.store(requested != 0, Ordering::Relaxed);
                    RESIZED.store(true, Ordering::Release);
                    crate::info!("SDL window mode {requested} applied");
                }
                Err(e) => {
                    crate::warn!("SDL fullscreen: {e}");
                    REQUESTED_MODE.store(APPLIED_MODE.load(Ordering::Relaxed), Ordering::Relaxed);
                }
            }
        }
        let open = s.poll();
        // Query after pumping: SDL applies fractional scale/pixel-size changes here, including
        // display-scale events not exposed by this version of the Rust event wrapper.
        let (w, h) = s.window.size_in_pixels();
        let width_changed = CLIENT_W.swap(w, Ordering::Relaxed) != w;
        let height_changed = CLIENT_H.swap(h, Ordering::Relaxed) != h;
        if width_changed || height_changed {
            #[cfg(all(target_os = "macos", feature = "metal-native"))]
            crate::gpu::backend::metal::resize();
            RESIZED.store(true, Ordering::Release);
        }
        if width_changed || height_changed {
            crate::info!("SDL drawable: logical {:?}, pixels {w}x{h}", s.window.size());
        }
        if !open {
            CLOSED.store(true, Ordering::Release);
        }
        open
    })
}
/// The window is out of view (occluded, hidden or minimized).
pub static OCCLUDED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn get() -> Option<&'static Window> {
    WINDOW.get()
}
pub fn key_down(k: u8) -> bool {
    KEYS[k as usize].load(Ordering::Relaxed)
}
static REQUESTED_MODE: AtomicU32 = AtomicU32::new(0);
/// A window mode was asked for (the PC setting, `DS_FULLSCREEN`, a key): the gamescope default
/// (`create`) does not override it.
static MODE_CHOSEN: AtomicBool = AtomicBool::new(false);

/// Running under gamescope (SteamOS Gaming Mode and similar): one window, scaled to fill the
/// screen, no desktop to keep a window's place on.
pub fn gaming_session() -> bool {
    std::env::var_os("GAMESCOPE_WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty())
        || std::env::var("XDG_CURRENT_DESKTOP").is_ok_and(|v| v.eq_ignore_ascii_case("gamescope"))
}
static APPLIED_MODE: AtomicU32 = AtomicU32::new(0);
/// The fullscreen kind the keys go back to from the window (1 borderless, 2 exclusive).
static LAST_FULLSCREEN: AtomicU32 = AtomicU32::new(1);
/// The window or fullscreen (`Some`), or the other of the two (`None`: the keys); fullscreen is
/// the last fullscreen kind used.
pub fn set_fullscreen(on: Option<bool>) {
    let on = on.unwrap_or(REQUESTED_MODE.load(Ordering::Relaxed) == 0);
    set_window_mode(if on { LAST_FULLSCREEN.load(Ordering::Relaxed) } else { 0 });
}
/// 0 windowed, 1 borderless fullscreen, 2 exclusive fullscreen. Linux has no exclusive mode
/// here (2 is borderless: a Wayland compositor gives a fullscreen window the screen either way).
pub fn set_window_mode(mode: u32) {
    let mode = if cfg!(target_os = "macos") { mode.min(2) } else { mode.min(1) };
    MODE_CHOSEN.store(true, Ordering::Relaxed);
    if mode != 0 {
        LAST_FULLSCREEN.store(mode, Ordering::Relaxed);
    }
    REQUESTED_MODE.store(mode, Ordering::Relaxed);
}
/// UI thread: puts the window in `mode`. Borderless is SDL's fullscreen at the desktop's mode
/// (on macOS its own Space); exclusive is SDL's fullscreen with a display mode, the desktop's
/// own (the resolution kept; on macOS the display taken without a Space, no slide). Between the
/// two kinds the window leaves fullscreen first.
fn apply_mode(window: &mut sdl3::video::Window, mode: u32, was: u32) -> Result<(), sdl3::Error> {
    if mode == 0 {
        return window.set_fullscreen(false);
    }
    if was != 0 && was != mode {
        window.set_fullscreen(false)?;
        let _ = window.sync();
    }
    let exclusive = if mode == 2 { window.get_display().and_then(|d| d.get_mode()).ok() } else { None };
    window.set_display_mode(exclusive)?;
    window.set_fullscreen(true)
}
pub fn simulate_activation(_active: bool) {}
pub fn simulate_display_change() {
    RESIZED.store(true, Ordering::Release);
}
pub fn reapply_mode() {}
pub fn exclusive_wanted() -> Option<isize> {
    None
}
pub fn window_mode() -> u32 {
    APPLIED_MODE.load(Ordering::Relaxed)
}
pub fn current_monitor() -> Option<(isize, String)> {
    None
}
pub fn set_client_size(w: u32, h: u32) {
    STATE.with(|s| {
        if let Some(s) = s.borrow_mut().as_mut() {
            let _ = s.window.set_size(w, h);
        }
    });
}
fn virtual_key(k: sdl3::keyboard::Scancode) -> Option<u8> {
    use sdl3::keyboard::Scancode as K;
    let n = k as u32;
    if (K::A as u32..=K::Z as u32).contains(&n) {
        return Some((0x41 + n - K::A as u32) as u8);
    }
    if (K::F1 as u32..=K::F12 as u32).contains(&n) {
        return Some((0x70 + n - K::F1 as u32) as u8);
    }
    if (K::_1 as u32..=K::_9 as u32).contains(&n) {
        return Some((b'1' as u32 + n - K::_1 as u32) as u8);
    }
    Some(match k {
        K::_0 => b'0',
        K::Escape => 0x1b,
        K::Return | K::KpEnter => 0x0d,
        K::Space => 0x20,
        K::Tab => 9,
        K::Backspace => 8,
        K::LShift => 0xa0,
        K::RShift => 0xa1,
        K::LCtrl => 0xa2,
        K::RCtrl => 0xa3,
        K::LAlt => 0xa4,
        K::RAlt => 0xa5,
        K::Left => 0x25,
        K::Up => 0x26,
        K::Right => 0x27,
        K::Down => 0x28,
        K::Home => 0x24,
        K::End => 0x23,
        K::PageUp => 0x21,
        K::PageDown => 0x22,
        K::Insert => 0x2d,
        K::Delete => 0x2e,
        K::Minus => 0xbd,
        K::Equals => 0xbb,
        K::LeftBracket => 0xdb,
        K::RightBracket => 0xdd,
        K::Backslash => 0xdc,
        K::Semicolon => 0xba,
        K::Apostrophe => 0xde,
        K::Grave => 0xc0,
        K::Comma => 0xbc,
        K::Period => 0xbe,
        K::Slash => 0xbf,
        _ => return None,
    })
}

fn publish(input: &Input, connected: bool) {
    for k in &KEYS {
        k.store(false, Ordering::Relaxed);
    }
    for &k in &input.keys {
        if let Some(v) = virtual_key(k) {
            KEYS[v as usize].store(true, Ordering::Relaxed);
        }
    }
    for (modifier, l, r) in [(0x10, 0xa0, 0xa1), (0x11, 0xa2, 0xa3), (0x12, 0xa4, 0xa5)] {
        KEYS[modifier].store(
            KEYS[l].load(Ordering::Relaxed) || KEYS[r].load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
    }
    crate::platform::controller::publish(connected, &input.pad_buttons, &input.pad_axes);
}

#[cfg(gpu_vulkan)]
pub fn time_domain() -> ash::vk::TimeDomainEXT {
    ash::vk::TimeDomainEXT::CLOCK_MONOTONIC
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sdl_pad_and_keyboard_mapping() {
        // The shared IME test changes process-wide pad swallowing. Exercise the complete
        // input path in its own process, without an SDL window or physical devices.
        if std::env::var_os("PRISM5_INPUT_TEST").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "gpu::window::tests::sdl_pad_and_keyboard_mapping",
                    "--nocapture",
                ])
                .env("PRISM5_INPUT_TEST", "1")
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            return;
        }
        use sdl3::gamepad::{Axis, Button, GamepadType};
        crate::platform::controller::set_type(GamepadType::PS5);
        assert_eq!(crate::platform::controller::prompt_style(), 1);
        crate::platform::controller::set_type(GamepadType::XboxOne);
        assert_eq!(crate::platform::controller::prompt_style(), 2);
        use sdl3::keyboard::Scancode as Key;
        let mut input = Input::default();
        publish(&input, false);
        assert_eq!(crate::input::pad_state(), crate::input::PadState::default());
        input.pad_buttons.insert(Button::South);
        input.pad_buttons.insert(Button::Touchpad);
        crate::platform::controller::set_touchpad(true);
        input.pad_axes.insert(Axis::LeftX, -32768);
        input.pad_axes.insert(Axis::TriggerRight, 32767);
        publish(&input, true);
        let pad = crate::input::pad_state();
        assert_eq!(pad.lx, 0);
        assert_eq!(pad.r2, 255);
        // (The touch pad's click carries its half, the left one by default: `input::TOUCHPAD_L`.)
        assert_eq!(pad.buttons, crate::input::BTN_CROSS | crate::input::BTN_R2 | crate::input::TOUCHPAD_L);
        input.keys.extend([Key::W, Key::LAlt, Key::LShift]);
        publish(&input, true);
        assert!(key_down(b'W') && key_down(0x10) && key_down(0x12));
        publish(&Input::default(), false);
        crate::input::pad_state();
        // A pad without a touch surface uses the same production input path. The release,
        // not its first held poll, is the short Select click.
        crate::platform::controller::set_touchpad(false);
        let mut xbox = Input::default();
        xbox.pad_buttons.insert(Button::Back);
        publish(&xbox, true);
        assert_eq!(crate::input::pad_state().buttons & crate::input::BTN_TOUCHPAD, 0);
        xbox.pad_buttons.clear();
        publish(&xbox, true);
        assert_ne!(crate::input::pad_state().buttons & crate::input::BTN_TOUCHPAD, 0);
        assert_eq!(crate::input::pad_state().buttons & crate::input::BTN_TOUCHPAD, 0);
        xbox.pad_buttons.insert(Button::Back);
        publish(&xbox, true);
        crate::input::pad_state();
        std::thread::sleep(crate::touchsticks::HOLD_TIME + std::time::Duration::from_millis(10));
        xbox.pad_buttons.insert(Button::South);
        xbox.pad_axes.extend([(Axis::LeftX, 32767), (Axis::RightX, -32768), (Axis::TriggerLeft, 32767), (Axis::TriggerRight, 32767)]);
        publish(&xbox, true);
        let held = crate::input::pad_state();
        assert!(crate::touchsticks::state().open);
        assert_eq!((held.lx, held.ly, held.rx, held.ry, held.l2, held.r2), (128, 128, 128, 128, 0, 0));
        assert_eq!(held.buttons & (crate::input::BTN_CROSS | crate::input::BTN_L2 | crate::input::BTN_R2), 0);
        assert_ne!(held.buttons & crate::input::BTN_TOUCHPAD, 0);
        let fingers = crate::input::fingers();
        assert!(fingers.iter().all(Option::is_some));
        assert_ne!(fingers[0].unwrap().0, fingers[1].unwrap().0);
        xbox.pad_buttons.remove(&Button::Back);
        publish(&xbox, true);
        assert_eq!(crate::input::pad_state(), crate::input::PadState::default(), "held controls stay out after closing");
        assert!(!crate::touchsticks::state().open);
        assert_eq!(crate::input::fingers(), [None; 2]);
        publish(&Input::default(), true);
        crate::input::pad_state();
        publish(&xbox, true);
        let fresh = crate::input::pad_state();
        assert_eq!((fresh.lx, fresh.rx, fresh.l2, fresh.r2), (255, 0, 255, 255));
        assert_ne!(fresh.buttons & crate::input::BTN_CROSS, 0);
        publish(&Input::default(), true);
        crate::input::pad_state();
        // The title held under the panel polls no pad: the vblank thread's own pass must let the
        // pad close the panel again (Ghost of Yotei, 2026-12-30).
        crate::panel::open("test");
        crate::userpause::tick();
        assert!(crate::userpause::held() && crate::panel::active());
        crate::userpause::poll_pad();
        let mut circle = Input::default();
        circle.pad_buttons.insert(Button::East);
        publish(&circle, true);
        assert!(crate::panel::active(), "nothing read the pad yet");
        crate::userpause::poll_pad();
        assert!(!crate::panel::active(), "the pad closes the panel while the title is held");
        crate::userpause::tick();
        assert!(!crate::userpause::held());
        publish(&Input::default(), false);
        crate::input::pad_state();
    }
}

/// SDL pointer events are logical; the UI letterbox calculation uses drawable pixels.
fn pointer_pixels_at((x, y): (f32, f32), (w, h): (u32, u32), (pw, ph): (u32, u32)) -> (i32, i32) {
    ((x * pw as f32 / w.max(1) as f32).round() as i32,
     (y * ph as f32 / h.max(1) as f32).round() as i32)
}

#[cfg(test)]
mod hidpi_tests {
    #[test]
    fn fractional_pointer_matches_drawable() {
        assert_eq!(super::pointer_pixels_at((1200.0, 675.0), (2400, 1350), (3840, 2160)), (1920, 1080));
        assert_eq!(super::pointer_pixels_at((100.0, 50.0), (1100, 760), (1760, 1216)), (160, 80));
        assert_eq!(super::pointer_pixels_at((100.0, 50.0), (1100, 760), (1100, 760)), (100, 50));
    }
}

#[cfg(test)]
mod cursor_tests {
    use super::*;
    #[test]
    fn small_stick_noise_is_no_controller_use() {
        assert!(!cursor_pad_axis(100, 200));
        assert!(!cursor_pad_axis(15000, 15001));
        assert!(cursor_pad_axis(0, 15000));
    }
}

/// The window's place, size and maximized state kept between runs (`window.txt` beside the PC
/// settings, `set_file`), in the desktop's logical points: written at most once a second while
/// it moves or is resized and when it closes, never while fullscreen; restored when the window
/// is made if its centre is on a display now (a monitor unplugged since: the default place).
pub mod placement {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::OnceLock;

    static FILE: OnceLock<std::path::PathBuf> = OnceLock::new();
    static DIRTY: AtomicBool = AtomicBool::new(false);

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Placement {
        pub x: i32,
        pub y: i32,
        pub w: u32,
        pub h: u32,
        pub maximized: bool,
    }

    /// Where the placement is kept (before the window is made).
    pub fn set_file(path: std::path::PathBuf) {
        let _ = FILE.set(path);
    }

    pub fn changed() {
        DIRTY.store(true, Ordering::Relaxed);
    }

    pub fn parse(text: &str) -> Option<Placement> {
        let v: Vec<i64> = text.split_whitespace().map(|t| t.parse().ok()).collect::<Option<_>>()?;
        let [x, y, w, h, m] = v[..] else { return None };
        let ok = (320..=16384).contains(&w) && (180..=16384).contains(&h) && x.abs() < 100_000 && y.abs() < 100_000;
        ok.then_some(Placement { x: x as i32, y: y as i32, w: w as u32, h: h as u32, maximized: m != 0 })
    }

    pub fn restore(video: &sdl3::VideoSubsystem, _w: u32, _h: u32) -> Option<Placement> {
        // (A size asked for by the environment wins.)
        if std::env::var_os("DS_LINUX_WINDOW_SIZE").is_some() {
            return None;
        }
        let p = parse(&std::fs::read_to_string(FILE.get()?).ok()?)?;
        let (cx, cy) = (p.x + p.w as i32 / 2, p.y + p.h as i32 / 2);
        let on = video.displays().ok()?.iter().filter_map(|d| d.get_bounds().ok()).any(|b| b.contains_point((cx, cy)));
        if !on {
            crate::info!("window: the last place {p:?} is on no display now: the default place");
            return None;
        }
        crate::info!("window: at its last place {p:?}");
        Some(p)
    }

    /// Writes the placement when it changed (at most once a second; `now`: at once).
    pub fn save_if_due(window: &sdl3::video::Window, now: bool) {
        static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
        if !DIRTY.load(Ordering::Relaxed) || super::gaming_session() || super::FULLSCREEN.load(Ordering::Relaxed) || window.window_flags() & sdl3::sys::video::SDL_WINDOW_FULLSCREEN != 0 {
            return;
        }
        let Some(file) = FILE.get() else { return };
        let mut last = LAST.lock().unwrap();
        if !now && last.is_some_and(|t| t.elapsed() < std::time::Duration::from_secs(1)) {
            return;
        }
        *last = Some(std::time::Instant::now());
        DIRTY.store(false, Ordering::Relaxed);
        let maximized = window.is_maximized();
        // (Maximized: the size it had before is not known here; the maximized one is kept, and the
        // flag maximizes it again.)
        let (x, y) = window.position();
        let (w, h) = window.size();
        let text = format!("{x} {y} {w} {h} {}\n", maximized as u8);
        if std::fs::read_to_string(file).ok().as_deref() != Some(text.as_str()) {
            if let Err(e) = std::fs::write(file, &text) {
                crate::warn!("window: placement not kept ({}: {e})", file.display());
            }
        }
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn parses_placements() {
            assert_eq!(super::parse("10 -20 1280 720 1\n"), Some(super::Placement { x: 10, y: -20, w: 1280, h: 720, maximized: true }));
            assert_eq!(super::parse("10 20 100 720 0"), None);
            assert_eq!(super::parse("10 20 1280"), None);
            assert_eq!(super::parse("a b c d e"), None);
        }
    }
}

/// macOS: the app menu's Settings… item (⌘,; SDL's own menu has it as a disabled
/// "Preferences…") opens and closes the Advanced Settings panel (`crate::panel`), through a
/// small Objective-C target whose action sets `REQUESTED` (taken by the window's poll).
#[cfg(target_os = "macos")]
mod app_menu {
    use objc2::rc::Retained;
    use objc2::runtime::{AnyClass, AnyObject, ClassBuilder, NSObject, Sel};
    use objc2::{ClassType, msg_send, sel};
    use objc2_foundation::NSString;
    use std::sync::atomic::{AtomicBool, Ordering};

    pub static REQUESTED: AtomicBool = AtomicBool::new(false);

    extern "C-unwind" fn open_settings(_this: *mut NSObject, _cmd: Sel, _sender: *mut AnyObject) {
        REQUESTED.store(true, Ordering::Relaxed);
    }

    /// Lets the parent process (PriSm5 OS) make itself the active app (macOS 14 and later;
    /// nothing on older systems, where its own request is enough).
    pub fn yield_to_parent() {
        let parent = unsafe { libc::getppid() };
        unsafe {
            let (Some(app_class), Some(running)) = (AnyClass::get(c"NSApplication"), AnyClass::get(c"NSRunningApplication")) else { return };
            let app: *mut AnyObject = msg_send![app_class, sharedApplication];
            let other: *mut AnyObject = msg_send![running, runningApplicationWithProcessIdentifier: parent];
            if app.is_null() || other.is_null() {
                crate::info!("focus: the PriSm5 app (process {parent}) not found to hand the screen back to");
                return;
            }
            let can: bool = msg_send![app, respondsToSelector: sel!(yieldActivationToApplication:)];
            if can {
                let _: () = msg_send![app, yieldActivationToApplication: other];
                crate::info!("focus: handed to the PriSm5 app (process {parent})");
            }
        }
    }

    /// Puts the item in the app menu (on the main thread, after SDL made the menus).
    pub fn install() {
        let Some(mut builder) = ClassBuilder::new(c"PriSm5SettingsTarget", NSObject::class()) else {
            crate::warn!("app menu: no Settings… item (the target class exists already)");
            return;
        };
        unsafe { builder.add_method(sel!(openSettings:), open_settings as extern "C-unwind" fn(*mut NSObject, Sel, *mut AnyObject)) };
        let class = builder.register();
        unsafe {
            let Some(app_class) = AnyClass::get(c"NSApplication") else { return };
            let app: *mut AnyObject = msg_send![app_class, sharedApplication];
            let main: *mut AnyObject = if app.is_null() { std::ptr::null_mut() } else { msg_send![app, mainMenu] };
            if main.is_null() {
                crate::warn!("app menu: no main menu for the Settings… item");
                return;
            }
            let first: *mut AnyObject = msg_send![main, itemAtIndex: 0isize];
            let menu: *mut AnyObject = if first.is_null() { std::ptr::null_mut() } else { msg_send![first, submenu] };
            if menu.is_null() {
                crate::warn!("app menu: no app menu for the Settings… item");
                return;
            }
            // (The target lives for the process: a menu item does not retain its target.)
            let target: Retained<AnyObject> = msg_send![class, new];
            let target = Retained::into_raw(target);
            let title = NSString::from_str("Settings\u{2026}");
            let comma = NSString::from_str(",");
            // SDL's "Preferences…" (⌘,, no action) becomes Settings…; else one is added.
            let n: isize = msg_send![menu, numberOfItems];
            let mut item: *mut AnyObject = std::ptr::null_mut();
            for i in 0..n {
                let it: *mut AnyObject = msg_send![menu, itemAtIndex: i];
                if it.is_null() {
                    continue;
                }
                let key: *mut NSString = msg_send![it, keyEquivalent];
                if !key.is_null() && (*key).to_string() == "," {
                    item = it;
                    break;
                }
            }
            if item.is_null() {
                let class_item = AnyClass::get(c"NSMenuItem").unwrap();
                let alloc: *mut AnyObject = msg_send![class_item, alloc];
                let made: *mut AnyObject = msg_send![alloc, initWithTitle: &*title, action: sel!(openSettings:), keyEquivalent: &*comma];
                let _: () = msg_send![menu, insertItem: made, atIndex: n.min(2)];
                item = made;
            }
            let _: () = msg_send![item, setTitle: &*title];
            let _: () = msg_send![item, setTarget: target];
            let _: () = msg_send![item, setAction: sel!(openSettings:)];
            let _: () = msg_send![item, setEnabled: true];
        }
        crate::info!("app menu: Settings… (Cmd+,) opens the Advanced Settings panel");
    }
}

#[cfg(test)]
mod aspect_tests {
    /// A window kept tall and narrow opens at the output's aspect (16:9 before the output is
    /// set); one within 1% of it as it was.
    #[test]
    fn windows_open_at_the_output_aspect() {
        assert_eq!(super::output_aspect_size(1280, 720), (1280, 720));
        assert_eq!(super::output_aspect_size(1280, 723), (1280, 723));
        assert_eq!(super::output_aspect_size(282, 728), (282, 180));
        assert_eq!(super::output_aspect_size(1600, 1200), (1600, 900));
    }
}
