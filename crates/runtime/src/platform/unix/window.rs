//! Main-thread SDL Wayland/X11 window, surface creation and input for the shared renderer.
#[cfg(gpu_vulkan)]
use ash::vk;
use sdl3::event::{Event, WindowEvent};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU32, Ordering};

#[derive(Default, Debug)]
pub struct Input {
    pub keys: HashSet<sdl3::keyboard::Scancode>,
    pub mouse_buttons: HashSet<sdl3::mouse::MouseButton>,
    pub pointer: (f32, f32),
    pub relative: (f32, f32),
    pub wheel: (f32, f32),
    pub pad_buttons: HashSet<sdl3::gamepad::Button>,
    pub pad_axes: HashMap<sdl3::gamepad::Axis, i16>,
}

// Visibility is independent of F1 capture. Ignore small stick noise when choosing the
// last input device, so a resting controller cannot hide a mouse being used in a menu.
struct CursorPolicy { last_mouse: std::time::Instant, pad_last: bool }
impl CursorPolicy {
    fn new() -> Self { Self { last_mouse: std::time::Instant::now(), pad_last: false } }
    fn mouse(&mut self) { self.last_mouse = std::time::Instant::now(); self.pad_last = false; }
    fn visible(&self, over: bool, focused: bool, fullscreen: bool, captured: bool, idle: std::time::Duration) -> bool {
        !over || !focused || (!captured && !self.pad_last && !(fullscreen && idle >= std::time::Duration::from_secs(3)))
    }
}
fn cursor_pad_axis(old: i16, value: i16) -> bool {
    (value as i32).abs() > 8000 && ((old as i32).abs() <= 8000 || (value as i32 - old as i32).abs() > 512)
}

struct State {
    hidden: bool,
    cursor: CursorPolicy,
    cursor_visible: bool,
    focused: bool,
    capture_wanted: bool,
    text_active: bool,
    swallowed: HashSet<sdl3::keyboard::Scancode>,
    pub window: sdl3::video::Window,
    events: sdl3::EventPump,
    pads: HashMap<sdl3::joystick::JoystickId, sdl3::gamepad::Gamepad>,
    gamepads: sdl3::GamepadSubsystem,
    active_pad: Option<sdl3::joystick::JoystickId>,
    _video: sdl3::VideoSubsystem,
    _sdl: sdl3::Sdl,
    pub input: Input,
    /// The title as made, and the last frame-rate sample (time, flips): the title shows the
    /// game's frames per second, once a second.
    title: String,
    fps_at: (std::time::Instant, u64),
}

impl State {
    pub fn new(hidden: bool, title: &str, width: u32, height: u32) -> Result<Self, String> {
        let sdl = sdl3::init().map_err(|e| e.to_string())?;
        let video = sdl.video().map_err(|e| e.to_string())?;
        // SDL's default selects the available compositor backend; SDL_VIDEO_DRIVER can force
        // wayland or x11. No protocol code, mouse grab or focus request lives in this backend.
        // (The window's place and size when it last closed, while it is still on a display.)
        let placed = if hidden { None } else { placement::restore(&video, width, height) };
        let (width, height) = placed.map_or((width, height), |p| (p.w, p.h));
        let mut builder = video.window(title, width, height);
        if let Some(p) = placed {
            builder.position(p.x, p.y);
            if p.maximized {
                builder.maximized();
            }
        }
        #[cfg(gpu_vulkan)]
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
            cursor: CursorPolicy::new(),
            cursor_visible: true,
            focused: false,
            capture_wanted: false,
            text_active: false,
            swallowed: HashSet::new(),
            window,
            events,
            pads,
            gamepads,
            active_pad: None,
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
        self.input.relative = (0.0, 0.0);
        self.input.wheel = (0.0, 0.0);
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
                    self.capture_wanted = false;
                    self.swallowed.clear();
                    self.input.keys.clear();
                    self.input.mouse_buttons.clear();
                    MOUSE_SWALLOW.store(0, Ordering::Relaxed);
                }
                Event::Window {
                    win_event: WindowEvent::FocusGained,
                    ..
                } => {
                    self.focused = true;
                    crate::hle::libs::savedata::note_activation();
                }
                Event::Window { win_event: WindowEvent::DisplayChanged(_), .. } => {
                    note_display(&self.window);
                    RESIZED.store(true, Ordering::Release);
                }
                Event::Window { win_event: WindowEvent::PixelSizeChanged(_, _), .. } => {
                    RESIZED.store(true, Ordering::Release);
                }
                Event::Window { win_event: WindowEvent::Moved(..) | WindowEvent::Resized(..) | WindowEvent::Maximized, .. } => {
                    placement::changed();
                }
                // (Hidden from view: macOS stops returning the window's drawables, so presents
                // block; they are skipped meanwhile, `gpu::vk::present`.)
                Event::Window { win_event: WindowEvent::Occluded | WindowEvent::Hidden | WindowEvent::Minimized, .. } => {
                    OCCLUDED.store(true, Ordering::Release);
                }
                Event::Window { win_event: WindowEvent::Exposed | WindowEvent::Shown | WindowEvent::Restored, .. } => {
                    OCCLUDED.store(false, Ordering::Release);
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
                            crate::panel::toggle("Cmd+,");
                        }
                        continue;
                    }
                    if crate::panel::key_down(vk, repeat) {
                        continue;
                    }
                    if !repeat && k == K::F1 {
                        self.capture_wanted = !self.capture_wanted;
                        self.cursor.mouse();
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
                Event::MouseMotion {
                    x, y, xrel, yrel, ..
                } => {
                    if xrel != 0.0 || yrel != 0.0 { self.cursor.mouse(); }
                    self.input.pointer = (x, y);
                    self.input.relative.0 += xrel;
                    self.input.relative.1 += yrel;
                    if !CAPTURED.load(Ordering::Relaxed) {
                        use crate::pcsettings::pointer::{CLIENT_X, CLIENT_Y, MOVES};
                        let (px, py) = pointer_pixels_at((x, y), self.window.size(), self.window.size_in_pixels());
                        CLIENT_X.store(px, Ordering::Relaxed);
                        CLIENT_Y.store(py, Ordering::Relaxed);
                        MOVES.fetch_add(1, Ordering::Relaxed);
                        crate::input::note_device(crate::input::DEVICE_KBM);
                    }
                }
                Event::MouseButtonDown { mouse_btn, .. } => {
                    self.cursor.mouse();
                    use sdl3::mouse::MouseButton as B;
                    let index = match mouse_btn {
                        B::Left => Some(0),
                        B::Right => Some(1),
                        B::Middle => Some(2),
                        B::X1 => Some(3),
                        B::X2 => Some(4),
                        _ => None,
                    };
                    if crate::panel::active() {
                        // (The panel's: a click on a row, its arrows or its buttons.)
                        let (px, py) = pointer_pixels_at(self.input.pointer, self.window.size(), self.window.size_in_pixels());
                        match mouse_btn {
                            B::Left => crate::panel::click(px, py, true),
                            B::Right => crate::panel::click(px, py, false),
                            _ => {}
                        }
                        continue;
                    }
                    if crate::hle::libs::savedata::list_active() {
                        if let Some(bit @ 0..=1) = index {
                            MOUSE_SWALLOW.fetch_or(1 << bit, Ordering::Relaxed);
                            crate::input::note_device(crate::input::DEVICE_KBM);
                            crate::hle::libs::savedata::list_click(bit == 0);
                        }
                        continue;
                    }
                    if crate::pcsettings::pointer::ACTIVE.load(Ordering::Relaxed) {
                        use crate::pcsettings::pointer::{Event as P, event};
                        if mouse_btn == B::Left {
                            event(P::Left);
                        }
                        if mouse_btn == B::Right {
                            event(P::Right);
                        }
                    } else if CAPTURED.load(Ordering::Relaxed) {
                        self.input.mouse_buttons.insert(mouse_btn);
                    }
                }
                Event::MouseButtonUp { mouse_btn, .. } => {
                    self.cursor.mouse();
                    self.input.mouse_buttons.remove(&mouse_btn);
                    let bit = match mouse_btn {
                        sdl3::mouse::MouseButton::Left => 1,
                        sdl3::mouse::MouseButton::Right => 2,
                        _ => 0,
                    };
                    MOUSE_SWALLOW.fetch_and(!bit, Ordering::Relaxed);
                }
                Event::MouseWheel { x, y, .. } => {
                    self.cursor.mouse();
                    if crate::panel::active() {
                        crate::panel::wheel((y * 120.0) as i32);
                        continue;
                    }
                    if crate::hle::libs::savedata::list_active() {
                        crate::input::note_device(crate::input::DEVICE_KBM);
                        crate::hle::libs::savedata::list_wheel((y * 120.0) as i32);
                        continue;
                    }
                    if crate::pcsettings::pointer::ACTIVE.load(Ordering::Relaxed) {
                        crate::pcsettings::pointer::event(
                            crate::pcsettings::pointer::Event::Wheel(y as i32),
                        );
                    } else {
                        self.input.wheel.0 += x;
                        self.input.wheel.1 += y;
                    }
                }
                Event::GamepadAdded { which, .. } => {
                    if let Ok(pad) = self.gamepads.open(which) {
                        self.pads.insert(which, pad);
                    }
                }
                Event::GamepadRemoved { which, .. } => {
                    self.pads.remove(&which);
                    self.input.pad_axes.clear();
                    self.input.pad_buttons.clear();
                }
                Event::GamepadButtonDown { button, .. } => {
                    self.cursor.pad_last = true;
                    self.input.pad_buttons.insert(button);
                }
                Event::GamepadButtonUp { button, .. } => {
                    self.cursor.pad_last = true;
                    self.input.pad_buttons.remove(&button);
                }
                Event::GamepadAxisMotion { axis, value, .. } => {
                    if cursor_pad_axis(*self.input.pad_axes.get(&axis).unwrap_or(&0), value) { self.cursor.pad_last = true; }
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
            crate::panel::toggle("app menu Settings…");
        }
        // (The mouse is free while the Advanced Settings panel is open: it clicks in it.)
        let capture = self.focused
            && self.capture_wanted
            && !active
            && !crate::panel::active()
            && !crate::pcsettings::pointer::ACTIVE.load(Ordering::Relaxed);
        if CAPTURED.swap(capture, Ordering::Relaxed) != capture {
            self._sdl
                .mouse()
                .set_relative_mouse_mode(&self.window, capture);
        }
        let visible = self.cursor.visible(self.window.has_mouse_focus(), self.focused,
            self.window.fullscreen_state() != sdl3::video::FullscreenType::Off, capture, self.cursor.last_mouse.elapsed());
        if visible != self.cursor_visible {
            self._sdl.mouse().show_cursor(visible);
            self.cursor_visible = visible;
        }
        if !capture {
            self.input.relative = (0.0, 0.0);
            self.input.mouse_buttons.clear();
        }
        // SDL's standardized positional mapping works for Xbox and DualSense. Sample
        // one pad, never merge one controller's buttons with another's axes.
        let selected = self.pads.keys().min().copied();
        self.input.pad_buttons.clear();
        self.input.pad_axes.clear();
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
pub static MOUSE_DX: AtomicI64 = AtomicI64::new(0);
pub static MOUSE_DY: AtomicI64 = AtomicI64::new(0);
pub static MOUSE_WHEEL: AtomicI32 = AtomicI32::new(0);
pub static MOUSE_BUTTONS: AtomicU32 = AtomicU32::new(0);
pub static MOUSE_SWALLOW: AtomicU32 = AtomicU32::new(0);
pub static CAPTURED: AtomicBool = AtomicBool::new(false);
pub static CAPTURE_TEST: AtomicBool = AtomicBool::new(false);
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
            match s.window.set_fullscreen(requested != 0) {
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
pub fn pointer_mode_changed() {}
pub fn pointer_pixels(n: usize) -> Vec<u8> {
    vec![0; n * n * 4]
}
static REQUESTED_MODE: AtomicU32 = AtomicU32::new(0);
static APPLIED_MODE: AtomicU32 = AtomicU32::new(0);
pub fn set_fullscreen(on: Option<bool>) {
    set_window_mode(
        if on.unwrap_or(REQUESTED_MODE.load(Ordering::Relaxed) == 0) {
            1
        } else {
            0
        },
    );
}
pub fn set_window_mode(mode: u32) {
    REQUESTED_MODE.store(mode.min(1), Ordering::Relaxed);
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
    MOUSE_DX.fetch_add(input.relative.0 as i64, Ordering::Relaxed);
    MOUSE_DY.fetch_add(input.relative.1 as i64, Ordering::Relaxed);
    MOUSE_WHEEL.fetch_add((input.wheel.1 * 120.0) as i32, Ordering::Relaxed);
    let mut buttons = 0;
    for (b, bit) in [
        (sdl3::mouse::MouseButton::Left, 1),
        (sdl3::mouse::MouseButton::Right, 2),
        (sdl3::mouse::MouseButton::Middle, 4),
        (sdl3::mouse::MouseButton::X1, 8),
        (sdl3::mouse::MouseButton::X2, 16),
    ] {
        if input.mouse_buttons.contains(&b) {
            buttons |= bit;
        }
    }
    MOUSE_BUTTONS.store(buttons, Ordering::Relaxed);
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
        input.pad_axes.insert(Axis::LeftX, -32768);
        input.pad_axes.insert(Axis::TriggerRight, 32767);
        publish(&input, true);
        let pad = crate::input::pad_state();
        assert_eq!(pad.lx, 0);
        assert_eq!(pad.r2, 255);
        // (The touch pad's click carries its half, the left one by default: `input::TOUCHPAD_L`.)
        assert_eq!(pad.buttons, crate::input::BTN_CROSS | crate::input::BTN_R2 | crate::input::TOUCHPAD_L);
        input.keys.extend([Key::W, Key::LAlt, Key::LShift]);
        input.mouse_buttons.insert(sdl3::mouse::MouseButton::Left);
        publish(&input, true);
        assert!(key_down(b'W') && key_down(0x10) && key_down(0x12));
        assert_eq!(MOUSE_BUTTONS.load(Ordering::Relaxed), 1);
        publish(&Input::default(), false);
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
    fn controller_mouse_idle_and_focus_do_not_change_capture() {
        let mut p = CursorPolicy::new();
        let idle = std::time::Duration::from_secs(4);
        assert!(!p.visible(true, true, true, false, idle));
        assert!(p.visible(true, true, false, false, idle));
        p.pad_last = true;
        assert!(!p.visible(true, true, false, false, std::time::Duration::ZERO));
        assert!(p.visible(false, true, true, false, idle));
        assert!(p.visible(true, false, true, false, idle));
        p.mouse();
        assert!(p.visible(true, true, true, false, std::time::Duration::ZERO));
        assert!(!p.visible(true, true, true, true, std::time::Duration::ZERO));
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
        if !DIRTY.load(Ordering::Relaxed) || super::FULLSCREEN.load(Ordering::Relaxed) || window.window_flags() & sdl3::sys::video::SDL_WINDOW_FULLSCREEN != 0 {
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
