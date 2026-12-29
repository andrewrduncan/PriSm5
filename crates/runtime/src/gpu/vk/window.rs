//! Output window (Win32) running its own message loop thread.
//!
//! Keyboard: key states by virtual-key code (`key_down`), with the left and
//! right Shift, Ctrl and Alt keys apart as well as together.
//!
//! Mouse: never the game's. Its clicks and wheel go to the port's own
//! Advanced Settings panel and save list while they are open; the cursor
//! stays the system's.
//!
//! Modes: the window is per-monitor DPI aware (its client area in physical
//! pixels, which the presenter fits the frame to) and opens at 1280x720
//! scaled by its monitor's DPI, inside the work area and centred
//! (`DS_WINDOW_SIZE=<w>x<h>`: that client size in pixels). The PC tab's Window
//! Mode: windowed, borderless fullscreen or exclusive fullscreen, on the PC tab's
//! Monitor (`crate::display`); exclusive fullscreen sets that monitor to the chosen
//! Resolution and Refresh Rate and gives it back when the game goes to the
//! background (Alt+Tab: the window minimizes) or ends. Alt+Enter or F11 switches
//! between the window and the last fullscreen mode (`DS_FULLSCREEN=1`: borderless
//! from the start, `2` exclusive, `0` windowed); neither reaches the game as a key.
//! The presenter keeps the driver from making a borderless window exclusive on its
//! own (a driver may change the display's mode for a window covering it). `DS_WINDOW_BEHIND=1`
//! (test runs on a shared desktop): shown without activation at the bottom of the
//! z-order, fullscreen too.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow};
use windows_sys::Win32::UI::HiDpi::{AdjustWindowRectExForDpi, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, GetDpiForWindow, SetThreadDpiAwarenessContext};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::WindowsAndMessaging::*;

pub struct Window {
    pub hwnd: isize,
    pub hinstance: isize,
}

static WINDOW: OnceLock<Window> = OnceLock::new();
pub static CLOSED: AtomicBool = AtomicBool::new(false);
pub static RESIZED: AtomicBool = AtomicBool::new(false);
/// The whole process was made per-monitor DPI aware at its start (`main`): every thread sees
/// the screen's real pixels, the swapchain's thread too.
pub static PROCESS_DPI_AWARE: AtomicBool = AtomicBool::new(false);
pub static CLIENT_W: AtomicU32 = AtomicU32::new(1280);
pub static CLIENT_H: AtomicU32 = AtomicU32::new(720);
/// Virtual-key states (true = down).
pub static KEYS: [AtomicBool; 256] = [const { AtomicBool::new(false) }; 256];

static FOCUSED: AtomicBool = AtomicBool::new(false);
/// Borderless fullscreen (`apply_fullscreen`).
pub static FULLSCREEN: AtomicBool = AtomicBool::new(false);
/// The window mode in effect: 0 windowed, 1 borderless fullscreen, 2 exclusive fullscreen.
static WINDOW_MODE: AtomicU32 = AtomicU32::new(0);
/// The fullscreen mode Alt+Enter returns to (1 or 2).
static LAST_FULL: AtomicU32 = AtomicU32::new(1);
/// Exclusive fullscreen held (the presenter acquires it), and given up while the game is in the
/// background.
static EXCLUSIVE: AtomicBool = AtomicBool::new(false);
static SUSPENDED: AtomicBool = AtomicBool::new(false);
/// The monitor a fullscreen window covers (HMONITOR; the presenter's exclusive mode names it).
static HMON: std::sync::atomic::AtomicIsize = std::sync::atomic::AtomicIsize::new(0);
/// The windowed placement fullscreen returns to.
static PLACEMENT: parking_lot::Mutex<Option<WINDOWPLACEMENT>> = parking_lot::Mutex::new(None);
/// Asks the UI thread for a mode (wParam 0 windowed, 1 fullscreen, 2 the
/// other one).
const WM_DS_MODE: u32 = WM_APP + 1;
/// `DS_WINDOW_BEHIND=1`: never activated or raised (test runs).
static BEHIND: AtomicBool = AtomicBool::new(false);
/// Asks the UI thread for a client size (wParam width, lParam height).
const WM_DS_SIZE: u32 = WM_APP + 2;
pub fn get() -> Option<&'static Window> {
    WINDOW.get()
}

pub fn key_down(vk: u8) -> bool {
    KEYS[vk as usize].load(Ordering::Relaxed)
}

/// The left or right key of a Shift, Ctrl or Alt key message (VK_LSHIFT ..
/// VK_RMENU): Shift by its scan code, Ctrl and Alt by the extended-key bit.
fn sided(wp: WPARAM, lp: LPARAM) -> Option<u8> {
    let extended = (lp >> 24) & 1 != 0;
    match wp as u8 {
        0x10 => Some(if (lp >> 16) & 0xFF == 0x36 { 0xA1 } else { 0xA0 }),
        0x11 => Some(if extended { 0xA3 } else { 0xA2 }),
        0x12 => Some(if extended { 0xA5 } else { 0xA4 }),
        _ => None,
    }
}

fn set_key(wp: WPARAM, lp: LPARAM, down: bool) {
    KEYS[(wp & 0xFF) as usize].store(down, Ordering::Relaxed);
    if let Some(k) = sided(wp, lp) {
        KEYS[k as usize].store(down, Ordering::Relaxed);
        // The common key is down while either side is.
        let (l, r) = match wp as u8 {
            0x10 => (0xA0, 0xA1),
            0x11 => (0xA2, 0xA3),
            _ => (0xA4, 0xA5),
        };
        KEYS[(wp & 0xFF) as usize].store(key_down(l) || key_down(r), Ordering::Relaxed);
    }
}

/// Asks the window for borderless fullscreen (`Some(true)`), windowed
/// (`Some(false)`) or the other one (`None`); from any thread.
pub fn set_fullscreen(on: Option<bool>) {
    set_window_mode(match on {
        Some(false) => 0,
        Some(true) => 1,
        None => MODE_TOGGLE,
    });
}

/// `WM_DS_MODE` arguments beyond the modes 0-2.
const MODE_TOGGLE: u32 = 3;
const MODE_REAPPLY: u32 = 4;

/// Asks the window for a mode (0 windowed, 1 borderless, 2 exclusive fullscreen); from any
/// thread.
pub fn set_window_mode(mode: u32) {
    if let Some(w) = WINDOW.get() {
        unsafe { PostMessageW(w.hwnd as HWND, WM_DS_MODE, mode as WPARAM, 0) };
    }
}

/// Tests (`window background|foreground`): the activation message Alt+Tab sends.
pub fn simulate_activation(active: bool) {
    if let Some(w) = WINDOW.get() {
        unsafe { PostMessageW(w.hwnd as HWND, WM_ACTIVATEAPP, active as WPARAM, 0) };
    }
}

/// Tests: the message a monitor's mode change sends (with the primary screen's size now).
pub fn simulate_display_change() {
    if let Some(w) = get() {
        let (cx, cy) = unsafe { (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)) };
        unsafe { PostMessageW(w.hwnd as HWND, WM_DISPLAYCHANGE, 32, ((cy as isize) << 16 | (cx as isize & 0xFFFF)) as LPARAM) };
    }
}

/// The PC tab's Monitor, Resolution or Refresh Rate changed: the window mode is applied again.
pub fn reapply_mode() {
    set_window_mode(MODE_REAPPLY);
}

/// Whether the presenter should hold exclusive fullscreen now, and on which monitor.
pub fn exclusive_wanted() -> Option<isize> {
    (EXCLUSIVE.load(Ordering::Relaxed) && !SUSPENDED.load(Ordering::Relaxed)).then(|| HMON.load(Ordering::Relaxed))
}

/// The window mode in effect (0 windowed, 1 borderless, 2 exclusive fullscreen).
pub fn window_mode() -> u32 {
    WINDOW_MODE.load(Ordering::Relaxed)
}

/// The monitor the window is on (HMONITOR) and its GDI device name.
pub fn current_monitor() -> Option<(isize, String)> {
    let w = WINDOW.get()?;
    unsafe {
        let h = MonitorFromWindow(w.hwnd as HWND, MONITOR_DEFAULTTONEAREST);
        let mut mi: windows_sys::Win32::Graphics::Gdi::MONITORINFOEXW = std::mem::zeroed();
        mi.monitorInfo.cbSize = std::mem::size_of::<windows_sys::Win32::Graphics::Gdi::MONITORINFOEXW>() as u32;
        if GetMonitorInfoW(h, &mut mi as *mut _ as *mut MONITORINFO) == 0 {
            return None;
        }
        let n = mi.szDevice.iter().position(|&c| c == 0).unwrap_or(mi.szDevice.len());
        Some((h as isize, String::from_utf16_lossy(&mi.szDevice[..n])))
    }
}

/// Asks the windowed window for a client size in pixels (ignored in
/// fullscreen); from any thread.
pub fn set_client_size(w: u32, h: u32) {
    if let Some(win) = WINDOW.get() {
        unsafe { PostMessageW(win.hwnd as HWND, WM_DS_SIZE, w as WPARAM, h as LPARAM) };
    }
}

/// UI thread: borderless fullscreen on the window's monitor, or back to the
/// windowed placement it had.
unsafe fn apply_fullscreen(hwnd: HWND, on: bool) {
    unsafe { apply_mode(hwnd, if on { LAST_FULL.load(Ordering::Relaxed).clamp(1, 2) } else { 0 }, false) };
}

/// The area a fullscreen window covers: the PC tab's Monitor (after any mode change), else
/// the monitor the window is on.
unsafe fn fullscreen_rect(hwnd: HWND) -> Option<RECT> {
    if let Some(t) = crate::display::target() {
        return Some(RECT { left: t.rect[0], top: t.rect[1], right: t.rect[2], bottom: t.rect[3] });
    }
    let mut mi: MONITORINFO = unsafe { std::mem::zeroed() };
    mi.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
    (unsafe { GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut mi) } != 0).then_some(mi.rcMonitor)
}

/// UI thread: the window centred on the PC tab's Monitor (windowed).
unsafe fn center_on_target(hwnd: HWND) {
    let Some(t) = crate::display::target() else { return };
    unsafe {
        let mut wr: RECT = std::mem::zeroed();
        GetWindowRect(hwnd, &mut wr);
        let (w, h) = (wr.right - wr.left, wr.bottom - wr.top);
        let inside = wr.left >= t.rect[0] && wr.top >= t.rect[1] && wr.right <= t.rect[2] && wr.bottom <= t.rect[3];
        if !inside {
            let x = t.rect[0] + ((t.rect[2] - t.rect[0] - w) / 2).max(0);
            let y = t.rect[1] + ((t.rect[3] - t.rect[1] - h) / 2).max(0);
            SetWindowPos(hwnd, std::ptr::null_mut(), x, y, 0, 0, SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE);
        }
    }
}

/// UI thread: puts the window in `mode` (0 windowed, 1 borderless fullscreen, 2 exclusive
/// fullscreen) on the PC tab's Monitor; `force` applies it again when it is already in effect
/// (the monitor, resolution or refresh rate changed).
unsafe fn apply_mode(hwnd: HWND, mode: u32, force: bool) {
    let was = WINDOW_MODE.load(Ordering::Relaxed);
    if mode == was && !force {
        return;
    }
    unsafe {
        // Exclusive fullscreen's display mode: kept when it is the one wanted, else given back.
        let target = crate::display::target();
        let wanted = (mode == 2).then(|| target.as_ref().and_then(|t| crate::display::wanted_mode(&t.device))).flatten();
        let keep = mode == 2 && wanted.is_some() && target.as_ref().is_some_and(|t| crate::display::current_mode(&t.device) == wanted) && crate::display::mode_changed();
        if !keep {
            crate::display::restore();
        }
        EXCLUSIVE.store(false, Ordering::Relaxed);
        SUSPENDED.store(false, Ordering::Relaxed);
        if mode == 0 {
            if was != 0 {
                FULLSCREEN.store(false, Ordering::Relaxed);
                SetWindowLongPtrW(hwnd, GWL_STYLE, (WS_OVERLAPPEDWINDOW | WS_VISIBLE) as isize);
                let saved = PLACEMENT.lock().take();
                if let Some(mut wp) = saved {
                    if BEHIND.load(Ordering::Relaxed) && wp.showCmd == SW_SHOWNORMAL as u32 {
                        wp.showCmd = SW_SHOWNOACTIVATE as u32;
                    }
                    SetWindowPlacement(hwnd, &wp);
                }
                SetWindowPos(hwnd, std::ptr::null_mut(), 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED | SWP_NOACTIVATE);
            }
            center_on_target(hwnd);
            WINDOW_MODE.store(0, Ordering::Relaxed);
            RESIZED.store(true, Ordering::SeqCst);
            crate::info!("window: windowed");
            return;
        }
        if was == 0 {
            let mut wp: WINDOWPLACEMENT = std::mem::zeroed();
            wp.length = std::mem::size_of::<WINDOWPLACEMENT>() as u32;
            if GetWindowPlacement(hwnd, &mut wp) != 0 {
                *PLACEMENT.lock() = Some(wp);
            }
        }
        if mode == 2 {
            if let (Some(t), Some(m)) = (&target, wanted) {
                if !keep {
                    crate::display::set_mode(&t.device, m);
                }
            }
        }
        let Some(r) = fullscreen_rect(hwnd) else {
            crate::warn!("window: no fullscreen ({})", std::io::Error::last_os_error());
            return;
        };
        FULLSCREEN.store(true, Ordering::Relaxed);
        SetWindowLongPtrW(hwnd, GWL_STYLE, (WS_POPUP | WS_VISIBLE) as isize);
        let behind = BEHIND.load(Ordering::Relaxed);
        let (after, quiet) = if behind { (HWND_BOTTOM, SWP_NOACTIVATE) } else { (HWND_TOP, 0) };
        SetWindowPos(hwnd, after, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_NOOWNERZORDER | SWP_FRAMECHANGED | quiet);
        HMON.store(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) as isize, Ordering::Relaxed);
        WINDOW_MODE.store(mode, Ordering::Relaxed);
        LAST_FULL.store(mode, Ordering::Relaxed);
        EXCLUSIVE.store(mode == 2, Ordering::Relaxed);
        RESIZED.store(true, Ordering::SeqCst);
        crate::info!("window: {} {}x{}", if mode == 2 { "exclusive fullscreen" } else { "borderless fullscreen" }, r.right - r.left, r.bottom - r.top);
    }
}

/// UI thread: a fullscreen window fitted to its monitor again (the desktop's layout changed).
unsafe fn refit(hwnd: HWND) {
    if !FULLSCREEN.load(Ordering::Relaxed) {
        return;
    }
    unsafe {
        let mut mi: MONITORINFO = std::mem::zeroed();
        mi.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
        if GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut mi) != 0 {
            let r = mi.rcMonitor;
            SetWindowPos(hwnd, std::ptr::null_mut(), r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOOWNERZORDER);
            HMON.store(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) as isize, Ordering::Relaxed);
        }
    }
    RESIZED.store(true, Ordering::SeqCst);
}

/// The key that closed the system text box (`ime_dialog`), kept from the game until released.
static IME_SWALLOW: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The mouse pointer (`crate::cursor`): the timer that applies a change made without the mouse
/// moving (the pad used, fullscreen at rest), whether it was last shown, and where the mouse was
/// (screen coordinates; i64::MIN before the first move, which is only the window appearing under
/// it).
const CURSOR_TIMER: usize = 0x5043;
static CURSOR_SHOWN: AtomicBool = AtomicBool::new(true);
static MOUSE_AT: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(i64::MIN);

/// Whether the mouse is over `hwnd`'s picture (its client area).
unsafe fn cursor_over(hwnd: HWND) -> bool {
    let mut p = windows_sys::Win32::Foundation::POINT { x: 0, y: 0 };
    let mut r: RECT = unsafe { std::mem::zeroed() };
    let found = unsafe { GetCursorPos(&mut p) != 0 && WindowFromPoint(p) == hwnd && windows_sys::Win32::Graphics::Gdi::ScreenToClient(hwnd, &mut p) != 0 && GetClientRect(hwnd, &mut r) != 0 };
    found && p.x >= r.left && p.x < r.right && p.y >= r.top && p.y < r.bottom
}

/// The pointer over the picture: shown (the arrow) or none.
unsafe fn cursor_show(shown: bool) {
    CURSOR_SHOWN.store(shown, Ordering::Relaxed);
    unsafe { SetCursor(if shown { LoadCursorW(std::ptr::null_mut(), IDC_ARROW) } else { std::ptr::null_mut() }) };
}

/// Whether the pointer shows over the picture now (`crate::cursor::visible`).
fn cursor_wanted() -> bool {
    crate::cursor::visible(true, FOCUSED.load(Ordering::Relaxed), FULLSCREEN.load(Ordering::Relaxed))
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    // (A mouse button or the wheel shows the pointer; what they do is handled below as before.)
    if matches!(msg, WM_LBUTTONDOWN | WM_RBUTTONDOWN | WM_MBUTTONDOWN | WM_MOUSEWHEEL) {
        crate::cursor::mouse_moved();
    }
    match msg {
        // The mouse moved: only a change of its place on the screen counts (a window moved or
        // made fullscreen under a resting mouse sends this too).
        WM_MOUSEMOVE => {
            let mut p = windows_sys::Win32::Foundation::POINT { x: 0, y: 0 };
            if unsafe { GetCursorPos(&mut p) } != 0 {
                let at = ((p.x as i64) << 32) | (p.y as u32 as i64);
                let was = MOUSE_AT.swap(at, Ordering::Relaxed);
                if was != i64::MIN && was != at {
                    crate::cursor::mouse_moved();
                }
            }
            unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
        }
        // Over the picture the pointer is none while hidden; over the frame, the system's.
        WM_SETCURSOR if (lp & 0xFFFF) as u32 == HTCLIENT => {
            unsafe { cursor_show(cursor_wanted()) };
            1
        }
        WM_TIMER if wp == CURSOR_TIMER => {
            let shown = cursor_wanted();
            if shown != CURSOR_SHOWN.load(Ordering::Relaxed) && unsafe { cursor_over(hwnd) } {
                unsafe { cursor_show(shown) };
            }
            0
        }
        WM_CLOSE => {
            CLOSED.store(true, Ordering::SeqCst);
            0
        }
        WM_SIZE => {
            let w = (lp & 0xFFFF) as u32;
            let h = ((lp >> 16) & 0xFFFF) as u32;
            if w > 0 && h > 0 {
                CLIENT_W.store(w, Ordering::Relaxed);
                CLIENT_H.store(h, Ordering::Relaxed);
                RESIZED.store(true, Ordering::SeqCst);
            }
            if wp as u32 == SIZE_MINIMIZED {
                FOCUSED.store(false, Ordering::Relaxed);
            }
            0
        }
        WM_ACTIVATE => {
            // Active and not minimized.
            FOCUSED.store((wp & 0xFFFF) as u32 != WA_INACTIVE && (wp >> 16) & 0xFFFF == 0, Ordering::Relaxed);
            crate::userpause::focus(FOCUSED.load(Ordering::Relaxed));
            // (The click that brings the window back is no choice in the save list.)
            if (wp & 0xFFFF) as u32 != WA_INACTIVE {
                crate::hle::libs::savedata::note_activation();
            }
            unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
        }
        WM_LBUTTONDOWN if !crate::panel::active() && crate::shaderprog::click((lp & 0xffff) as i16 as i32, ((lp >> 16) & 0xffff) as i16 as i32) => {
            crate::input::note_device(crate::input::DEVICE_KBM);
            0
        }
        // The save list (Load Game's characters, `savedata`): the wheel chooses, a left click
        // loads, a right click goes back.
        WM_LBUTTONDOWN | WM_RBUTTONDOWN if crate::hle::libs::savedata::list_active() => {
            crate::input::note_device(crate::input::DEVICE_KBM);
            crate::hle::libs::savedata::list_click(msg == WM_LBUTTONDOWN);
            0
        }
        WM_MOUSEWHEEL if crate::hle::libs::savedata::list_active() => {
            crate::input::note_device(crate::input::DEVICE_KBM);
            crate::hle::libs::savedata::list_wheel(((wp >> 16) & 0xFFFF) as i16 as i32);
            0
        }
        // (The Advanced Settings panel's while it is open: `crate::panel`.)
        WM_MOUSEWHEEL if crate::panel::active() => {
            crate::panel::wheel(((wp >> 16) & 0xFFFF) as i16 as i32);
            0
        }
        WM_KEYDOWN | WM_SYSKEYDOWN => {
            if wp as u16 == VK_F4_CODE && msg == WM_SYSKEYDOWN {
                // Alt+F4 closes the window.
                return unsafe { DefWindowProcW(hwnd, msg, wp, lp) };
            }
            // The system text box (the character's name, `ime_dialog`) takes the keys while it
            // is open; the key that closed it is kept from the game until it is released.
            let repeat = (lp >> 30) & 1 != 0;
            if msg == WM_KEYDOWN {
                if repeat && IME_SWALLOW.load(Ordering::Relaxed) == wp as u32 {
                    return 0;
                }
                if crate::gpu::buildfirst::key_down(wp as u8, repeat) {
                    IME_SWALLOW.store(wp as u32, Ordering::Relaxed);
                    return 0;
                }
                let ctrl = unsafe { windows_sys::Win32::UI::Input::KeyboardAndMouse::GetKeyState(0x11) } < 0;
                if crate::hle::libs::ime_dialog::key_down(wp as u8, repeat, ctrl, ((lp >> 16) & 0x1FF) as u16) {
                    crate::input::note_device(crate::input::DEVICE_KBM);
                    if !crate::hle::libs::ime_dialog::active() {
                        IME_SWALLOW.store(wp as u32, Ordering::Relaxed);
                    }
                    return 0;
                }
                // The save list (Load Game's characters, `savedata`) likewise.
                if crate::hle::libs::savedata::list_key_down(wp as u8, repeat) {
                    crate::input::note_device(crate::input::DEVICE_KBM);
                    if !crate::hle::libs::savedata::list_active() {
                        IME_SWALLOW.store(wp as u32, Ordering::Relaxed);
                    }
                    return 0;
                }
                // The Advanced Settings panel (`crate::panel`): F2 opens and closes it; while it
                // is open every key is its own (the game's input is neutral meanwhile).
                if crate::panel::key_down(wp as u8, repeat) {
                    return 0;
                }
            }
            if (wp as u16 == VK_RETURN_CODE && msg == WM_SYSKEYDOWN) || wp as u16 == VK_F11_CODE {
                // Alt+Enter, F11: windowed / the last fullscreen mode.
                if (lp >> 30) & 1 == 0 {
                    let mode = if WINDOW_MODE.load(Ordering::Relaxed) != 0 { 0 } else { LAST_FULL.load(Ordering::Relaxed).clamp(1, 2) };
                    unsafe { apply_mode(hwnd, mode, false) };
                    // The PC tab's Window Mode follows (its menu shows the mode in use).
                    let _ = crate::pcsettings::store::set_by_name("Setting_PC_WindowMode", &mode.to_string());
                }
                return 0;
            }
            if wp as u16 == VK_F10_CODE {
                // F10: the next 60 frames saved (a glitch as it happens); Ctrl+F10: every
                // thread's wait and stack written to the log (a hang the game still draws
                // through). (As a system key it would open the window's menu.)
                if (lp >> 30) & 1 == 0 {
                    if unsafe { windows_sys::Win32::UI::Input::KeyboardAndMouse::GetKeyState(0x11) } < 0 {
                        crate::stacks_hotkey();
                    } else {
                        crate::hle::libs::videoout::burst_hotkey();
                    }
                }
                return 0;
            }
            set_key(wp, lp, true);
            crate::input::note_device(crate::input::DEVICE_KBM);
            0
        }
        WM_KEYUP | WM_SYSKEYUP => {
            if IME_SWALLOW.load(Ordering::Relaxed) == wp as u32 {
                IME_SWALLOW.store(0, Ordering::Relaxed);
            }
            set_key(wp, lp, false);
            0
        }
        // Typed characters go to the system text box while it is open.
        WM_CHAR if crate::hle::libs::ime_dialog::char_typed(wp as u16, (lp >> 30) & 1 != 0, ((lp >> 16) & 0x1FF) as u16) => 0,
        // Alt with a key (Alt is walk): no menu mnemonic and its beep; Alt+Space
        // still opens the window menu.
        WM_SYSCHAR if wp != b' ' as WPARAM => 0,
        WM_DS_MODE => {
            match wp as u32 {
                m @ 0..=2 => unsafe { apply_mode(hwnd, m, false) },
                MODE_TOGGLE => unsafe { apply_fullscreen(hwnd, !FULLSCREEN.load(Ordering::Relaxed)) },
                _ => unsafe { apply_mode(hwnd, WINDOW_MODE.load(Ordering::Relaxed), true) },
            }
            0
        }
        WM_ACTIVATEAPP => {
            // Exclusive fullscreen in the background: the desktop's mode back and the window
            // minimized; in front again: the mode set once more.
            if WINDOW_MODE.load(Ordering::Relaxed) == 2 {
                if wp == 0 {
                    if !SUSPENDED.swap(true, Ordering::Relaxed) {
                        crate::display::restore();
                        RESIZED.store(true, Ordering::SeqCst);
                        unsafe { ShowWindow(hwnd, SW_MINIMIZE) };
                        crate::info!("window: exclusive fullscreen left for the desktop");
                    }
                } else if SUSPENDED.load(Ordering::Relaxed) {
                    unsafe {
                        ShowWindow(hwnd, SW_RESTORE);
                        apply_mode(hwnd, 2, true);
                    }
                }
            }
            unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
        }
        // No screen saver or monitor power-off while the game is in front (a controller alone
        // moves no mouse and presses no key Windows sees; the execution state set at creation
        // keeps the display on, this keeps the screen saver off too).
        // (SC_SCREENSAVE 0xF140, SC_MONITORPOWER 0xF170.)
        WM_SYSCOMMAND if matches!(wp & 0xFFF0, 0xF140 | 0xF170) && FOCUSED.load(Ordering::Relaxed) => 0,
        WM_DISPLAYCHANGE => {
            // A monitor's mode or the desktop's layout changed (the port's own exclusive mode,
            // or the player's): a fullscreen window covers its monitor again.
            crate::info!("window: display changed to {}x{}", lp & 0xFFFF, (lp >> 16) & 0xFFFF);
            unsafe { refit(hwnd) };
            unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
        }
        WM_DS_SIZE if !FULLSCREEN.load(Ordering::Relaxed) => {
            let mut r = RECT { left: 0, top: 0, right: wp as i32, bottom: lp as i32 };
            unsafe {
                AdjustWindowRectExForDpi(&mut r, WS_OVERLAPPEDWINDOW, 0, 0, GetDpiForWindow(hwnd).max(96));
                SetWindowPos(hwnd, std::ptr::null_mut(), 0, 0, r.right - r.left, r.bottom - r.top, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
            }
            crate::info!("window: client size {wp}x{lp} asked");
            0
        }
        WM_DPICHANGED => {
            // Moved to a monitor of another DPI: the size Windows suggests
            // (fullscreen keeps the monitor's).
            if !FULLSCREEN.load(Ordering::Relaxed) {
                let r = unsafe { &*(::platform::guestspace::host(lp as u64) as *const RECT) };
                unsafe { SetWindowPos(hwnd, std::ptr::null_mut(), r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_NOZORDER | SWP_NOACTIVATE) };
            }
            0
        }
        WM_KILLFOCUS => {
            for k in KEYS.iter() {
                k.store(false, Ordering::Relaxed);
            }
            FOCUSED.store(false, Ordering::Relaxed);
            0
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wp, lp) },
    }
}

const VK_F4_CODE: u16 = 0x73;
const VK_F11_CODE: u16 = 0x7A;
const VK_F10_CODE: u16 = 0x79;
const VK_RETURN_CODE: u16 = 0x0D;

/// `DS_WINDOW_SIZE=<w>x<h>`: the client size asked for (pixels).
fn size_override() -> Option<(i32, i32)> {
    let v = std::env::var("DS_WINDOW_SIZE").ok()?;
    let size = v.trim().split_once(['x', 'X']).and_then(|(w, h)| Some((w.trim().parse::<i32>().ok()?, h.trim().parse::<i32>().ok()?)));
    match size {
        Some((w, h)) if (160..=16384).contains(&w) && (90..=16384).contains(&h) => Some((w, h)),
        _ => {
            crate::warn!("DS_WINDOW_SIZE={v}: not a size (WxH); the default is used");
            None
        }
    }
}

/// UI thread, before the window is shown: its client area at `width`x`height`
/// scaled by the monitor's DPI (or `DS_WINDOW_SIZE`), at most the work area
/// (aspect kept), centred in it.
unsafe fn place_initial(hwnd: HWND, style: WINDOW_STYLE, width: u32, height: u32) {
    unsafe {
        let dpi = GetDpiForWindow(hwnd).max(96);
        let mut mi: MONITORINFO = std::mem::zeroed();
        mi.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
        let have_area = GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut mi) != 0;
        let area = mi.rcWork;
        let frame = |w: i32, h: i32| {
            let mut r = RECT { left: 0, top: 0, right: w, bottom: h };
            AdjustWindowRectExForDpi(&mut r, style, 0, 0, dpi);
            (r.right - r.left, r.bottom - r.top)
        };
        let asked = size_override();
        let (mut w, mut h) = asked.unwrap_or(((width * dpi / 96) as i32, (height * dpi / 96) as i32));
        if have_area && asked.is_none() {
            // Shrink (aspect kept) until the framed window fits the work area.
            let (fw, fh) = frame(w, h);
            let (aw, ah) = (area.right - area.left, area.bottom - area.top);
            if fw > aw || fh > ah {
                let s = ((aw - (fw - w)) as f64 / w as f64).min((ah - (fh - h)) as f64 / h as f64);
                (w, h) = (((w as f64 * s) as i32).max(160), ((h as f64 * s) as i32).max(90));
            }
        }
        let (fw, fh) = frame(w, h);
        let (x, y) = if have_area { (area.left + ((area.right - area.left - fw) / 2).max(0), area.top + ((area.bottom - area.top - fh) / 2).max(0)) } else { (0, 0) };
        SetWindowPos(hwnd, std::ptr::null_mut(), x, y, fw, fh, SWP_NOZORDER | SWP_NOACTIVATE);
        let mut c: RECT = std::mem::zeroed();
        GetClientRect(hwnd, &mut c);
        CLIENT_W.store((c.right - c.left).max(1) as u32, Ordering::Relaxed);
        CLIENT_H.store((c.bottom - c.top).max(1) as u32, Ordering::Relaxed);
        crate::info!(
            "window: client {}x{} at DPI {dpi} (the process {})",
            c.right - c.left,
            c.bottom - c.top,
            if PROCESS_DPI_AWARE.load(Ordering::Relaxed) { "per-monitor DPI aware" } else { "not DPI aware: Windows scaling may shrink the picture" }
        );
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Creates the window on a dedicated thread and waits until it exists.
pub fn create(title: &str, width: u32, height: u32) -> Result<&'static Window, String> {
    if let Some(w) = WINDOW.get() {
        return Ok(w);
    }
    let (tx, rx) = std::sync::mpsc::channel::<Result<(isize, isize), String>>();
    let title = title.to_string();
    std::thread::Builder::new()
        .name("ui".into())
        .spawn(move || unsafe {
            crate::log::set_thread_name("ui");
            let hinst = GetModuleHandleW(std::ptr::null());
            let class = wide("prism5_window");
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(wndproc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinst,
                // The program icon (build.rs); the title bar's small one is
                // picked from the same icon's sizes.
                hIcon: LoadIconW(hinst, 1 as _),
                hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW),
                hbrBackground: std::ptr::null_mut(),
                lpszMenuName: std::ptr::null(),
                lpszClassName: class.as_ptr(),
                hIconSm: std::ptr::null_mut(),
            };
            RegisterClassExW(&wc);
            // Per-monitor DPI awareness for this thread's windows only (the
            // text entry dialog keeps the system's scaling).
            SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
            let style = WS_OVERLAPPEDWINDOW;
            let mut rect = windows_sys::Win32::Foundation::RECT { left: 0, top: 0, right: width as i32, bottom: height as i32 };
            AdjustWindowRect(&mut rect, style, 0);
            let t = wide(&title);
            let hwnd = CreateWindowExW(
                0,
                class.as_ptr(),
                t.as_ptr(),
                style,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                rect.right - rect.left,
                rect.bottom - rect.top,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                hinst,
                std::ptr::null(),
            );
            if hwnd.is_null() {
                let _ = tx.send(Err("CreateWindowExW failed".into()));
                return;
            }
            CLIENT_W.store(width, Ordering::Relaxed);
            CLIENT_H.store(height, Ordering::Relaxed);
            place_initial(hwnd, style, width, height);
            if std::env::var("DS_WINDOW_BEHIND").is_ok_and(|v| v.trim() == "1") {
                BEHIND.store(true, Ordering::Relaxed);
                ShowWindow(hwnd, SW_SHOWNOACTIVATE);
                SetWindowPos(hwnd, HWND_BOTTOM, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
            } else {
                ShowWindow(hwnd, SW_SHOW);
            }
            // No screen saver or display sleep while the game runs (a controller alone moves
            // no mouse and presses no key Windows sees).
            windows_sys::Win32::System::Power::SetThreadExecutionState(
                windows_sys::Win32::System::Power::ES_CONTINUOUS | windows_sys::Win32::System::Power::ES_DISPLAY_REQUIRED | windows_sys::Win32::System::Power::ES_SYSTEM_REQUIRED,
            );
            // `DS_FULLSCREEN` (0, 1 or 2) over the PC tab's Window Mode; a windowed start on
            // the PC tab's Monitor.
            let mode = match std::env::var("DS_FULLSCREEN") {
                Ok(v) => v.trim().parse::<u32>().unwrap_or(0).min(2),
                Err(_) => crate::pcsettings::window_mode().unwrap_or(0).min(2),
            };
            if mode != 0 {
                apply_mode(hwnd, mode, false);
            } else {
                center_on_target(hwnd);
            }
            let _ = tx.send(Ok((hwnd as isize, hinst as isize)));
            // (The pointer's changes without mouse movement: `wndproc`'s WM_TIMER.)
            SetTimer(hwnd, CURSOR_TIMER, 200, None);
            let mut msg: MSG = std::mem::zeroed();
            while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        })
        .map_err(|e| format!("ui thread: {e}"))?;
    let (hwnd, hinstance) = rx.recv().map_err(|e| format!("ui thread died: {e}"))??;
    WINDOW.set(Window { hwnd, hinstance }).ok();
    Ok(WINDOW.get().unwrap())
}

/// A window that is never shown, with a message loop of its own (`present::headless_present`:
/// a swapchain needs a window). Its handle and the module's.
pub fn create_hidden() -> Result<(isize, isize), String> {
    let (tx, rx) = std::sync::mpsc::channel::<Result<(isize, isize), String>>();
    std::thread::Builder::new()
        .name("hidden-window".into())
        .spawn(move || unsafe {
            crate::log::set_thread_name("hidden-window");
            let hinst = GetModuleHandleW(std::ptr::null());
            let class = wide("prism5_hidden");
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: 0,
                lpfnWndProc: Some(DefWindowProcW),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinst,
                hIcon: std::ptr::null_mut(),
                hCursor: std::ptr::null_mut(),
                hbrBackground: std::ptr::null_mut(),
                lpszMenuName: std::ptr::null(),
                lpszClassName: class.as_ptr(),
                hIconSm: std::ptr::null_mut(),
            };
            RegisterClassExW(&wc);
            let hwnd = CreateWindowExW(WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW, class.as_ptr(), class.as_ptr(), WS_POPUP, 0, 0, 64, 64, std::ptr::null_mut(), std::ptr::null_mut(), hinst, std::ptr::null());
            if hwnd.is_null() {
                let _ = tx.send(Err("CreateWindowExW failed".into()));
                return;
            }
            let _ = tx.send(Ok((hwnd as isize, hinst as isize)));
            let mut msg: MSG = std::mem::zeroed();
            while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                DispatchMessageW(&msg);
            }
        })
        .map_err(|e| format!("hidden window thread: {e}"))?;
    rx.recv().map_err(|e| format!("hidden window thread died: {e}"))?
}

pub fn instance_extensions() -> Result<Vec<std::ffi::CString>, String> {
    Ok(vec![ash::khr::surface::NAME.into(), ash::khr::win32_surface::NAME.into()])
}
pub unsafe fn surface(c: &crate::gpu::vk::Ctx, hwnd: isize, hinstance: isize) -> Result<ash::vk::SurfaceKHR, String> {
    let sci = ash::vk::Win32SurfaceCreateInfoKHR::default().hinstance(hinstance).hwnd(hwnd);
    unsafe { c.win32_i.create_win32_surface(&sci, None) }.map_err(|e| format!("create surface: {e}"))
}

pub fn time_domain() -> ash::vk::TimeDomainEXT { ash::vk::TimeDomainEXT::QUERY_PERFORMANCE_COUNTER }
