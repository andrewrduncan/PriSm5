use super::libs;
use std::sync::atomic::Ordering;

/// Defines HLE functions with the System V ABI and optional entry tracing.
/// Called on a fiber's own (title-sized) stack, the body runs on the
/// fiber's host stack (see `libs::fiber`).
#[cfg(target_arch = "x86_64")]
#[macro_export]
macro_rules! sysv {
    ( $( $(#[$m:meta])* fn $name:ident ( $( $arg:ident : $ty:ty ),* $(,)? ) $( -> $ret:ty )? $body:block )* ) => {
        $( guest! {
            $(#[$m])*
            #[allow(non_snake_case, unused_variables, unused_unsafe, clippy::missing_safety_doc)]
            pub unsafe extern "sysv64" fn $name( $( $arg : $ty ),* ) $( -> $ret )? {
                let __traced = $crate::log::TRACE_HLE.load(std::sync::atomic::Ordering::Relaxed)
                    && $crate::hle::trace_call(stringify!($name), &[ $( $crate::hle::ArgFmt::fmt_arg(&$arg) ),* ]);
                let __body = move || $( -> $ret )? { unsafe { $body } };
                $crate::hle::kernel::guest_exception::hle_enter();
                let __r = match $crate::hle::libs::fiber::on_fiber_stack() {
                    Some(fiber) => unsafe { $crate::hle::libs::fiber::on_host_stack(fiber, __body) },
                    None => __body(),
                };
                $crate::hle::kernel::guest_exception::hle_exit();
                if __traced { $crate::hle::trace_return(stringify!($name), &__r); }
                __r
            }
        } )*
    };
}

/// `sysv!` where the guest's calls come through `recomp::native`'s bridges (native arm64): the
/// 9th parameter on (which may be passed on the stack) in a whole 64-bit slot, narrowed in the
/// function. The guest passes every stack argument in an 8-byte slot, and the bridge copies
/// them so, while Apple's arm64 convention packs a callee's stack arguments at their own sizes:
/// a 10th argument, a u32 after a u32, was read from the 9th's upper half (2026-12-19:
/// `sceAgcCbReleaseMem`'s INT_SEL came out set, and every end-of-pipe write became an
/// interrupt the CPU performs after the GPU's work, ~100 a frame in a chain). An argument in a
/// register is the same widened (its upper half, which System V leaves undefined, dropped).
#[cfg(not(target_arch = "x86_64"))]
#[macro_export]
macro_rules! sysv {
    ( $( $(#[$m:meta])* fn $name:ident ( $( $arg:ident : $ty:ty ),* $(,)? ) $( -> $ret:ty )? $body:block )* ) => {
        $( $crate::sysv_one! { { $(#[$m])* } $name { $( -> $ret )? } $body [] [] [] [] $( $arg : $ty , )* } )*
    };
}

/// One `sysv!` function (native arm64): its parameters placed one by one ([as the signature
/// has them] [register ones narrowed] [stack ones narrowed] [a token per parameter so far]).
#[cfg(not(target_arch = "x86_64"))]
#[macro_export]
macro_rules! sysv_one {
    ({ $(#[$m:meta])* } $name:ident { $($ret:tt)* } $body:block [ $( $p:ident : $pt:ty , )* ] [ $( $r:ident : $rt:ty , )* ] [ $( $w:ident : $wt:ty , )* ] [ $($n:tt)* ]) => {
        $(#[$m])*
        #[allow(non_snake_case, unused_variables, unused_unsafe, clippy::missing_safety_doc, clippy::too_many_arguments)]
        pub unsafe extern "C" fn $name( $( $p : $pt ),* ) $($ret)* {
            $( let $r: $rt = $crate::hle::GuestReg::from_reg($r); )*
            $( let $w: $wt = $crate::hle::GuestSlot::from_slot($w); )*
            let __traced = $crate::log::TRACE_HLE.load(std::sync::atomic::Ordering::Relaxed)
                && $crate::hle::trace_call(stringify!($name), &[ $( $crate::hle::ArgFmt::fmt_arg(&$p) ),* ]);
            let __body = move || $($ret)* { unsafe { $body } };
            $crate::hle::kernel::guest_exception::hle_enter();
            let __r = match $crate::hle::libs::fiber::on_fiber_stack() {
                Some(fiber) => unsafe { $crate::hle::libs::fiber::on_host_stack(fiber, __body) },
                None => __body(),
            };
            $crate::hle::kernel::guest_exception::hle_exit();
            if __traced { $crate::hle::trace_return(stringify!($name), &__r); }
            __r
        }
    };
    ({ $($m:tt)* } $name:ident { $($ret:tt)* } $body:block [ $($p:tt)* ] [ $($r:tt)* ] [ $($w:tt)* ] [ _ _ _ _ _ _ _ _ $($n:tt)* ] $arg:ident : $ty:ty , $($rest:tt)*) => {
        $crate::sysv_one! { { $($m)* } $name { $($ret)* } $body [ $($p)* $arg : <$ty as $crate::hle::GuestSlot>::Slot , ] [ $($r)* ] [ $($w)* $arg : $ty , ] [ _ _ _ _ _ _ _ _ $($n)* _ ] $($rest)* }
    };
    ({ $($m:tt)* } $name:ident { $($ret:tt)* } $body:block [ $($p:tt)* ] [ $($r:tt)* ] [ $($w:tt)* ] [ $($n:tt)* ] $arg:ident : $ty:ty , $($rest:tt)*) => {
        $crate::sysv_one! { { $($m)* } $name { $($ret)* } $body [ $($p)* $arg : <$ty as $crate::hle::GuestReg>::Reg , ] [ $($r)* $arg : $ty , ] [ $($w)* ] [ $($n)* _ ] $($rest)* }
    };
}

/// A parameter type as it comes in a register (`sysv!` on native arm64): an integer narrower
/// than 32 bits (or a bool) in a 32-bit one, narrowed in the function. Apple's arm64 convention
/// has the caller extend such an argument to 32 bits, which System V doesn't ask of the guest.
pub trait GuestReg: Sized {
    type Reg;
    fn from_reg(r: Self::Reg) -> Self;
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! reg_narrow { ($($t:ty),*) => { $( impl GuestReg for $t { type Reg = u32; #[inline(always)] fn from_reg(r: u32) -> $t { r as $t } } )* } }
#[cfg(not(target_arch = "x86_64"))]
reg_narrow!(u8, u16, i8, i16);
#[cfg(not(target_arch = "x86_64"))]
impl GuestReg for bool {
    type Reg = u32;
    #[inline(always)]
    fn from_reg(r: u32) -> bool {
        r as u8 != 0
    }
}
macro_rules! reg_self { ($($t:ty),*) => { $( impl GuestReg for $t { type Reg = $t; #[inline(always)] fn from_reg(r: $t) -> $t { r } } )* } }
#[cfg(target_arch = "x86_64")]
reg_self!(u8, u16, i8, i16, bool);
reg_self!(u32, u64, usize, i32, i64, isize, f32, f64);
impl<T> GuestReg for *const T {
    type Reg = *const T;
    #[inline(always)]
    fn from_reg(r: *const T) -> *const T {
        // (A guest pointer: its host address, `platform::guestspace`; the same unless the
        // title's memory there is relocated.)
        ::platform::guestspace::host(r as u64) as *const T
    }
}
impl<T> GuestReg for *mut T {
    type Reg = *mut T;
    #[inline(always)]
    fn from_reg(r: *mut T) -> *mut T {
        // (A guest pointer: its host address, `platform::guestspace`; the same unless the
        // title's memory there is relocated.)
        ::platform::guestspace::host(r as u64) as *mut T
    }
}

/// A parameter type's guest slot (`sysv!` on native arm64).
pub trait GuestSlot: Sized {
    type Slot;
    fn from_slot(s: Self::Slot) -> Self;
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! slot_int { ($($t:ty),*) => { $( impl GuestSlot for $t { type Slot = u64; #[inline(always)] fn from_slot(s: u64) -> $t { s as $t } } )* } }
#[cfg(not(target_arch = "x86_64"))]
slot_int!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize);
#[cfg(not(target_arch = "x86_64"))]
impl GuestSlot for bool {
    type Slot = u64;
    #[inline(always)]
    fn from_slot(s: u64) -> bool {
        s as u8 != 0
    }
}
/// (Types that are their own slot: on x86-64 all of them.)
macro_rules! slot_self { ($($t:ty),*) => { $( impl GuestSlot for $t { type Slot = $t; #[inline(always)] fn from_slot(s: $t) -> $t { s } } )* } }
#[cfg(target_arch = "x86_64")]
slot_self!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize, bool);
slot_self!(f32, f64);
impl<T> GuestSlot for *const T {
    type Slot = *const T;
    #[inline(always)]
    fn from_slot(s: *const T) -> *const T {
        // (A guest pointer: its host address, `platform::guestspace`; the same unless the
        // title's memory there is relocated.)
        ::platform::guestspace::host(s as u64) as *const T
    }
}
impl<T> GuestSlot for *mut T {
    type Slot = *mut T;
    #[inline(always)]
    fn from_slot(s: *mut T) -> *mut T {
        // (A guest pointer: its host address, `platform::guestspace`; the same unless the
        // title's memory there is relocated.)
        ::platform::guestspace::host(s as u64) as *mut T
    }
}

/// `sysv!` for functions that must run on the caller's stack (fiber
/// switches save and replace it).
#[macro_export]
macro_rules! sysv_on_guest_stack {
    ( $( $(#[$m:meta])* fn $name:ident ( $( $arg:ident : $ty:ty ),* $(,)? ) $( -> $ret:ty )? $body:block )* ) => {
        $( guest! {
            $(#[$m])*
            #[allow(non_snake_case, unused_variables, unused_unsafe, clippy::missing_safety_doc)]
            pub unsafe extern "sysv64" fn $name( $( $arg : $ty ),* ) $( -> $ret )? {
                if $crate::log::TRACE_HLE.load(std::sync::atomic::Ordering::Relaxed) {
                    $crate::hle::trace_call(stringify!($name), &[ $( $crate::hle::ArgFmt::fmt_arg(&$arg) ),* ]);
                }
                unsafe { $body }
            }
        } )*
    };
}

/// Registers functions by identifier under a library name.
#[macro_export]
macro_rules! reg {
    ($r:expr, $lib:expr, [ $( $f:ident ),* $(,)? ]) => {
        $( $r.func($lib, stringify!($f), $f as *const () as usize as u64); )*
    };
}

/// Room below which an entry on a fiber stack is reported.
const STACK_WARN: u64 = 4 << 10;

/// Reports entries (the exception handler: the kernel's exception frame is
/// on the faulting stack) with less than STACK_WARN bytes left on a fiber
/// stack, once per name and at every new minimum.
#[inline(always)]
pub fn stack_check(name: &'static str) {
    let lo = libs::fiber::stack_lo();
    if lo != 0 {
        let rsp = crate::hostarch::stack_pointer();
        let room = rsp.wrapping_sub(lo);
        if room < STACK_WARN {
            stack_low(name, room, lo);
        }
    }
}

#[cold]
#[inline(never)]
fn stack_low(name: &'static str, room: u64, lo: u64) {
    static MIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    static SEEN: parking_lot::Mutex<Option<std::collections::HashSet<&'static str>>> = parking_lot::Mutex::new(None);
    let new_min = MIN.fetch_min(room, Ordering::Relaxed) > room;
    let first = SEEN.lock().get_or_insert_with(Default::default).insert(name);
    if new_min || first {
        crate::warn!("{name} entered on a fiber stack with {room:#x} bytes left (stack bottom {lo:#x}){}", if new_min { " (new minimum)" } else { "" });
    }
}

pub trait ArgFmt {
    fn fmt_arg(&self) -> String;
}
macro_rules! argfmt_int { ($($t:ty),*) => { $( impl ArgFmt for $t { fn fmt_arg(&self) -> String { format!("{:#x}", self) } } )* } }
argfmt_int!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize);
impl ArgFmt for bool {
    fn fmt_arg(&self) -> String {
        self.to_string()
    }
}
impl ArgFmt for f32 {
    fn fmt_arg(&self) -> String {
        self.to_string()
    }
}
impl ArgFmt for f64 {
    fn fmt_arg(&self) -> String {
        self.to_string()
    }
}
impl<T> ArgFmt for *const T {
    fn fmt_arg(&self) -> String {
        format!("{:p}", *self)
    }
}
impl<T> ArgFmt for *mut T {
    fn fmt_arg(&self) -> String {
        format!("{:p}", *self)
    }
}

/// Logs a traced call; whether its result is logged too (`DS_TRACE_HLE=<names>`: the named
/// calls' are, as they are few; every call's would double the full trace).
pub fn trace_call(name: &str, args: &[String]) -> bool {
    match TRACE_FILTER.get() {
        Some(names) => {
            let on = names.iter().any(|n| name.to_ascii_lowercase().contains(n.as_str()));
            if on {
                crate::log::write(crate::log::Level::Info, format_args!("hle {}({})", name, args.join(", ")));
            }
            on
        }
        None => {
            crate::log::write(crate::log::Level::Debug, format_args!("hle {}({})", name, args.join(", ")));
            false
        }
    }
}

/// Logs a traced call's result (see `trace_call`).
pub fn trace_return<T: std::fmt::Debug>(name: &str, r: &T) {
    crate::log::write(crate::log::Level::Info, format_args!("hle {name} -> {r:#x?}"));
}

/// `DS_TRACE_HLE=<name>,...`: the traced calls' name parts, lower case (none: every call).
static TRACE_FILTER: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();

/// Traces only the HLE calls whose names contain one of `list`'s comma-separated parts.
pub fn set_trace_filter(list: &str) {
    let _ = TRACE_FILTER.set(list.split(',').map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()).collect());
}

// ---------------------------------------------------------------------------
// Calling guest code from host code

// u64 ds_call_guest(args: *const [u64; 6], addr)  [sysv64]
// Calls the guest function with the frame pointer 0, as a guest thread's entry has it
// (`thread::ds_guest_thread_call`): a title's walk over its saved frame pointers ends at the
// callback's first frame and doesn't go on into the host's, where rbp holds any value. (The
// unwind data goes by rsp for that reason.)
#[cfg(target_arch = "x86_64")]
macro_rules! call_guest_entry {
    ($start:literal, $pushed:literal, $popped:literal, $end:literal) => {
        std::arch::global_asm!(
            ".globl ds_call_guest",
            $start,
            "ds_call_guest:",
            "push rbp",
            $pushed,
            "mov r10, rdi",
            "mov r11, rsi",
            "mov rdi, [r10]",
            "mov rsi, [r10+8]",
            "mov rdx, [r10+16]",
            "mov rcx, [r10+24]",
            "mov r8, [r10+32]",
            "mov r9, [r10+40]",
            "xor eax, eax",
            "xor ebp, ebp",
            "call r11",
            "pop rbp",
            $popped,
            "ret",
            $end,
        );
    };
}
#[cfg(all(target_arch = "x86_64", windows))]
call_guest_entry!(".seh_proc ds_call_guest", ".seh_pushreg rbp\n.seh_endprologue", "", ".seh_endproc");
#[cfg(all(target_arch = "x86_64", not(windows)))]
call_guest_entry!("", ".cfi_startproc\n.cfi_def_cfa_offset 16\n.cfi_offset rbp, -16", ".cfi_def_cfa_offset 8\n.cfi_restore rbp", ".cfi_endproc");

#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" {
    #[cfg_attr(target_os = "macos", link_name = "\x01ds_call_guest")]
    fn ds_call_guest(args: *const [u64; 6], addr: u64) -> u64;
}
// (No title callbacks without title code.)
#[cfg(not(target_arch = "x86_64"))]
unsafe fn ds_call_guest(_args: *const [u64; 6], _addr: u64) -> u64 {
    crate::hostarch::no_title_code("a title callback")
}

#[cfg(all(test, target_arch = "x86_64"))]
mod call_guest_tests {
    // [sysv64] The frame pointer it was entered with * 2, plus its six arguments, each by its place.
    std::arch::global_asm!(
        ".globl ds_test_callback",
        "ds_test_callback:",
        "lea rax, [rbp*2]",
        "add rax, rdi",
        "lea rax, [rax+rsi*2]",
        "lea rax, [rax+rdx*4]",
        "lea rax, [rax+rcx*8]",
        "shl r8, 4",
        "add rax, r8",
        "shl r9, 5",
        "add rax, r9",
        "ret",
    );
    unsafe extern "sysv64" {
        #[cfg_attr(target_os = "macos", link_name = "\x01ds_test_callback")]
        fn ds_test_callback();
    }

    /// A callback finds no caller's frame, its six arguments arrive, ours is back afterwards.
    #[test]
    fn a_callback_starts_the_chain_of_frames() {
        fn frame_pointer() -> u64 {
            let r: u64;
            unsafe { std::arch::asm!("mov {}, rbp", out(reg) r, options(nomem, nostack)) };
            r
        }
        let before = frame_pointer();
        let got = unsafe { super::ds_call_guest(&[1; 6], ds_test_callback as *const () as u64) };
        assert_eq!(got, 63);
        assert_eq!(frame_pointer(), before);
    }
}

/// The 6 argument registers of a call with `args`: 0 where it has none. (A title's function may
/// take more than its caller here passes: a module's start calls its third argument unless that
/// is 0. What the register held before sent God of War Sons of Sparta to address 0x73.)
fn six_args(args: &[u64]) -> [u64; 6] {
    let mut a = [0u64; 6];
    for (to, from) in a.iter_mut().zip(args) {
        *to = *from;
    }
    a
}

#[test]
fn arguments_not_given_are_zero() {
    assert_eq!(six_args(&[]), [0; 6]);
    assert_eq!(six_args(&[7, 8]), [7, 8, 0, 0, 0, 0]);
    assert_eq!(six_args(&[1, 2, 3, 4, 5, 6]), [1, 2, 3, 4, 5, 6]);
}

/// Calls a guest function with up to 6 integer arguments (System V ABI).
pub unsafe fn call_guest(addr: u64, args: &[u64]) -> u64 {
    // Native arm64: through the translation (fibers' own stacks not yet).
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let depth = crate::hle::kernel::guest_exception::guest_call_begin();
        let r = crate::native::call(addr, &six_args(args));
        crate::hle::kernel::guest_exception::guest_call_end(depth);
        return r;
    }
    #[allow(unreachable_code)]
    unsafe {
        let a = six_args(args);
        let depth = crate::hle::kernel::guest_exception::guest_call_begin();
        let r = libs::fiber::guest_callback(|| ds_call_guest(&a, addr));
        crate::hle::kernel::guest_exception::guest_call_end(depth);
        r
    }
}

// ---------------------------------------------------------------------------
// Guest memory helpers

pub unsafe fn cstr<'a>(p: *const u8) -> &'a str {
    if p.is_null() {
        return "";
    }
    unsafe {
        let s = std::ffi::CStr::from_ptr(::platform::guestspace::host(p as u64) as *const std::ffi::c_char);
        s.to_str().unwrap_or("<non-utf8>")
    }
}

pub unsafe fn write_cstr(dst: *mut u8, cap: usize, s: &str) {
    if dst.is_null() || cap == 0 {
        return;
    }
    let n = s.len().min(cap - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), dst, n);
        *dst.add(n) = 0;
    }
}

// ---------------------------------------------------------------------------
// Explicit fixed-result functions (documented offline/no-device behavior).

static STUB_SEEN: parking_lot::Mutex<Option<std::collections::HashSet<&'static str>>> = parking_lot::Mutex::new(None);

pub fn stub_log(name: &'static str, ret: i64) {
    let mut g = STUB_SEEN.lock();
    let set = g.get_or_insert_with(Default::default);
    if set.insert(name) {
        crate::info!("{name} -> {ret:#x} (fixed HLE result)");
    }
}

/// Defines functions that ignore their arguments and return a fixed value.
#[macro_export]
macro_rules! fixed {
    ( $( $name:ident => $ret:expr ),* $(,)? ) => {
        $( guest! {
            #[allow(non_snake_case)]
            pub extern "sysv64" fn $name() -> i64 {
                let r = ($ret) as i64;
                $crate::hle::stub_log(stringify!($name), r);
                r
            }
        } )*
    };
}
