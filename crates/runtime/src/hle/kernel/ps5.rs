//! PS5-specific libkernel services used by the title.

use super::errno::*;
use super::sce;
use crate::hle::Registry;
use crate::{reg, sysv};
use parking_lot::Mutex;

/// Partially-resident-texture apertures (`sceKernelSetPrtAperture`): GPU reads
/// of unmapped pages inside an aperture return zero instead of faulting. The
/// GPU front end consults this table.
pub static PRT_APERTURES: Mutex<[(u64, u64); 3]> = Mutex::new([(0, 0); 3]);

/// `DS_LOW_ENERGY=1`: the title is told the console saves power, and takes its own lighter settings.
fn low_energy(switch: Option<&str>) -> bool {
    switch.map(str::trim) == Some("1")
}

#[cfg(test)]
#[test]
fn power_is_saved_only_when_asked_for() {
    assert!(low_energy(Some("1")) && !low_energy(Some("0")) && !low_energy(Some("")) && !low_energy(None));
}

sysv! {
    /// Devkit "GPI" switches; a retail console reports none.
    fn sceKernelGetGPI() -> u64 { 0 }
    /// The console's model (`a`: 2 here, titles compare it with 3 too) and whether it saves power
    /// (`b` == 1): titles ask a library named `libkernel_low_energy_mode` for it, and NBA 2K27
    /// then renders at 2560x1440 instead of 3840x2160. Off unless `DS_LOW_ENERGY=1`.
    fn sceKernelGetOperationMode(a: *mut i32, b: *mut i32) -> i32 {
        if !a.is_null() { *a = 2; }
        let saving = low_energy(std::env::var("DS_LOW_ENERGY").ok().as_deref());
        if !b.is_null() { *b = saving as i32; }
        crate::hle::stub_log(if saving { "sceKernelGetOperationMode (2, 1: saving power)" } else { "sceKernelGetOperationMode (2, 0)" }, 0);
        0
    }
    fn sceKernelSetPrtAperture(index: i32, base: u64, size: u64) -> i32 {
        if !(0..3).contains(&index) || base % crate::mem::PAGE != 0 || size % crate::mem::PAGE != 0 { return sce(EINVAL); }
        PRT_APERTURES.lock()[index as usize] = (base, size);
        crate::info!("PRT aperture {index}: {base:#x}+{size:#x}");
        0
    }
    fn sceKernelGetPrtAperture(index: i32, base: *mut u64, size: *mut u64) -> i32 {
        if !(0..3).contains(&index) { return sce(EINVAL); }
        let (b, s) = PRT_APERTURES.lock()[index as usize];
        if !base.is_null() { *base = b; }
        if !size.is_null() { *size = s; }
        0
    }
    /// Random (version 4) UUID.
    fn sceKernelUuidCreate(out: *mut u8) -> i32 {
        if out.is_null() { return sce(EINVAL); }
        let mut b = [0u8; 16];
        let mut x = crate::hle::kernel::time::process_time_us() ^ crate::hostarch::cycles() ^ 0x9E37_79B9_7F4A_7C15;
        for v in b.iter_mut() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *v = x as u8;
        }
        b[6] = (b[6] & 0x0F) | 0x40;
        b[8] = (b[8] & 0x3F) | 0x80;
        std::ptr::copy_nonoverlapping(b.as_ptr(), out, 16);
        0
    }
    /// The title registers a crash handler; this runtime reports faults itself
    /// and never invokes it (logged once).
    fn sceCoredumpRegisterCoredumpHandler(handler: u64, stack_size: u64, arg: u64) -> i32 {
        crate::info!("coredump handler {} registered (not invoked by this runtime)", crate::loader::describe_addr(handler));
        0
    }
    fn sceCoredumpUnregisterCoredumpHandler() -> i32 { 0 }

    // What a title's crash handler adds to its core dump. As the handler never runs here, the
    // calls only valid inside one answer that they were not made there, after their arguments are
    // checked; nothing is recorded. (Imported by Demon's Souls, Galactic Racer, GT7, GTA VI,
    // NBA 2K27, Ratchet & Clank, SAROS, Spider-Man 2, Silent Hill f, Wolverine and Ghost of Yōtei;
    // none called them in the logs of 2026-12-13..23.)
    fn sceCoredumpWriteUserData(data: u64, size: u64) -> i64 {
        if data == 0 || size > i32::MAX as u64 { COREDUMP_ERROR_INVALID_ARGUMENT as i64 } else { COREDUMP_ERROR_NOT_IN_HANDLER as i64 }
    }
    /// (slot 0..15, text, length up to 256): a short labelled string; accepted and dropped.
    fn sceCoredumpWriteUserString(slot: u32, text: u64, len: i32) -> i32 {
        if text == 0 || slot > 15 || !(0..=256).contains(&len) { COREDUMP_ERROR_INVALID_ARGUMENT } else { 0 }
    }
    fn sceCoredumpSetUserDataType(kind: i32) -> i32 { 0 }
    /// (a stop-information block of 8 or 16 bytes)
    fn sceCoredumpGetStopInfoCpu(info: u64, size: u64) -> i32 {
        if info == 0 || (size != 8 && size != 16) { COREDUMP_ERROR_INVALID_ARGUMENT } else { COREDUMP_ERROR_NOT_IN_HANDLER }
    }
    fn sceCoredumpGetStopInfoGpu_Agc(info: u64, size: u64) -> i32 {
        if info == 0 { COREDUMP_ERROR_INVALID_ARGUMENT } else { COREDUMP_ERROR_NOT_IN_HANDLER }
    }
    fn sceCoredumpAttachMemoryRegion(user: u32, mem: u64, size: i32) -> i32 { COREDUMP_ERROR_NOT_IN_HANDLER }
    fn sceCoredumpAttachUserMemoryFile(user: u32, mem: u64, size: i32) -> i32 { COREDUMP_ERROR_NOT_IN_HANDLER }
    fn sceCoredumpAttachUserFile(user: u32, path: u64) -> i32 {
        if path == 0 { COREDUMP_ERROR_INVALID_ARGUMENT } else { COREDUMP_ERROR_NOT_IN_HANDLER }
    }
    fn sceCoredumpAttachMemoryRegionAsUserFile(user: u32, mem: u64, size: i32, name: u64) -> i32 {
        if name == 0 { COREDUMP_ERROR_INVALID_ARGUMENT } else { COREDUMP_ERROR_NOT_IN_HANDLER }
    }
    /// (text, length): the title's own debug text, to the log (a final newline dropped, the text
    /// ending at a NUL before its length).
    fn sceCoredumpDebugTextOut(text: *const u8, len: i32) {
        if let Some(t) = coredump_text(text, len) {
            crate::info!("coredump text: {t}");
        }
    }
}

sysv! {
    // The kernel's stream writes (a devkit facility for streaming data off the console; NBA 2K27
    // imports the six, none called in the logs of 2026-12-13..23): there is no such stream here,
    // so each answers that it does not exist, with errno set, whatever its arguments.
    fn sceKernelStreamWriteCreate() -> i32 { no_stream() }
    fn sceKernelStreamWriteDelete() -> i32 { no_stream() }
    fn sceKernelStreamWriteActivate() -> i32 { no_stream() }
    fn sceKernelStreamWriteDeactivate() -> i32 { no_stream() }
    fn sceKernelStreamWriteRead() -> i32 { no_stream() }
    fn sceKernelStreamWriteWrite() -> i32 { no_stream() }
}

/// `sceKernelStreamWrite*`'s answer: no stream (ENOENT).
fn no_stream() -> i32 {
    super::set_errno(ENOENT);
    sce(ENOENT)
}

const COREDUMP_ERROR_INVALID_ARGUMENT: i32 = 0x8118_0000u32 as i32;
/// A call only valid in the title's crash handler, made outside one.
const COREDUMP_ERROR_NOT_IN_HANDLER: i32 = 0x8118_0003u32 as i32;

/// `sceCoredumpDebugTextOut`'s text: at most `len` bytes, to a NUL, without a final newline.
unsafe fn coredump_text(text: *const u8, len: i32) -> Option<String> {
    if text.is_null() || len <= 0 {
        return None;
    }
    let b = std::slice::from_raw_parts(text, len as usize);
    let b = &b[..b.iter().position(|&c| c == 0).unwrap_or(b.len())];
    let b = b.strip_suffix(b"\n").unwrap_or(b);
    Some(String::from_utf8_lossy(b).into_owned())
}

pub fn register(r: &mut Registry) {
    reg!(r, "libkernel", [
        sceKernelGetGPI, sceKernelGetOperationMode, sceKernelSetPrtAperture, sceKernelGetPrtAperture,
        sceKernelUuidCreate,
    ]);
    reg!(r, "libkernel", [
        sceKernelStreamWriteCreate, sceKernelStreamWriteDelete, sceKernelStreamWriteActivate,
        sceKernelStreamWriteDeactivate, sceKernelStreamWriteRead, sceKernelStreamWriteWrite,
    ]);
    reg!(r, "libSceCoredump", [
        sceCoredumpRegisterCoredumpHandler, sceCoredumpUnregisterCoredumpHandler, sceCoredumpWriteUserData,
        sceCoredumpWriteUserString, sceCoredumpSetUserDataType, sceCoredumpGetStopInfoCpu, sceCoredumpGetStopInfoGpu_Agc,
        sceCoredumpAttachMemoryRegion, sceCoredumpAttachUserMemoryFile, sceCoredumpAttachUserFile,
        sceCoredumpAttachMemoryRegionAsUserFile, sceCoredumpDebugTextOut,
    ]);
}

#[cfg(test)]
mod coredump_tests {
    use super::*;

    #[test]
    fn calls_for_the_crash_handler_check_their_arguments_then_say_they_were_made_outside_it() {
        unsafe {
            assert_eq!(sceCoredumpWriteUserData(0, 4), COREDUMP_ERROR_INVALID_ARGUMENT as i64);
            assert_eq!(sceCoredumpWriteUserData(0x1000, 1 << 31), COREDUMP_ERROR_INVALID_ARGUMENT as i64);
            assert_eq!(sceCoredumpWriteUserData(0x1000, 4), COREDUMP_ERROR_NOT_IN_HANDLER as i64);
            assert_eq!(sceCoredumpGetStopInfoCpu(0x1000, 12), COREDUMP_ERROR_INVALID_ARGUMENT);
            assert_eq!(sceCoredumpGetStopInfoCpu(0x1000, 16), COREDUMP_ERROR_NOT_IN_HANDLER);
            assert_eq!(sceCoredumpWriteUserString(16, 0x1000, 4), COREDUMP_ERROR_INVALID_ARGUMENT);
            assert_eq!(sceCoredumpWriteUserString(15, 0x1000, 256), 0);
            assert_eq!(sceCoredumpAttachUserFile(0, 0), COREDUMP_ERROR_INVALID_ARGUMENT);
        }
    }

    #[test]
    fn a_stream_write_finds_no_stream() {
        unsafe {
            assert_eq!(sceKernelStreamWriteCreate(), 0x8002_0002u32 as i32);
            assert_eq!(sceKernelStreamWriteWrite(), 0x8002_0002u32 as i32);
        }
    }

    #[test]
    fn debug_text_ends_at_its_length_a_nul_or_a_final_newline() {
        unsafe {
            assert_eq!(coredump_text(b"abc\ndef".as_ptr(), 4).as_deref(), Some("abc"));
            assert_eq!(coredump_text(b"ab\0cd".as_ptr(), 5).as_deref(), Some("ab"));
            assert_eq!(coredump_text(b"abcd".as_ptr(), 2).as_deref(), Some("ab"));
            assert_eq!(coredump_text(b"x".as_ptr(), 0), None);
            assert_eq!(coredump_text(std::ptr::null(), 3), None);
        }
    }
}
