//! GTA 6 trick (`DS_GTA_SLOT_FIX=1`; off without it, as it edits the title's code): a lookup of a streamed item that
//! is not there returns.
//!
//! eboot+0x25c5770 (PPSA38500 v01.002.001) finds entry (edi >> 16) of slot (edi & 0xffff) in a
//! table of streamed items. Each "not there" path clears r11 and goes on to read `[r11 + 0x2c]`:
//! the title crashed at 45 s, after the press at its title screen, in 3 of 8 runs of 2026-12-18.
//! An entry without data (that byte 0) makes the function return with nothing done; now a missing
//! one does too. Applied by `platform/unix/loader_hooks.rs`; in translated code (native
//! arm64) `missing_item` does the same. The three ways to the crash jump to, or are, a `ret`; nothing else changes.

/// What is expected where, and what replaces it (module-relative).
const EDITS: [(usize, &[u8], &[u8]); 3] = [
    // jne +0x10 (the slot is empty) -> the `ret` before the function
    (0x25c57c4, &[0x75, 0x10], &[0x75, 0xA4]),
    // jae +9 (past the slot's entries) -> the same
    (0x25c57cb, &[0x73, 0x09], &[0x73, 0x9D]),
    // xor r11d, r11d; jmp: no slot -> ret
    (0x25c5d33, &[0x45, 0x31, 0xDB, 0xE9, 0x9B, 0xFA, 0xFF, 0xFF], &[0xC3]),
];
/// The `ret` before the function (and its padding), and the read that crashed.
const AROUND: [(usize, &[u8]); 2] = [(0x25c576a, &[0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0x4C, 0x8B, 0x15]), (0x25c57e7, &[0x41, 0x8A, 0x43, 0x2C])];

/// Edits the executable's image if it is the one described: whether it did.
fn edit(image: &mut [u8]) -> bool {
    let is = |at: usize, b: &[u8]| image.get(at..at + b.len()) == Some(b);
    if !AROUND.iter().all(|&(at, b)| is(at, b)) || !EDITS.iter().all(|&(at, b, _)| is(at, b)) {
        return false;
    }
    for (at, _, new) in EDITS {
        image[at..at + new.len()].copy_from_slice(new);
    }
    true
}

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_GTA_SLOT_FIX").is_ok_and(|v| v == "1"))
}

/// What the translated title's lookup reads for an item that is not there: no data.
#[cfg(not(target_arch = "x86_64"))]
static NO_ITEM: [u64; 32] = [0; 32];

#[cfg(not(target_arch = "x86_64"))]
guest! {
/// eboot+0x25c57e7 in translated code (`cpu.patches`): a null item (r11) becomes one without data.
pub extern "sysv64" fn missing_item(regs: *const u64, _arg: u32) {
    let r11 = unsafe { &mut *(regs as *mut u64).add(11) };
    if *r11 == 0 && on() {
        *r11 = NO_ITEM.as_ptr() as u64;
    }
}
}

pub fn apply(image: &mut [u8]) {
    if !on() {
        return;
    }
    if edit(image) {
        crate::info!("GTA slot lookup (eboot+0x25c5770): a missing streamed item returns instead of crashing (DS_GTA_SLOT_FIX)");
    }
}

#[test]
fn only_the_described_code_is_edited() {
    let mut image = vec![0u8; 0x25c6000];
    for (at, b) in AROUND {
        image[at..at + b.len()].copy_from_slice(b);
    }
    assert!(!edit(&mut image) && !edit(&mut []), "another executable is left alone");
    for (at, b, _) in EDITS {
        image[at..at + b.len()].copy_from_slice(b);
    }
    assert!(edit(&mut image));
    // Both short jumps land on the `ret`.
    for at in [0x25c57c4usize, 0x25c57cb] {
        assert_eq!((at + 2).wrapping_add_signed(image[at + 1] as i8 as isize), 0x25c576a);
    }
    assert_eq!((image[0x25c576a], image[0x25c5d33]), (0xC3, 0xC3));
    assert!(!edit(&mut image), "once");
}
