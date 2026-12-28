//! Where the title's modules go when they cannot have the console's addresses (native arm64
//! macOS: the host holds that range).
//!
//! A PS5 title may map its own memory at any address of the application area, and some do so at
//! addresses written in their code: Gran Turismo 7 keeps a pool in each 32 GiB from
//! 0xE4_0000_0000 up, GTA VI one at 0xF0_0000_0000. A fixed mapping replaces what is there, so a
//! module in such a pool's way loses its own data. The code tells which addresses it names, so
//! they are looked for before the modules are placed.

use crate::mem;

/// The modules' room: the main one and its libraries.
pub const ROOM: u64 = mem::MODULE_END - mem::MODULE_BASE;
/// The range to choose from: above what macOS and its allocator hold, below the end of the
/// addresses PS5 libc accepts (`mem::MODULE_BASE`).
const LO: u64 = 0x80_0000_0000;
const HI: u64 = 0xFC_0000_0000;
const GIB: u64 = 1 << 30;

/// The 1 GiB-aligned addresses in the range that `code` loads as constants (`mov r64, imm64`),
/// sorted. (By its bytes, wherever they are: one too many only makes a place less likely.)
pub fn named(code: &[u8]) -> Vec<u64> {
    let mut out: Vec<u64> = code
        .windows(10)
        .filter(|w| matches!(w[0], 0x48 | 0x49) && w[1] & 0xf8 == 0xb8 && w[7..] == [0; 3])
        .map(|w| u64::from_le_bytes(w[2..].try_into().unwrap()))
        .filter(|a| a % GIB == 0 && (LO..HI).contains(a))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// The modules' base for a title that names these addresses: the usual one unless a named one
/// lies in its room or as far below it; else in the widest gap between them, as near its middle
/// as `free` (a base with its room) allows. The usual one if there is none.
pub fn base(named: &[u64], free: impl Fn(u64) -> bool) -> u64 {
    let near = |b: u64| named.iter().any(|&a| a + ROOM > b && a < b + ROOM);
    if !near(mem::MODULE_BASE) && free(mem::MODULE_BASE) {
        return mem::MODULE_BASE;
    }
    let ends: Vec<u64> = std::iter::once(LO).chain(named.iter().copied()).chain([HI]).collect();
    let mut gaps: Vec<(u64, u64)> = ends.windows(2).map(|w| (w[0], w[1])).filter(|(a, b)| b - a >= 2 * ROOM).collect();
    // (The higher of two as wide.)
    gaps.sort_by_key(|&(a, b)| std::cmp::Reverse((b - a, a)));
    for (a, b) in gaps {
        let middle = (a + b) / 2;
        let mut places: Vec<u64> = (a..=b - ROOM).step_by(GIB as usize).filter(|&p| !near(p)).collect();
        places.sort_by_key(|p| p.abs_diff(middle));
        if let Some(p) = places.into_iter().find(|&p| free(p)) {
            return p;
        }
    }
    mem::MODULE_BASE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_addresses_code_names() {
        let mut code = vec![0x90; 7];
        // mov rax, 0xf400000000; mov r9, 0xe400000000; mov rcx, 1.0f above a word; a small one.
        code.extend([0x48, 0xb8, 0, 0, 0, 0, 0xf4, 0, 0, 0]);
        code.extend([0x49, 0xb9, 0, 0, 0, 0, 0xe4, 0, 0, 0]);
        code.extend([0x48, 0xb9, 0, 0, 0x80, 0x3f, 0xc0, 0, 0, 0]);
        code.extend([0x48, 0xba, 0, 0, 0, 0, 0x10, 0, 0, 0]);
        code.extend([0x48, 0xb8, 0, 0, 0, 0, 0xf4, 0, 0, 0]);
        code.extend([0x48, 0xb8, 0, 0]);
        assert_eq!(named(&code), [0xe4_0000_0000, 0xf4_0000_0000]);
        assert!(named(&[]).is_empty());
    }

    #[test]
    fn keeps_the_usual_base_unless_named() {
        assert_eq!(base(&[], |_| true), mem::MODULE_BASE);
        assert_eq!(base(&[0x84_0000_0000], |_| true), mem::MODULE_BASE);
    }

    #[test]
    fn moves_away_from_named_addresses() {
        // Gran Turismo 7's.
        let gt7 = [0x80_0000_0000, 0x84_0000_0000, 0xd2_0000_0000, 0xe0_0000_0000, 0xe4_0000_0000, 0xec_0000_0000, 0xf0_0000_0000, 0xf4_0000_0000];
        let b = base(&gt7, |_| true);
        assert!(gt7.iter().all(|&a| a + ROOM <= b || a >= b + ROOM), "{b:#x}");
        assert!((0x84_0000_0000..0xd2_0000_0000 - ROOM).contains(&b), "in the widest gap: {b:#x}");
        // Its middle taken by the host: beside it.
        let taken = b;
        let c = base(&gt7, |p| p + ROOM <= taken || p >= taken + ROOM);
        assert!(c.abs_diff(taken) == ROOM, "{c:#x}");
        // Nothing free anywhere: the usual one, whose mapping then says what is there.
        assert_eq!(base(&gt7, |_| false), mem::MODULE_BASE);
    }
}
