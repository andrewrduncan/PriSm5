//! Translated code reaching relocated guest memory (`platform::guestspace`).
//!
//! Translated code uses guest addresses as host addresses. That holds everywhere except in
//! windows the host held and the title mapped anyway: there the title's memory lives at the
//! guest address plus the guest base. Their own host addresses stay inaccessible, so the first
//! access an instruction makes there faults. [`relocate_fault`] then patches that one instruction
//! into a branch to a *thunk*, made in the nearest island's room (`translate::thunk_words`). The
//! thunk:
//! 1. computes the access's address,
//! 2. adds the base when the address's window is relocated (a table load: the same instruction
//!    may reach other memory next time),
//! 3. does the access as the instruction would, its offset folded in,
//! 4. and branches back.
//! Where an island's room runs low, only a jump goes there, to a thunk in memory of its own
//! ([`crate::rt::Rooms`]): how many accesses a title has patched is not bounded by the room.
//! It changes no flags, and only x23 among the registers (which translated code never uses).
//! Instructions that never touch relocated memory are never patched: a title that maps nothing
//! there runs exactly the code it ran before.

use crate::a64::{Asm, Shift, Size};

/// The scratch register thunks compute the address in (`host::T[6]`: no translation uses it).
const EA: u32 = 23;
/// Saved and restored around the table lookup.
const S1: u32 = 21;
const S2: u32 = 22;

/// How an access's address is made from its base register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ea {
    /// Base plus a constant.
    Imm(i64),
    /// Base plus a register, extended and shifted (`add` extended register's option, amount).
    Reg { rm: u32, option: u32, amount: u32 },
}

/// A load or store translated code makes, as a thunk redoes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Access {
    /// The base register.
    pub rn: u32,
    pub ea: Ea,
    /// The instruction with [`EA`] as its base and no offset or writeback left.
    pub word: u32,
    /// Added to the base register after the access (pre- and post-indexed forms), else 0.
    pub writeback: i64,
}

fn sext(v: u32, bits: u32) -> i64 {
    ((v as i64) << (64 - bits)) >> (64 - bits)
}

/// The load or store `w`, if it is one a thunk can redo: every form a translation emits for a
/// guest access (`lift`, `translate`). None for anything else, and for accesses through `sp`
/// (the host's own stack).
pub fn decode(w: u32) -> Option<Access> {
    let rn = (w >> 5) & 31;
    if rn == 31 {
        return None;
    }
    let with_rn = |w: u32| (w & !(31 << 5)) | EA << 5;
    // Load/store exclusive and ordered (ldar, stlr, cas, casp, ...): base only.
    if w & 0x3f00_0000 == 0x0800_0000 {
        return Some(Access { rn, ea: Ea::Imm(0), word: with_rn(w), writeback: 0 });
    }
    // Unsigned offset (ldr, str, ldrb, ..., SIMD ldr/str q, d, s, h, b).
    if w & 0x3b00_0000 == 0x3900_0000 {
        let v = w >> 26 & 1;
        let scale = if v == 1 && w >> 23 & 1 == 1 { 4 } else { w >> 30 };
        let imm = ((w >> 10) & 0xfff) as i64 * (1 << scale);
        return Some(Access { rn, ea: Ea::Imm(imm), word: with_rn(w & !(0xfff << 10)), writeback: 0 });
    }
    // Register offset.
    if w & 0x3b20_0c00 == 0x3820_0800 {
        let v = w >> 26 & 1;
        let scale = if v == 1 && w >> 23 & 1 == 1 { 4 } else { w >> 30 };
        let (rm, option, s) = ((w >> 16) & 31, (w >> 13) & 7, (w >> 12) & 1);
        // (Then xzr, lsl #0: the address itself.)
        let word = with_rn((w & !(31 << 16 | 7 << 13 | 1 << 12)) | 31 << 16 | 0b011 << 13);
        return Some(Access { rn, ea: Ea::Reg { rm, option, amount: if s == 1 { scale } else { 0 } }, word, writeback: 0 });
    }
    // Atomic memory operations (ld<op>al, swpal) and ldapr: base only.
    if w & 0x3b20_0c00 == 0x3820_0000 {
        return Some(Access { rn, ea: Ea::Imm(0), word: with_rn(w), writeback: 0 });
    }
    // Unscaled, post-indexed, pre-indexed (ldur, stur, ldr post, str pre, ...).
    if w & 0x3b20_0000 == 0x3800_0000 {
        let imm = sext((w >> 12) & 0x1ff, 9);
        let word = with_rn(w & !(0x1ff << 12 | 3 << 10));
        return match (w >> 10) & 3 {
            0 => Some(Access { rn, ea: Ea::Imm(imm), word, writeback: 0 }),
            1 => Some(Access { rn, ea: Ea::Imm(0), word, writeback: imm }),
            3 => Some(Access { rn, ea: Ea::Imm(imm), word, writeback: imm }),
            _ => None,
        };
    }
    // RCpc unscaled (ldapur, stlur).
    if w & 0x3f20_0c00 == 0x1900_0000 {
        let imm = sext((w >> 12) & 0x1ff, 9);
        return Some(Access { rn, ea: Ea::Imm(imm), word: with_rn(w & !(0x1ff << 12)), writeback: 0 });
    }
    // Pairs (ldp, stp, ldpsw; SIMD ldp q, d, s): offset, post- and pre-indexed.
    if w & 0x3a00_0000 == 0x2800_0000 {
        let (opc, v) = (w >> 30, w >> 26 & 1);
        let scale = if v == 1 { 2 + opc } else { 2 + (opc >> 1) };
        let imm = sext((w >> 15) & 0x7f, 7) * (1 << scale);
        let mode = (w >> 23) & 3;
        // (Signed offset, no writeback, offset 0.)
        let word = with_rn((w & !(0x7f << 15 | 3 << 23)) | if mode == 0 { 0 } else { 2 << 23 });
        return match mode {
            0 | 2 => Some(Access { rn, ea: Ea::Imm(imm), word, writeback: 0 }),
            1 => Some(Access { rn, ea: Ea::Imm(0), word, writeback: imm }),
            _ => Some(Access { rn, ea: Ea::Imm(imm), word, writeback: imm }),
        };
    }
    // SIMD single structure (ld1 lane, ld1r, st1 lane) and multiple structures, no offset.
    if w & 0xbf9f_0000 == 0x0d00_0000 || w & 0xbfbf_0000 == 0x0c00_0000 {
        return Some(Access { rn, ea: Ea::Imm(0), word: with_rn(w), writeback: 0 });
    }
    None
}

/// `d = n + c` (any constant), x64.
fn add_const(a: &mut Asm, d: u32, n: u32, c: i64) {
    let m = c.unsigned_abs();
    if m >= 1 << 24 {
        a.mov_imm(true, d, c as u64);
        a.add(true, d, n, d);
        return;
    }
    let (lo, hi) = ((m & 0xfff) as u32, (m & !0xfff) as u32);
    let mut src = n;
    if c >= 0 {
        if hi != 0 {
            a.add_imm(true, d, src, hi);
            src = d;
        }
        if lo != 0 || src == n {
            a.add_imm(true, d, src, lo);
        }
    } else {
        if hi != 0 {
            a.sub_imm(true, d, src, hi);
            src = d;
        }
        if lo != 0 || src == n {
            a.sub_imm(true, d, src, lo);
        }
    }
}

/// Whether `w` is an ordered load (true) or store (false) as `lift` makes them: those that
/// `rt::fix_unaligned` turns into plain accesses with a barrier.
fn ordered(w: u32) -> Option<bool> {
    match (w & 0x3fff_fc00, w & 0x3fe0_0c00) {
        (0x38bf_c000 | 0x08df_fc00, _) | (_, 0x1940_0000) => Some(true),
        (0x089f_fc00, _) | (_, 0x1900_0000) => Some(false),
        _ => None,
    }
}

/// The thunk for `acc`, made to sit at host address `at` and return to `back`: its words.
/// `table` and `shift`: the relocation table and log2 of the base (`platform::guestspace`).
pub fn thunk(acc: &Access, at: u64, back: u64, table: u64, shift: u32) -> Vec<u32> {
    let mut a = Asm::new();
    a.stp_pre(S1, S2, 31, -16);
    match acc.ea {
        Ea::Imm(c) => add_const(&mut a, EA, acc.rn, c),
        // add x23, xn, wm/xm, <option> #amount
        Ea::Reg { rm, option, amount } => a.emit(0x8b20_0000 | rm << 16 | option << 13 | amount << 10 | acc.rn << 5 | EA),
    }
    use platform::guestspace::{ADDRESS_BITS, WINDOW_SHIFT};
    a.mov_imm(true, S1, table);
    a.ubfx(true, S2, EA, WINDOW_SHIFT, ADDRESS_BITS - WINDOW_SHIFT);
    a.ldr_reg(Size::B, S2, S1, S2, false);
    a.add_sh(true, EA, EA, S2, Shift::Lsl, shift);
    a.ldp_post(S1, S2, 31, 16);
    // (Room for the barrier, as beside the access itself in `lift`: without it one that is not
    // aligned faulted every time instead of once. Gran Turismo 7, nearly all of whose memory is
    // relocated, spent some 80% of its job threads' time in those faults, 2026-12-28.)
    let ordered = ordered(acc.word);
    if ordered == Some(false) {
        a.nop();
    }
    a.emit(acc.word);
    if ordered == Some(true) {
        a.nop();
    }
    if acc.writeback != 0 {
        add_const(&mut a, acc.rn, acc.rn, acc.writeback);
    }
    let here = at + 4 * a.len() as u64;
    match branch(here, back) {
        Some(b) => a.emit(b),
        // (Out of a branch's reach: the address is done with, its register free.)
        None => a.code.extend(jump(back)),
    }
    a.code
}

/// A jump to anywhere, through the register thunks compute the address in: `ldr x23, #8`,
/// `br x23`, the address.
pub fn jump(to: u64) -> [u32; 4] {
    [0x5800_0040 | EA, 0xd61f_0000 | EA << 5, to as u32, (to >> 32) as u32]
}

/// `b` from `from` to `to`, if in reach.
pub fn branch(from: u64, to: u64) -> Option<u32> {
    let d = (to as i64 - from as i64) / 4;
    (-(1 << 25)..1 << 25).contains(&d).then(|| 0x1400_0000 | (d as u32 & 0x03ff_ffff))
}

/// Whether `w` is a `b`: an access another thread patched already.
pub fn is_branch(w: u32) -> bool {
    w & 0xfc00_0000 == 0x1400_0000
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asm(f: impl FnOnce(&mut Asm)) -> u32 {
        let mut a = Asm::new();
        f(&mut a);
        a.code[0]
    }

    #[test]
    fn the_translations_forms_decode_with_their_offsets() {
        // ldr x1, [x2, #24]
        let d = decode(asm(|a| a.ldr(Size::X, 1, 2, 24))).unwrap();
        assert_eq!((d.rn, d.ea, d.writeback), (2, Ea::Imm(24), 0));
        assert_eq!(d.word, asm(|a| a.ldr(Size::X, 1, EA, 0)));
        // ldur w1, [x2, #-8]
        let d = decode(asm(|a| a.ldr(Size::W, 1, 2, -8))).unwrap();
        assert_eq!((d.rn, d.ea), (2, Ea::Imm(-8)));
        assert_eq!(d.word, asm(|a| a.ldr(Size::W, 1, EA, -8)) & !(0x1ff << 12));
        // str x16, [x4, #-8]! and ldr x16, [x4], #8: the call's push and the return's pop.
        let d = decode(asm(|a| a.str_pre(Size::X, 16, 4, -8))).unwrap();
        assert_eq!((d.rn, d.ea, d.writeback), (4, Ea::Imm(-8), -8));
        let d = decode(asm(|a| a.ldr_post(Size::X, 16, 4, 8))).unwrap();
        assert_eq!((d.rn, d.ea, d.writeback), (4, Ea::Imm(0), 8));
        // ldapr, stlr, casal, swpal: base only.
        for w in [asm(|a| a.ldapr(Size::X, 1, 2)), asm(|a| a.stlr(Size::W, 1, 2)), asm(|a| a.casal(Size::X, 0, 1, 2)), asm(|a| a.swpal(Size::X, 0, 1, 2))] {
            let d = decode(w).unwrap();
            assert_eq!((d.rn, d.ea, d.writeback), (2, Ea::Imm(0), 0));
            assert_eq!(d.word, (w & !(31 << 5)) | EA << 5);
        }
        // ldapur x1, [x2, #-16]
        let d = decode(asm(|a| a.ldapur(Size::X, 1, 2, -16))).unwrap();
        assert_eq!((d.rn, d.ea), (2, Ea::Imm(-16)));
        // ldp x1, x2, [x3, #16]; SIMD ldr q1, [x2, #32]
        let d = decode(asm(|a| a.ldp(1, 2, 3, 16))).unwrap();
        assert_eq!((d.rn, d.ea, d.writeback), (3, Ea::Imm(16), 0));
        let d = decode(asm(|a| a.ldr_v(16, 1, 2, 32))).unwrap();
        assert_eq!((d.rn, d.ea), (2, Ea::Imm(32)));
        // ldrb w1, [x2, x3]
        let d = decode(asm(|a| a.ldr_reg(Size::B, 1, 2, 3, false))).unwrap();
        assert_eq!((d.rn, d.ea), (2, Ea::Reg { rm: 3, option: 0b011, amount: 0 }));
        // Through sp: the host's stack, never patched.
        assert_eq!(decode(asm(|a| a.ldr(Size::X, 1, 31, 8))), None);
        // Not an access.
        assert_eq!(decode(asm(|a| a.add(true, 1, 2, 3))), None);
    }

    /// A thunk leaves `rt::backpatch` its `nop`: after an ordered load, before an ordered store.
    #[test]
    fn thunks_of_ordered_accesses_have_room_for_a_barrier() {
        const NOP: u32 = 0xd503_201f;
        let at = |w: u32| {
            let acc = decode(w).unwrap();
            let t = thunk(&acc, 0x1000, 0x2000, 0x10_0000, 44);
            let k = t.iter().position(|&x| x == acc.word).unwrap();
            (t[k - 1] == NOP, t[k + 1] == NOP)
        };
        for w in [asm(|a| a.ldapr(Size::X, 1, 2)), asm(|a| a.ldapr(Size::H, 1, 2)), asm(|a| a.ldapur(Size::W, 1, 2, -8)), asm(|a| a.ldar(Size::W, 1, 2))] {
            assert_eq!(at(w), (false, true), "{w:#x}");
        }
        for w in [asm(|a| a.stlr(Size::X, 1, 2)), asm(|a| a.stlur(Size::H, 1, 2, 255))] {
            assert_eq!(at(w), (true, false), "{w:#x}");
        }
        for w in [asm(|a| a.ldr(Size::X, 1, 2, 24)), asm(|a| a.casal(Size::X, 0, 1, 2)), asm(|a| a.swpal(Size::X, 0, 1, 2))] {
            assert_eq!(at(w), (false, false), "{w:#x}");
        }
    }

    /// Runs each form through its thunk against a relocated window, natively.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn thunks_reach_the_base_view() {
        // (Patched code: a function `fn(x0: address) -> x1` holding the access, then `ret`. A thunk
        // computes in x23, the translation's scratch register but the C caller's to keep.)
        let (lo, hi) = (0x500_0000_0000u64, 0x500_4000_0000u64);
        let l = platform::guestspace::init(lo, hi).expect("relocation");
        let g = lo + 5 * platform::guestspace::WINDOW + 0x100;
        assert!(platform::guestspace::relocate(g, 1));
        let view = platform::guestspace::host(g) & !(platform::guestspace::WINDOW - 1);
        let p = unsafe { libc::mmap(view as *mut _, platform::guestspace::WINDOW as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED, -1, 0) };
        assert_eq!(p as u64, view);
        unsafe { *(platform::guestspace::host(g + 24) as *mut u64) = 0x1122_3344_5566_7788 };
        let _ = l;
        let code = unsafe { libc::mmap(std::ptr::null_mut(), 1 << 16, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT, -1, 0) } as u64;
        let w = asm(|a| a.ldr(Size::X, 1, 0, 24));
        let acc = decode(w).unwrap();
        let t = thunk(&acc, code + 0x100, code + 8, platform::guestspace::table(), platform::guestspace::base_shift());
        let (save, restore) = (asm(|a| a.str_pre(Size::X, EA, 31, -16)), asm(|a| a.ldr_post(Size::X, EA, 31, 16)));
        let mut words = vec![save, branch(code + 4, code + 0x100).unwrap(), restore, 0xaa01_03e0 /* mov x0, x1 */, 0xd65f_03c0 /* ret */];
        words.resize(0x40, 0);
        words.extend(&t);
        unsafe { crate::rt::write_code(code, &words) };
        let f: extern "C" fn(u64) -> u64 = unsafe { std::mem::transmute(code as usize) };
        assert_eq!(f(g), 0x1122_3344_5566_7788);
        // An address in no relocated window: as it is.
        let local = Box::new([0u64; 8]);
        let mut local = local;
        local[3] = 99;
        assert_eq!(f(local.as_ptr() as u64), 99);
    }
}
