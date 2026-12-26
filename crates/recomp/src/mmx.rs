//! MMX, interpreted: the eight 64-bit `mm` registers are the x87 registers' significands
//! (physical register k is `mm`k). Every MMX instruction but `emms` sets TOP to 0 and tags all
//! eight valid; a register it writes gets the exponent and sign bits all set (0xffff), as on
//! hardware. `emms` tags them all empty. Titles use MMX in old hand-written codec and blit
//! routines (Madden 27's eboot: ~600 instructions).

use crate::state::Cpu;
use iced_x86::{Instruction, MemorySize, Mnemonic, OpKind, Register};

/// Whether `i` is an MMX instruction this module runs.
pub fn is_mmx(i: &Instruction) -> bool {
    i.mnemonic() == Mnemonic::Emms || (0..i.op_count()).any(|k| i.op_kind(k) == OpKind::Register && is_mm(i.op_register(k)))
}

fn is_mm(r: Register) -> bool {
    (Register::MM0 as u32..=Register::MM7 as u32).contains(&(r as u32))
}

fn mm_index(r: Register) -> usize {
    r as usize - Register::MM0 as usize
}

fn get_mm(cpu: &Cpu, k: usize) -> u64 {
    u64::from_le_bytes(cpu.x87[32 + 16 * k..40 + 16 * k].try_into().unwrap())
}

fn set_mm(cpu: &mut Cpu, k: usize, v: u64) {
    cpu.x87[32 + 16 * k..40 + 16 * k].copy_from_slice(&v.to_le_bytes());
    cpu.x87[40 + 16 * k..42 + 16 * k].copy_from_slice(&0xffffu16.to_le_bytes());
    cpu.x87[42 + 16 * k..48 + 16 * k].fill(0);
}

/// The x87 state as MMX leaves it: TOP 0 (the registers rotated so ST(k) is physical k) and
/// every tag valid (`emms`: empty).
fn enter(cpu: &mut Cpu, emms: bool) {
    let fsw = u16::from_le_bytes([cpu.x87[2], cpu.x87[3]]);
    let top = (fsw >> 11 & 7) as usize;
    if top != 0 {
        // (The saved image holds ST(i) at slot i: physical (top + i) & 7. Slot k becomes physical k.)
        let old: Vec<[u8; 16]> = (0..8).map(|k| cpu.x87[32 + 16 * k..48 + 16 * k].try_into().unwrap()).collect();
        for (i, s) in old.iter().enumerate() {
            let p = (top + i) & 7;
            cpu.x87[32 + 16 * p..48 + 16 * p].copy_from_slice(s);
        }
    }
    cpu.x87[2..4].copy_from_slice(&(fsw & !0x3800).to_le_bytes());
    cpu.x87[4] = if emms { 0 } else { 0xff };
}

fn read_mem(a: u64, bytes: usize) -> u64 {
    let mut b = [0u8; 8];
    unsafe { std::ptr::copy_nonoverlapping(platform::guestspace::host(a) as *const u8, b.as_mut_ptr(), bytes) };
    u64::from_le_bytes(b)
}

fn write_mem(a: u64, v: u64, bytes: usize) {
    unsafe { std::ptr::copy_nonoverlapping(v.to_le_bytes().as_ptr(), platform::guestspace::host(a) as *mut u8, bytes) };
}

/// Lane-wise `f` over `bits`-wide lanes of two 64-bit values.
fn lanes(x: u64, y: u64, bits: u32, f: impl Fn(u64, u64) -> u64) -> u64 {
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    (0..64 / bits).fold(0, |acc, k| {
        let s = k * bits;
        acc | (f(x >> s & mask, y >> s & mask) & mask) << s
    })
}

fn sx(v: u64, bits: u32) -> i64 {
    ((v << (64 - bits)) as i64) >> (64 - bits)
}

fn sat_s(v: i64, bits: u32) -> u64 {
    let (lo, hi) = (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1);
    v.clamp(lo, hi) as u64
}

fn sat_u(v: i64, bits: u32) -> u64 {
    v.clamp(0, (1i64 << bits) - 1) as u64
}

/// Interleaves the low (`high` false) or high halves' `bits`-wide lanes of x and y.
fn unpack(x: u64, y: u64, bits: u32, high: bool) -> u64 {
    let n = 32 / bits;
    let mask = (1u64 << bits) - 1;
    let base = if high { 32 } else { 0 };
    (0..n).fold(0, |acc, k| {
        let s = base + k * bits;
        acc | (x >> s & mask) << (2 * k * bits) | (y >> s & mask) << ((2 * k + 1) * bits)
    })
}

pub fn exec(cpu: &mut Cpu, i: &Instruction, gpr: impl Fn(&Cpu, Register) -> u64, ea: impl Fn(&Cpu, &Instruction) -> u64) -> Result<(), String> {
    use Mnemonic as M;
    let m = i.mnemonic();
    if m == M::Emms {
        enter(cpu, true);
        return Ok(());
    }
    enter(cpu, false);
    // The second operand's value (64 bits; 32 for the `_mmm32` forms and `movd`).
    let src = |cpu: &Cpu, k: u32| -> u64 {
        match i.op_kind(k) {
            OpKind::Register if is_mm(i.op_register(k)) => get_mm(cpu, mm_index(i.op_register(k))),
            OpKind::Register => gpr(cpu, i.op_register(k)),
            OpKind::Memory => {
                let bytes = match i.memory_size() {
                    MemorySize::UInt32 | MemorySize::Int32 | MemorySize::Packed32_UInt8 | MemorySize::Packed32_Int8 | MemorySize::Packed32_UInt16 | MemorySize::Packed32_Int16 | MemorySize::DwordOffset => 4,
                    _ if m == M::Movd => 4,
                    _ => 8,
                };
                read_mem(ea(cpu, i), bytes)
            }
            _ => i.immediate(k),
        }
    };
    // Stores and moves out of an mm register.
    if matches!(m, M::Movq | M::Movd) && !(i.op_kind(0) == OpKind::Register && is_mm(i.op_register(0))) {
        let v = get_mm(cpu, mm_index(i.op_register(1)));
        let bytes = if m == M::Movd { 4 } else { 8 };
        match i.op_kind(0) {
            OpKind::Memory => write_mem(ea(cpu, i), v, bytes),
            OpKind::Register => {
                let r = i.op_register(0);
                let n = r.full_register() as usize - Register::RAX as usize;
                cpu.gpr[n] = if bytes == 4 { v & 0xffff_ffff } else { v };
            }
            _ => return Err("mmx store form".into()),
        }
        return Ok(());
    }
    if !(i.op_kind(0) == OpKind::Register && is_mm(i.op_register(0))) {
        return Err(format!("mmx form {:?}", i.code()));
    }
    let d = mm_index(i.op_register(0));
    let x = get_mm(cpu, d);
    let y = src(cpu, 1);
    // Shift counts: an immediate, or the whole 64-bit source.
    let count = |bits: u32| -> Option<u32> { if y >= bits as u64 { None } else { Some(y as u32) } };
    let r = match m {
        M::Movq => y,
        M::Movd => y & 0xffff_ffff,
        M::Pxor => x ^ y,
        M::Pand => x & y,
        M::Por => x | y,
        M::Pandn => !x & y,
        M::Paddb => lanes(x, y, 8, |a, b| a.wrapping_add(b)),
        M::Paddw => lanes(x, y, 16, |a, b| a.wrapping_add(b)),
        M::Paddd => lanes(x, y, 32, |a, b| a.wrapping_add(b)),
        M::Paddq => x.wrapping_add(y),
        M::Psubb => lanes(x, y, 8, |a, b| a.wrapping_sub(b)),
        M::Psubw => lanes(x, y, 16, |a, b| a.wrapping_sub(b)),
        M::Psubd => lanes(x, y, 32, |a, b| a.wrapping_sub(b)),
        M::Psubq => x.wrapping_sub(y),
        M::Paddsb => lanes(x, y, 8, |a, b| sat_s(sx(a, 8) + sx(b, 8), 8)),
        M::Paddsw => lanes(x, y, 16, |a, b| sat_s(sx(a, 16) + sx(b, 16), 16)),
        M::Psubsb => lanes(x, y, 8, |a, b| sat_s(sx(a, 8) - sx(b, 8), 8)),
        M::Psubsw => lanes(x, y, 16, |a, b| sat_s(sx(a, 16) - sx(b, 16), 16)),
        M::Paddusb => lanes(x, y, 8, |a, b| sat_u(a as i64 + b as i64, 8)),
        M::Paddusw => lanes(x, y, 16, |a, b| sat_u(a as i64 + b as i64, 16)),
        M::Psubusb => lanes(x, y, 8, |a, b| sat_u(a as i64 - b as i64, 8)),
        M::Psubusw => lanes(x, y, 16, |a, b| sat_u(a as i64 - b as i64, 16)),
        M::Pmullw => lanes(x, y, 16, |a, b| (sx(a, 16) * sx(b, 16)) as u64),
        M::Pmulhw => lanes(x, y, 16, |a, b| ((sx(a, 16) * sx(b, 16)) >> 16) as u64),
        M::Pmulhuw => lanes(x, y, 16, |a, b| (a * b) >> 16),
        M::Pavgb => lanes(x, y, 8, |a, b| (a + b + 1) >> 1),
        M::Pavgw => lanes(x, y, 16, |a, b| (a + b + 1) >> 1),
        M::Pcmpeqb => lanes(x, y, 8, |a, b| if a == b { u64::MAX } else { 0 }),
        M::Pcmpeqw => lanes(x, y, 16, |a, b| if a == b { u64::MAX } else { 0 }),
        M::Pcmpeqd => lanes(x, y, 32, |a, b| if a == b { u64::MAX } else { 0 }),
        M::Pcmpgtb => lanes(x, y, 8, |a, b| if sx(a, 8) > sx(b, 8) { u64::MAX } else { 0 }),
        M::Pcmpgtw => lanes(x, y, 16, |a, b| if sx(a, 16) > sx(b, 16) { u64::MAX } else { 0 }),
        M::Pcmpgtd => lanes(x, y, 32, |a, b| if sx(a, 32) > sx(b, 32) { u64::MAX } else { 0 }),
        M::Pmaddwd => lanes(x, y, 32, |a, b| (sx(a & 0xffff, 16) * sx(b & 0xffff, 16) + sx(a >> 16, 16) * sx(b >> 16, 16)) as u64),
        M::Pmaddubsw => lanes(x, y, 16, |a, b| sat_s((a & 0xff) as i64 * sx(b & 0xff, 8) + (a >> 8) as i64 * sx(b >> 8, 8), 16)),
        M::Punpcklbw => unpack(x, y, 8, false),
        M::Punpcklwd => unpack(x, y, 16, false),
        M::Punpckldq => unpack(x, y, 32, false),
        M::Punpckhbw => unpack(x, y, 8, true),
        M::Punpckhwd => unpack(x, y, 16, true),
        M::Punpckhdq => unpack(x, y, 32, true),
        M::Packuswb | M::Packsswb => {
            let f = |v: u64| if m == M::Packuswb { sat_u(sx(v, 16), 8) } else { sat_s(sx(v, 16), 8) & 0xff };
            (0..4).fold(0, |a, k| a | f(x >> (16 * k) & 0xffff) << (8 * k) | f(y >> (16 * k) & 0xffff) << (8 * (k + 4)))
        }
        M::Packssdw => (0..2).fold(0, |a, k| a | (sat_s(sx(x >> (32 * k), 32), 16) & 0xffff) << (16 * k) | (sat_s(sx(y >> (32 * k), 32), 16) & 0xffff) << (16 * (k + 2))),
        M::Psllw => count(16).map_or(0, |c| lanes(x, 0, 16, |a, _| a << c)),
        M::Pslld => count(32).map_or(0, |c| lanes(x, 0, 32, |a, _| a << c)),
        M::Psllq => count(64).map_or(0, |c| x << c),
        M::Psrlw => count(16).map_or(0, |c| lanes(x, 0, 16, |a, _| a >> c)),
        M::Psrld => count(32).map_or(0, |c| lanes(x, 0, 32, |a, _| a >> c)),
        M::Psrlq => count(64).map_or(0, |c| x >> c),
        M::Psraw => lanes(x, 0, 16, |a, _| (sx(a, 16) >> (y.min(15))) as u64),
        M::Psrad => lanes(x, 0, 32, |a, _| (sx(a, 32) >> (y.min(31))) as u64),
        M::Pshufw => {
            let imm = i.immediate(2);
            (0..4).fold(0, |a, k| a | (y >> (16 * (imm >> (2 * k) & 3)) & 0xffff) << (16 * k))
        }
        _ => return Err(format!("mmx {m:?} not interpreted")),
    };
    set_mm(cpu, d, r);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lane_ops() {
        // punpcklbw: x0 y0 x1 y1 ... from the low four bytes.
        assert_eq!(unpack(0x0706_0504_0302_0100, 0x1716_1514_1312_1110, 8, false), 0x1303_1202_1101_1000);
        assert_eq!(unpack(0x0706_0504_0302_0100, 0x1716_1514_1312_1110, 16, true), 0x1716_0706_1514_0504);
        assert_eq!(unpack(0x0706_0504_0302_0100, 0x1716_1514_1312_1110, 32, false), 0x1312_1110_0302_0100);
        // paddsw saturates; paddw wraps.
        assert_eq!(lanes(0x7fff, 1, 16, |a, b| sat_s(sx(a, 16) + sx(b, 16), 16)), 0x7fff);
        assert_eq!(lanes(0xffff, 1, 16, |a, b| a.wrapping_add(b)), 0);
        // pmulhw: (-2 * 0x4000) >> 16 = -1 (0xffff).
        assert_eq!(lanes(0xfffe, 0x4000, 16, |a, b| ((sx(a, 16) * sx(b, 16)) >> 16) as u64), 0xffff);
        // psraw by 3 of -16 is -2.
        assert_eq!(lanes(0xfff0, 0, 16, |a, _| (sx(a, 16) >> 3) as u64), 0xfffe);
    }
}
