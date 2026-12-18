//! Programs that wait on the GPU for a time (ceiling branch trick, `DS_CLOCK_SPIN`).
//!
//! Marvel's Wolverine's compute program 0x11d0288100 (one dispatch a frame, on the graphics
//! queue) reads `s_memrealtime`, works out a deadline from a time in a buffer, and then loops
//! `s_memrealtime; v_cmp_lt_u64; s_cbranch_vccz out; (stores); s_branch back` until the clock
//! passes it. On the rig it held the card ~9 ms a frame (half of its busy time in gameplay):
//! the title paces its GPU work ahead of a time the CPU chose, which only makes sense while the
//! GPU keeps up with the console's frame. We are far behind it, so waiting gains nothing.
//!
//! [`elide`] turns the loop's exit test into an unconditional jump out: the program then runs
//! as on a console whose GPU reached the wait after the deadline (the loop body never runs; the
//! stores before the loop, among them the entry time, are made as before). Only loops whose
//! body reads the clock and does nothing but scalar/vector arithmetic, waits and buffer stores
//! qualify (no loads, atomics, LDS or other branches), so nothing a loop computes is lost.
use crate::{Enc, Inst};

/// Rewrites every pure clock-wait loop of `insts` (see the module comment); returns how many.
pub fn elide(insts: &mut [Inst]) -> usize {
    let mut n = 0;
    for b in 0..insts.len() {
        let back = &insts[b];
        if back.enc != Enc::Sopp || back.name() != Some("s_branch") {
            continue;
        }
        let Some(head) = back.branch_target() else { continue };
        if head >= back.pc {
            continue;
        }
        let Some(h) = insts.iter().position(|i| i.pc == head) else { continue };
        let end = back.pc + 4;
        let body = &insts[h..b];
        if !body.iter().any(|i| i.enc == Enc::Smem && i.name() == Some("s_memrealtime")) {
            continue;
        }
        // The loop's one exit: a conditional branch past the back edge; every other
        // instruction is arithmetic, a wait or a store.
        let mut exit = None;
        let mut pure = true;
        for (k, i) in body.iter().enumerate() {
            let name = i.name().unwrap_or("");
            match i.enc {
                Enc::Sopp if name.starts_with("s_cbranch_") => match i.branch_target() {
                    Some(t) if t >= end && exit.is_none() => exit = Some(h + k),
                    _ => pure = false,
                },
                Enc::Sopp => pure &= matches!(name, "s_waitcnt" | "s_nop" | "s_inst_prefetch" | "s_waitcnt_depctr"),
                Enc::Smem => pure &= name == "s_memrealtime",
                Enc::Mubuf | Enc::Mtbuf | Enc::Global | Enc::Flat => pure &= name.contains("store") && !name.contains("atomic"),
                Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Sopk | Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => {}
                _ => pure = false,
            }
        }
        if let (true, Some(x)) = (pure, exit) {
            let i = &mut insts[x];
            i.op = 2;
            i.w0 = (i.w0 & !(0x7F << 16)) | (2 << 16);
            n += 1;
        }
    }
    n
}

/// Whether `DS_CLOCK_SPIN` leaves clock waits in (`=1`); default on this branch: elided.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_CLOCK_SPIN").ok().as_deref() != Some("1"))
}

#[cfg(test)]
mod tests {
    use super::*;

    // s_memrealtime s[8:9]; head: v_cmp_lt_u64 vcc, s[8:9], v[0:1]; s_cbranch_vccz out;
    // s_memrealtime s[8:9]; s_waitcnt; s_branch head; out: s_endpgm
    fn program() -> Vec<u32> {
        vec![0xf4940200, 0xfa000000, 0x7dc20008, 0xbf860004, 0xf4940200, 0xfa000000, 0xbf8cc07f, 0xbf82fffa, 0xbf810000]
    }

    #[test]
    fn a_clock_wait_loop_exits_at_once() {
        let mut insts = crate::decode_program(&program()).unwrap();
        assert_eq!(insts[2].name(), Some("s_cbranch_vccz"));
        let out = insts[2].branch_target();
        assert_eq!(elide(&mut insts), 1);
        assert_eq!(insts[2].name(), Some("s_branch"));
        assert_eq!(insts[2].branch_target(), out);
        assert_eq!(insts.last().unwrap().pc, out.unwrap());
    }

    #[test]
    fn a_loop_that_loads_is_kept() {
        // as above, with buffer_load_dword v3, v0, s[0:3], 0 idxen after the inner clock read
        let w = vec![0xf4940200, 0xfa000000, 0x7dc20008, 0xbf860007, 0xf4940200, 0xfa000000, 0xe0302000, 0x80000300, 0xbf8cc07f, 0xbf82fff7, 0xbf810000];
        let mut insts = crate::decode_program(&w).unwrap();
        assert_eq!(elide(&mut insts), 0);
    }
}
