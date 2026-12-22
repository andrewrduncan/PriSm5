//! Optional approximation for terminal compute pacing loops. A late wave
//! executes the prefix (including its timestamps) and exits on the first
//! comparison. Emulate that path. Progress samples written while waiting
//! are observable, so this must be explicitly requested.

use crate::{Enc, Ext, Inst, OP_VGPR0};

/// DS_CLOCK_SPIN=0 opts in. By default the guest clock loop runs in full.
pub fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS_CLOCK_SPIN").as_deref() == Ok("0"))
}

/// Return a straight-line translation input, preserving all prefix PCs and
/// instruction indices for the original resource plan. Leaving unreachable
/// stores after an unconditional branch can lose their resource bindings.
pub fn elide(code: &[Inst]) -> Option<Vec<Inst>> {
    let [before_back @ .., back, end] = code else { return None };
    if end.name()? != "s_endpgm" || back.name()? != "s_branch" {
        return None;
    }
    let head = back.branch_target()?;
    let h = before_back.binary_search_by_key(&head, |i| i.pc).ok()?;
    let (prefix, tail) = before_back.split_at(h);
    let [cmp, exit, read, body @ ..] = tail else { return None };
    if cmp.enc != Enc::Vopc || cmp.ext != Ext::None || cmp.name()? != "v_cmp_lt_u64"
        || exit.name()? != "s_cbranch_vccz" || exit.branch_target()? != end.pc
        || read.name()? != "s_memrealtime" || read.sdst() != cmp.src(0)
        || read.sdst() >= 105 || cmp.src(1) == OP_VGPR0 + 255
    {
        return None;
    }
    let clock = read.sdst();
    let deadline = cmp.src(1) - OP_VGPR0;
    check_entry(prefix, clock)?;
    check_samples(prefix, body, clock, deadline)?;
    let mut result = prefix.to_vec();
    result.push(Inst { pc: head, ..*end });
    Some(result)
}

fn check_entry(prefix: &[Inst], clock: u16) -> Option<()> {
    // Require an entry clock read and straight-line setup. The pair must
    // still hold the timestamp on the first comparison.
    let mut sampled = false;
    for i in prefix {
        let name = i.name()?;
        match i.enc {
            Enc::Sopp if matches!(name, "s_waitcnt" | "s_nop" | "s_inst_prefetch" | "s_waitcnt_depctr") => {}
            Enc::Smem if name == "s_memrealtime" && i.sdst() == clock => sampled = true,
            Enc::Smem | Enc::Sop1 | Enc::Sop2 => {
                if name.contains("pc") { return None; }
                let width = if i.enc == Enc::Smem {
                    match name {
                        "s_load_dword" | "s_buffer_load_dword" => 1,
                        "s_load_dwordx2" | "s_buffer_load_dwordx2" => 2,
                        "s_load_dwordx4" | "s_buffer_load_dwordx4" => 4,
                        "s_load_dwordx8" | "s_buffer_load_dwordx8" => 8,
                        "s_load_dwordx16" | "s_buffer_load_dwordx16" => 16,
                        _ => return None,
                    }
                } else { 2 };
                if sampled && i.sdst() <= clock + 1 && i.sdst() + width > clock { return None; }
            }
            Enc::Sopc | Enc::Vop1 | Enc::Vop2 | Enc::Mubuf => {}
            Enc::Vopc if i.sdwa_sdst().is_none() => {}
            Enc::Vop3 => {
                let dest = if name.starts_with("v_cmp") { i.vdst() } else { i.vop3_sdst() };
                if dest <= clock + 1 && dest + 1 >= clock { return None; }
            }
            _ => return None,
        }
    }
    sampled.then_some(())
}

fn check_samples(prefix: &[Inst], body: &[Inst], clock: u16, deadline: u16) -> Option<()> {
    // Permit a heartbeat (a scalar iteration count and the two clock
    // halves) to the same buffer as the entry samples. No polling loads,
    // atomics, arbitrary data stores or changes to the deadline.
    let mut sources = [None; 256];
    let mut counter = None;
    let mut stores = Vec::new();
    let mut buffer = None;
    for i in body {
        match i.name()? {
            "s_waitcnt" | "s_nop" | "s_waitcnt_depctr" => {}
            "v_mov_b32" | "v_and_b32" => {
                let d = i.vdst();
                if d == deadline || d == deadline + 1 { return None; }
                sources[d as usize] = (i.enc == Enc::Vop1 && i.name() == Some("v_mov_b32") && i.ext == Ext::None).then_some(i.src(0));
            }
            "s_add_i32" if i.sdst() < 106 && i.ssrc0() == i.sdst() && i.ssrc1() == 129
                && !(clock..=clock + 1).contains(&i.sdst()) && counter.is_none() => counter = Some(i.sdst()),
            "buffer_store_dword" if i.enc == Enc::Mubuf && !i.glc() && stores.len() < 3 => {
                if !i.buf_idxen() || i.buf_offen() || i.buf_soffset() != 128 || i.buf_offset() != 0
                    || *buffer.get_or_insert(i.buf_srsrc()) != i.buf_srsrc()
                    || !prefix.iter().any(|p| p.name() == Some("buffer_store_dword") && p.buf_srsrc() == i.buf_srsrc())
                {
                    return None;
                }
                stores.push(sources[i.vdst() as usize]?);
            }
            _ => return None,
        }
    }
    if !stores.is_empty() && !(stores.len() == 3 && stores.contains(&clock) && stores.contains(&(clock + 1)) && stores.contains(&counter?)) {
        return None;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn captured_wait_keeps_the_entry_stores() {
        let Some(words) = crate::title_words("clock_wait") else { return };
        let code = crate::decode_program(&words).unwrap();
        let short = elide(&code).unwrap();
        assert_eq!(short.iter().filter(|i| i.name() == Some("buffer_store_dword")).count(), 7);
        assert_eq!(short.iter().filter(|i| i.name() == Some("s_memrealtime")).count(), 1);
        check_translation(&code, &short, 8);
    }

    #[test]
    fn heartbeat_requires_clock_and_counter_samples() {
        // Store an entry sample, then output iteration and both clock halves.
        let mut words = [
            0xf4940200, 0xfa000000, 0x7e080208, 0xe0702000, 0x80000405,
            0x7dc20008, 0xbf86000e, 0xf4940200, 0xfa000000, 0x7e06020e,
            0xbf8cc07f, 0x7e080208, 0x7e0c0209, 0xe0702000, 0x80000302,
            0x810e810e, 0xe0702000, 0x80000405, 0xe0702000, 0x80000607,
            0xbf82fff0, 0xbf810000,
        ];
        let code = crate::decode_program(&words).unwrap();
        let short = elide(&code).unwrap();
        assert_eq!(short[2].name(), Some("buffer_store_dword"));
        assert_eq!(short[3].name(), Some("s_endpgm"));
        // The translator uses the original resource plan. A rewrite before
        // analysis used to leave unreachable stores without bindings.
        check_translation(&code, &short, 4);
        words[19] = 0x80010607; // unrelated buffer
        assert!(elide(&crate::decode_program(&words).unwrap()).is_none());
        words[19] = 0x80000a07; // unrelated data
        assert!(elide(&crate::decode_program(&words).unwrap()).is_none());
    }

    fn check_translation(code: &[Inst], short: &[Inst], user: u16) {
        use crate::translate::{self, ResSpec, Spec};
        let plan = crate::analysis::analyze(code, user, 0);
        let mut spec = Spec::compute([1, 1, 1]);
        spec.user_sgprs = user;
        spec.resources = vec![ResSpec::Buffer { format: 0, dst_sel: 0 }; plan.resources.len()];
        let out = translate::translate(short, &plan, &spec).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        translate::tests::spirv_val(&out.spirv).unwrap();
    }

    #[test]
    fn counted_timestamp_output_is_work() {
        // while s14 < s15: store the current timestamp at index s14, increment s14.
        let words = [
            0xbf0a0f0e, 0xbf840009, 0xf4940200, 0xfa000000, 0xbf8cc07f,
            0x7e04020e, 0x7e080208, 0xe0702000, 0x80000402, 0x810e810e,
            0xbf82fff5, 0xbf810000,
        ];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[0].name(), Some("s_cmp_lt_u32"));
        assert_eq!(code[1].branch_target(), Some(code.last().unwrap().pc));
        assert_eq!(code[code.len() - 2].branch_target(), Some(0));
        assert!(elide(&code).is_none());
    }

    #[test]
    fn terminal_wait_only() {
        // Entry clock, unsigned clock < deadline, exit on VCCZ, refresh, wait, back.
        let words = [0xf4940200, 0xfa000000, 0x7dc20008, 0xbf860004, 0xf4940200, 0xfa000000, 0xbf8cc07f, 0xbf82fffa, 0xbf810000];
        let decode = |w: &[u32]| crate::decode_program(w).unwrap();
        let code = decode(&words);
        let short = elide(&code).unwrap();
        assert_eq!(short.len(), 2);
        assert_eq!(short[0].w0, words[0]);
        assert_eq!(short[1].pc, 8);
        assert_eq!(short[1].name(), Some("s_endpgm"));
        for (index, word) in [(0, 0xf4940300), (2, 0x7dc2000a), (3, 0xbf870004), (4, 0xf4940300), (6, 0x7e000208), (6, 0xbf8a0000)] {
            let mut other = words;
            other[index] = word;
            assert!(elide(&decode(&other)).is_none(), "{index}");
        }
        let mut after = words.to_vec();
        after.insert(8, 0x7e080208); // use the final timestamp after the exit
        assert!(elide(&decode(&after)).is_none());
        let mut load = words.to_vec();
        load.splice(6..7, [0xe0302000, 0x80000300]);
        load[3] += 1;
        load[8] -= 1;
        assert!(elide(&decode(&load)).is_none());
    }
}
