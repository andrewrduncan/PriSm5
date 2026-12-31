//! Prove narrowly bounded FLAT stores cannot invalidate guest-memory copies or resident slots.
use rdna::{Enc, Ext, Inst};
use std::collections::BTreeSet;

/// Whether `i` may write this scalar word (`rdna::translate::may_write_sgpr_word`, kept here so that
/// the translator, whose source every stored translation is keyed by, stays as it is).
fn may_write_sgpr_word(i: &Inst, r: u16) -> bool {
    if matches!(i.enc, Enc::Vopc | Enc::Vop3) && i.base_name().is_some_and(|n| n.starts_with("v_cmpx")) {
        return (rdna::OP_EXEC_LO..rdna::OP_EXEC_LO + 2).contains(&r);
    }
    scalar_write(i, r)
}

fn scalar_write(i: &Inst, r: u16) -> bool {
    let hits = |d: u16, n: u16| d <= r && r < d + n;
    let name = i.base_name().unwrap_or("");
    let wide = |n: &str| if n.ends_with("_b64") || n.ends_with("_u64") || n.ends_with("_i64") || n == "s_bitreplicate_b64_b32" { 2 } else { 1 };
    match i.enc {
        Enc::Sop1 if matches!(name, "s_setpc_b64" | "s_rfe_b64") => false,
        Enc::Sop1 if name.starts_with("s_movreld") => true,
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk => hits(i.sdst(), wide(name)) || (name.contains("saveexec") || name.contains("wrexec")) && r >= rdna::OP_EXEC_LO,
        Enc::Smem => {
            let n = if matches!(name, "s_memtime" | "s_memrealtime" | "s_get_waveid_in_workgroup") { 2 } else { [("x16", 16), ("x8", 8), ("x4", 4), ("x2", 2)].iter().find(|(s, _)| name.ends_with(s)).map_or(1, |x| x.1) };
            (name.starts_with("s_load") || name.starts_with("s_buffer_load") || name.starts_with("s_mem") || name == "s_get_waveid_in_workgroup") && hits(i.sdst(), n)
        }
        Enc::Sopc | Enc::Sopp => false,
        Enc::Vopc => hits(i.sdwa_sdst().unwrap_or(rdna::OP_VCC_LO), 2),
        Enc::Vop2 => name.contains("_co_") && hits(rdna::OP_VCC_LO, 2),
        Enc::Vop1 => name.starts_with("v_readfirstlane") && hits(i.vdst(), 1),
        Enc::Vop3 => {
            let kind = rdna::vop3_kind(i.op);
            (kind == rdna::Vop3Kind::FromVopc && hits(i.vdst(), 2))
                || (i.is_vop3b() && hits(i.vop3_sdst(), 2))
                || (matches!(name, "v_readlane_b32" | "v_readfirstlane_b32") && hits(i.vdst(), 1))
        }
        Enc::Vop3p | Enc::Ds | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat | Enc::Global | Enc::Scratch | Enc::Exp | Enc::Vintrp => false,
    }
}

/// Narrowly recognize FLAT stores whose upper address word cannot reach guest memory.
/// Unknown control transfers, bounds, clobbers and instruction modifiers retain the ban.
pub fn bounded_stores(code: &[Inst]) -> BTreeSet<u32> {
    let none = BTreeSet::new();
    if code.is_empty()
        || code.iter().any(|i| {
            i.name().is_none()
                || rdna::pcflow::is_pc_op(i)
                || i.name().is_some_and(|n| {
                    n.contains("fork") || n == "s_cbranch_join" || n == "s_rfe_b64"
                })
        })
        || code
            .windows(2)
            .any(|p| p[0].pc.checked_add(4 * u32::from(p[0].len)) != Some(p[1].pc))
    {
        return none;
    }
    let index = |pc| code.binary_search_by_key(&pc, |i| i.pc).ok();
    let mut pred = vec![Vec::new(); code.len()];
    let mut next = vec![Vec::new(); code.len()];
    for (k, i) in code.iter().enumerate() {
        if let Some(pc) = i.branch_target() {
            let Some(t) = index(pc) else { return none };
            next[k].push(t);
        }
        if !i.is_endpgm() && i.name() != Some("s_branch") && k + 1 < code.len() {
            next[k].push(k + 1);
        }
        for &t in &next[k] {
            pred[t].push(k);
        }
    }
    let mut reachable = vec![false; code.len()];
    let mut todo = vec![0];
    while let Some(k) = todo.pop() {
        if !reachable[k] {
            reachable[k] = true;
            todo.extend_from_slice(&next[k]);
        }
    }
    let shared_bound = |at: usize, reg| {
        // Entry has an implicit predecessor with unknown registers, even with a backedge.
        if at == 0 {
            return false;
        }
        let mut todo = pred[at].clone();
        let mut seen = vec![false; code.len()];
        let mut defined = false;
        while let Some(k) = todo.pop() {
            if seen[k] || !reachable[k] {
                continue;
            }
            seen[k] = true;
            let i = &code[k];
            if may_write_sgpr_word(i, reg) {
                // Reverse the bits of inline integer 1: the shared aperture's high word.
                if i.enc != Enc::Sop1
                    || i.name() != Some("s_brev_b32")
                    || i.sdst() != reg
                    || i.ssrc0() != 129
                    || i.ext != Ext::None
                {
                    return false;
                }
                defined = true;
            } else {
                if k == 0 || pred[k].is_empty() {
                    return false;
                }
                todo.extend_from_slice(&pred[k]);
            }
        }
        defined
    };
    let mut safe = BTreeSet::new();
    for k in 2..code.len() {
        let (med, low, store) = (&code[k - 2], &code[k - 1], &code[k]);
        if !reachable[k]
            || store.enc != Enc::Flat
            || store.name() != Some("flat_store_dword")
            || store.flat_offset() != 0
            || pred[k] != [k - 1]
            || pred[k - 1] != [k - 2]
        {
            continue;
        }
        let high = store.flat_addr() + 1;
        if med.enc != Enc::Vop3
            || med.name() != Some("v_med3_u32")
            || med.ext != Ext::None
            || med.vdst() != high
            || med.vop3_abs() != 0
            || med.vop3_neg() != 0
            || med.vop3_clamp()
            || med.vop3_omod() != 0
            || med.vop3_opsel() != 0
            || med.src(0) >= rdna::OP_VCC_LO
            || med.src(1) != rdna::OP_LITERAL
            || med.src(2) < rdna::OP_VGPR0
            || med.lit != Some(rdna::translate::PRIVATE_BASE)
            || low.enc != Enc::Vop3p
            || low.name() != Some("v_pk_add_i16")
            || low.vdst() == high
            || low.ext != Ext::None
        {
            continue;
        }
        // The one intervening packed ALU writes a different dword and preserves EXEC.
        // Both vector instructions and the store therefore run in the same active lanes.
        if shared_bound(k - 2, med.src(0)) {
            const {
                assert!((rdna::translate::PRIVATE_BASE as u64) << 32 > rdna::translate::PT_SPACE);
                assert!((1u32.reverse_bits() as u64) << 32 > rdna::translate::PT_SPACE);
            };
            safe.insert(store.pc);
        }
    }
    safe
}

#[cfg(test)]
fn example() -> Vec<Inst> {
    // Reverse inline 1 into s84; clamp address high v8 between the two apertures;
    // packed arithmetic writes v13, then store v[7:8]. No game-specific code.
    rdna::decode_words(&[
        0xbe80_0000 | (84 << 16) | (11 << 8) | 129,
        3579379720,
        70647380,
        1879048192,
        3422699533,
        402791167,
        262272,
        3698327552,
        8193031,
        0xbf81_0000,
    ])
    .unwrap()
}

#[test]
fn upper_address_proof_is_fail_closed() {
    let original = example();
    assert_eq!(original[0].name(), Some("s_brev_b32"));
    assert_eq!(bounded_stores(&original), BTreeSet::from([original[3].pc]));
    for change in 0..7 {
        let mut code = original.clone();
        match change {
            0 => code[0].w0 ^= 3, // reverse inline 2: not the proven upper bound
            1 => code[1].lit = Some(0),
            2 => code[2].w0 = (code[2].w0 & !255) | code[1].vdst() as u32,
            3 => code[1].w0 ^= 1,
            4 => code[3].w0 |= 1,
            5 => code[1].w1 |= 1 << 29,
            _ => code[0] = rdna::decode(&[0xbf82_0006], 0).unwrap(), // bypass the proof
        }
        assert!(bounded_stores(&code).is_empty(), "negative case {change}");
    }
}

#[test]
fn unknown_and_global_stores_keep_the_ban() {
    let code = rdna::decode_words(&[0xdc70_8000, 0x007d_0200, 0xbf81_0000]).unwrap();
    assert!(bounded_stores(&code).is_empty());
    let code = rdna::decode_words(&[0xdc70_0000, 0x007d_0200, 0xbf81_0000]).unwrap();
    assert!(bounded_stores(&code).is_empty());
    let mut code = example();
    code[0].w0 = (code[0].w0 & !255) | 0; // user value, not a constant
    assert!(bounded_stores(&code).is_empty());
}

#[test]
fn every_reaching_scalar_definition_must_prove_the_bound() {
    let brev = 0xbe80_0000 | (84 << 16) | (11 << 8) | 129;
    let body = [
        3579379720,
        70647380,
        1879048192,
        3422699533,
        402791167,
        262272,
        3698327552,
        8193031,
        0xbf81_0000,
    ];
    let mut words = vec![0xbf84_0002, brev, 0xbf82_0001, brev];
    words.extend(body);
    let code = rdna::decode_words(&words).unwrap();
    assert_eq!(
        bounded_stores(&code).len(),
        1,
        "both incoming paths prove the same bound"
    );
    words[3] = (brev & !255) | 0;
    assert!(
        bounded_stores(&rdna::decode_words(&words).unwrap()).is_empty(),
        "one unknown incoming path"
    );

    let mut words = vec![brev];
    words.extend(&body[..8]);
    words.extend([
        0xbe80_0000 | (84 << 16) | (3 << 8),
        0xbf82_fff6,
        0xbf81_0000,
    ]);
    assert!(
        bounded_stores(&rdna::decode_words(&words).unwrap()).is_empty(),
        "a backedge clobbers the next iteration's scalar bound"
    );
}

#[test]
fn entry_path_must_define_the_scalar_bound() {
    // First entry reaches the store before the loop backedge defines s84.
    // A later iteration's known bound cannot prove the initial iteration safe.
    let words = [
        3579379720, 70647380, 1879048192,
        3422699533, 402791167, 262272,
        3698327552, 8193031,
        0xbed4_0b81, // s_brev_b32 s84, 1
        0xbf82_fff6, // branch back to the first med3
    ];
    let code = rdna::decode_words(&words).unwrap();
    assert_eq!(code.last().unwrap().branch_target(), Some(0));
    assert!(bounded_stores(&code).is_empty(), "entry path has no proven scalar bound");
}

/// External decoded recordings stay outside the repository. Verify the decoder roundtrip too.
#[test]
#[ignore]
fn captured_address_bounds() {
    let dir =
        std::path::PathBuf::from(std::env::var_os("DS_NON_GUEST_CORPUS").expect("external corpus"));
    let mut count = 0;
    for item in std::fs::read_dir(&dir).unwrap() {
        let path = item.unwrap().path();
        if path.extension().is_none_or(|e| e != "bin") {
            continue;
        }
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(bytes.len() % 4, 0);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let code = rdna::decode_words(&words).unwrap();
        let decoded: String = code
            .iter()
            .map(|i| format!("{:#06x} {:<28} {:?}\n", i.pc, i.name().unwrap_or("?"), i))
            .collect();
        assert_eq!(
            decoded,
            std::fs::read_to_string(path.with_extension("txt")).unwrap(),
            "decoder roundtrip {path:?}"
        );
        let stores: BTreeSet<_> = code
            .iter()
            .filter(|i| i.enc == Enc::Flat && i.name() == Some("flat_store_dword"))
            .map(|i| i.pc)
            .collect();
        assert!(!stores.is_empty());
        assert_eq!(bounded_stores(&code), stores, "{path:?}");
        count += stores.len();
        println!(
            "BOUNDED_STORES {} {}",
            path.file_name().unwrap().to_string_lossy(),
            stores.len()
        );
    }
    assert!(count > 0);
    println!("BOUNDED_TOTAL {count}; external decoder and address-bound corpus");
}
