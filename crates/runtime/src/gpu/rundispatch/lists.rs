//! Returned atomic slots across workgroups. Expected values use atomic-add's
//! pre-operation return rule (RDNA2 ISA §12.14), without assuming lane order.
use super::{words, Dispatch, RSRC1_TITLE};
use rdna::asm::{Asm, Src::*};

pub(super) fn run() -> Vec<(String, Result<(), String>)> {
    let mut results = Vec::new();
    for wave64 in [false, true] {
        for global in [false, true] {
            for masked in [false, true] {
                for partial in [false, true] {
                    let lanes = if wave64 { 64 } else { 32 };
                    let local = 3 * lanes;
                    let name = format!("parallel append: {} return, wave{lanes}, nested EXEC {masked}, partial group {partial}", if global { "global" } else { "buffer" });
                    results.push((name, one(wave64, global, masked, partial, local)));
                }
            }
        }
    }
    results
}

fn one(wave64: bool, global: bool, masked: bool, partial: bool, local: u32) -> Result<(), String> {
    const OUT: u64 = rdna::conformance::OUTPUT_BASE;
    let groups = [7, 3, 2];
    let capacity = local * groups.into_iter().product::<u32>();
    let mut a = Asm::new();
    if masked {
        a.vop2("v_and_b32", 4, I(3), 0);
        a.vopc("v_cmp_lg_u32", I(1), 4);
        a.sop1(
            if wave64 {
                "s_and_saveexec_b64"
            } else {
                "s_and_saveexec_b32"
            },
            12,
            S(rdna::OP_VCC_LO),
        );
        a.vop2("v_and_b32", 4, I(7), 0);
        a.vopc("v_cmp_gt_u32", I(5), 4); // 5 > (local id & 7)
        a.sop1(
            if wave64 {
                "s_and_saveexec_b64"
            } else {
                "s_and_saveexec_b32"
            },
            14,
            S(rdna::OP_VCC_LO),
        );
    }
    a.vop1("v_mov_b32", 3, I(0));
    a.vop1("v_mov_b32", 6, I(1));
    if global {
        let mut atom = Asm::new();
        atom.global("global_atomic_add", 7, 3, 6, Some(4), 0);
        let mut code = atom.words();
        code[0] |= 1 << 16; // GLOBAL GLC: return the old counter in v7.
        a.raw(&code);
    } else {
        a.vop1("v_mov_b32", 7, I(1));
        a.mubuf("buffer_atomic_add", 7, 3, 4, I(0), 0, true, false);
        a.glc(); // v7 receives the pre-operation counter.
    }
    a.sopp("s_waitcnt", 0);
    a.vop2("v_lshlrev_b32", 5, I(2), 7);
    a.vop2("v_add_u32", 5, I(4), 5);
    // Count claims at each returned slot. Duplicates become 2, holes stay 0.
    a.mubuf("buffer_atomic_add", 6, 5, 4, I(0), 0, true, false);
    a.end();
    let mut user = rdna::conformance::raw_buffer(OUT, (capacity + 1) * 4).to_vec();
    user.extend(rdna::conformance::raw_buffer(OUT, (capacity + 1) * 4));
    let d = Dispatch {
        wave64,
        rsrc1: RSRC1_TITLE,
        // Eight user SGPRs and all three group ids; 1D local ids in v0.
        rsrc2: 8 << 1 | 7 << 7,
        threads: [local, 1, 1],
        groups,
        sized: partial.then_some([local * groups[0] - 13, groups[1], groups[2]]),
        lds: 0,
        code_orig: 0,
        code: a.words(),
        user,
        buffers: vec![(OUT, vec![0; (capacity as usize + 1) * 4])],
        computes_addresses: global,
        from: None,
    };
    let output = d.run()?;
    let got = words(&output[0]);
    let mut count = 0usize;
    for _z in 0..groups[2] {
        for _y in 0..groups[1] {
            for x in 0..groups[0] {
                for t in 0..local {
                    let live = !partial || x + 1 < groups[0] || t < local - 13;
                    if live && (!masked || ((t & 3) != 1 && (t & 7) < 5)) {
                        count += 1;
                    }
                }
            }
        }
    }
    if got[0] != count as u32 {
        return Err(format!("counter {}, expected {count}", got[0]));
    }
    for (i, &value) in got[1..].iter().enumerate() {
        let expected = u32::from(i < count);
        if value != expected {
            return Err(format!(
                "slot {i} has {value} claims, expected {expected} (counter {count})"
            ));
        }
    }
    Ok(())
}
