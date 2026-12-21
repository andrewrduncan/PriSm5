//! Structured address-order control flow, using the same loop range rule as RDNA's
//! SPIR-V translator. Shared-wave execution keeps every thread at collective sites.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

fn ranges(program: &[Inst], starts: &BTreeSet<u32>) -> Option<BTreeMap<u32, u32>> {
    if rdna::pcflow::PcFlow::of(program).is_some() {
        return None;
    }
    let mut loops = BTreeMap::<u32, u32>::new();
    for i in program {
        if let Some(target) = i.branch_target().filter(|&t| t <= i.pc) {
            let end = starts.range(i.pc + 1..).next().copied().unwrap_or(u32::MAX);
            loops
                .entry(target)
                .and_modify(|e| *e = (*e).max(end))
                .or_insert(end);
        }
    }
    for (&h, &e) in &loops {
        if loops.range(h + 1..e).any(|(_, &inner_end)| inner_end > e) {
            return None;
        }
        for i in program {
            if let Some(t) = i.branch_target() {
                if t > h && t < e && !(h..e).contains(&i.pc) {
                    return None;
                }
            }
        }
    }
    Some(loops)
}

// A consecutive group of ordinary VALU instructions cannot alter EXEC or
// scalar state. Their inputs and outputs are lane-local, so the same stable
// EXEC predicate can guard the whole group rather than each instruction.
const ACTIVE: &str = "enabled && ((s[126+lane/32]>>(lane%32))&1u)";
fn lane_local_body(i: &Inst, body: &str) -> Option<String> {
    if !matches!(i.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p)
        || matches!(i.ext, Ext::Dpp16(_) | Ext::Dpp8(..))
        || body.contains("ballot(")
        || body.contains("lane_mask(")
        || body.contains("wave_read(")
        || body.contains("simd_shuffle(")
        || body.contains("quad_shuffle(")
        || body.contains("threadgroup_barrier(")
    {
        return None;
    }
    let name = i.base_name()?;
    if name.starts_with("v_cmp")
        || name.contains("readlane")
        || name.contains("readfirstlane")
        || name.contains("writelane")
    {
        return None;
    }
    let body = body
        .strip_prefix("if(enabled) { ")
        .and_then(|b| b.strip_suffix(" }"))
        .unwrap_or(body);
    let guard = format!("if( ({ACTIVE}))");
    let packed_guard = format!("if({ACTIVE})");
    if body.contains(&guard) || body.contains(&packed_guard) {
        Some(body.replace(&guard, "").replace(&packed_guard, ""))
    } else {
        None
    }
}

/// Returns false for overlapping loops or computed PC transfers.
pub(super) fn structured(
    source: &mut String,
    program: &[Inst],
    bodies: &[String],
    shared: Option<(&str, &str)>,
) -> bool {
    let mut starts = BTreeSet::from([0]);
    for (k, i) in program.iter().enumerate() {
        if let Some(t) = i.branch_target() {
            starts.insert(t);
        }
        if i.branch_target().is_some() || i.is_endpgm() {
            if let Some(next) = program.get(k + 1) {
                starts.insert(next.pc);
            }
        }
    }
    let Some(loops) = ranges(program, &starts) else {
        return false;
    };
    source.push_str("uint pc=0;\n");
    let mut open = Vec::new();
    let mut block = false;
    let mut predicated = false;
    let close_loop = |source: &mut String, header: u32| {
        if let Some((wave, count)) = shared {
            writeln!(source, "if(lane==0) wave_pcs[tid/{wave}]=pc; threadgroup_barrier(mem_flags::mem_threadgroup); bool again=false; for(uint j=0;j<{count};j++) again=again||wave_pcs[j]=={header}u; threadgroup_barrier(mem_flags::mem_threadgroup); if(!again) break; }}").unwrap();
        } else {
            writeln!(source, "}} while(pc=={header}u);").unwrap();
        }
    };
    for (k, (i, body)) in program.iter().zip(bodies).enumerate() {
        if starts.contains(&i.pc) {
            if predicated {
                source.push_str("}\n");
                predicated = false;
            }
            if block {
                source.push_str("}\n");
            }
            while open.last().is_some_and(|&(_, end)| end <= i.pc) {
                close_loop(source, open.pop().unwrap().0);
            }
            if let Some(&end) = loops.get(&i.pc) {
                source.push_str(if shared.is_some() {
                    "#pragma clang loop unroll(disable)\nwhile(true) {\n"
                } else {
                    "#pragma clang loop unroll(disable)\ndo {\n"
                });
                open.push((i.pc, end));
            }
            if shared.is_some() {
                writeln!(source, "{{ bool enabled=pc=={}u;", i.pc).unwrap();
            } else {
                writeln!(source, "if(pc=={}u) {{", i.pc).unwrap();
            }
            block = true;
        }
        let next = i.pc + 4 * i.len as u32;
        let ends_block = program.get(k + 1).is_none_or(|n| starts.contains(&n.pc));
        if let Some(body) = lane_local_body(i, body) {
            if !predicated {
                writeln!(source, "if({ACTIVE}) {{").unwrap();
                predicated = true;
            }
            writeln!(source, "{{ {body} }}").unwrap();
            if ends_block {
                source.push_str("}\n");
                predicated = false;
                writeln!(source, "if(enabled) pc={next}u;").unwrap();
            }
        } else {
            if predicated {
                source.push_str("}\n");
                predicated = false;
            }
            if ends_block {
                writeln!(source, "{{ if(enabled) pc={next}u; {body} }}").unwrap();
            } else {
                writeln!(source, "{{ {body} }}").unwrap();
            }
        }
    }
    if predicated {
        source.push_str("}\n");
    }
    if block {
        source.push_str("}\n");
    }
    while let Some((header, _)) = open.pop() {
        close_loop(source, header);
    }
    true
}
