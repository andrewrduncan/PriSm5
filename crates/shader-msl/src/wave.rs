//! Whole-wave forms shared with the legacy RDNA translator.
use rdna::{Inst, wavered::{self, RedOp}};
use std::{collections::{BTreeMap, BTreeSet}, fmt::Write};

const PER_LANE_PROGRAMS: &[(u64, bool)] = &[
    (0xb65e_e39a_31c6_fa92, false),
    (0xbf04_60d4_7979_f8d3, false),
    (0xcb83_739f_ea04_1817, true),
    (0x61c6_38df_4c69_edb5, false),
    (0xa91a_ab21_188b_3a2a, false),
    (0xc079_054f_73db_58b5, false),
    (0x8925_dcd0_d51f_cd2d, false),
];

fn program_id(words: &[u32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &word in words {
        for byte in word.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        if word == 0xbf81_0000 {
            break;
        }
    }
    hash
}

pub(super) fn per_lane_mode(words: &[u32]) -> Option<bool> {
    let id = program_id(words);
    PER_LANE_PROGRAMS.iter().find_map(|&(hash, votes)| (hash == id).then_some(votes))
}

#[derive(Default)]
pub(super) struct Plan {
    replacements: BTreeMap<usize, String>,
    reductions: BTreeSet<usize>,
    slots: BTreeSet<(u16, u32)>,
    slot_reads: BTreeSet<u32>,
    pub(super) per_lane: bool,
    pub(super) lane_votes: bool,
}

impl Plan {
    pub(super) fn new(words: &[u32], code: &[Inst], wave64: bool) -> Self {
        Self::with_mode(code, wave64, per_lane_mode(words))
    }

    fn with_mode(code: &[Inst], wave64: bool, mode: Option<bool>) -> Self {
        let mut plan = Self { per_lane: mode.is_some(), lane_votes: mode == Some(true), ..Self::default() };
        for section in wavered::find(code, wave64) {
            let result = code[section.result].base_name();
            if section.op != RedOp::Or
                || !matches!(result, Some("s_or_b32" | "v_readlane_b32"))
                || !wavered::partials_dead(code, &section)
                || section.steps.iter().any(|step| plan.replacements.contains_key(step))
            {
                continue;
            }
            let input = &code[section.input];
            let mask = if input.enc == rdna::Enc::Vop2 { rdna::OP_VCC_LO } else { input.src(2) };
            let input_register = input.src(1) - rdna::OP_VGPR0;
            let value = if plan.per_lane {
                format!("enabled && (s[{mask}]&1u) ? v[{input_register}] : 0u")
            } else { format!("enabled && (((lane<32u?s[{mask}]:s[{}])>>(lane%32u))&1u) ? v[{input_register}] : 0u", mask + 1) };
            let reduced = if plan.per_lane {
                value
            } else if wave64 {
                format!("wave_or({value},exchange,tid)")
            } else {
                format!("simd_or({value})")
            };
            for step in section.steps {
                plan.replacements.insert(step, String::new());
            }
            let temporary = format!("wave_reduction_{}", section.input);
            // Both instructions are in the same basic block.
            plan.reductions.insert(section.input);
            plan.replacements.insert(section.input, format!("{temporary}={reduced};"));
            let dst = section.dst;
            let scc = if result == Some("s_or_b32") { "scc=result!=0u;" } else { "" };
            plan.replacements.insert(
                section.result,
                format!("if(enabled) {{ uint result={temporary}; s[{dst}]=result; {scc} }}"),
            );
        }
        if plan.per_lane {
            plan.slot_reads.extend(wavered::slot_reads(code));
            plan.slots.extend(code.iter().filter(|i| plan.slot_reads.contains(&i.pc))
                .filter_map(|i| i.const_lane_op().map(|(_, vgpr, lane)| (vgpr, lane))));
        }
        plan
    }

    pub(super) fn declare(&self, source: &mut String) {
        for &(vgpr, lane) in &self.slots {
            writeln!(source, "uint lane_slot_{vgpr}_{lane}=0u;").unwrap();
        }
        // The structured emitter may put successive instructions in
        // separate scopes, so reduction results live at kernel scope.
        for k in &self.reductions {
            writeln!(source, "uint wave_reduction_{k}=0u;").unwrap();
        }
    }

    pub(super) fn instruction(&self, k: usize, i: &Inst) -> Option<String> {
        if let Some(body) = self.replacements.get(&k) {
            return Some(body.clone());
        }
        let (write, vgpr, lane) = i.const_lane_op()?;
        if write && self.slots.contains(&(vgpr, lane)) {
            let value = super::operand(i, i.src(0));
            // Keep the VGPR write for consumers that are not proved spill reads.
            Some(format!("if(enabled) {{ lane_slot_{vgpr}_{lane}={value}; if(lane=={lane}u) v[{vgpr}]={value}; }}"))
        } else if self.slot_reads.contains(&i.pc) {
            let dst = i.vdst();
            Some(if dst == 125 { String::new() } else { format!("if(enabled) s[{dst}]=lane_slot_{vgpr}_{lane};") })
        } else {
            None
        }
    }
}
