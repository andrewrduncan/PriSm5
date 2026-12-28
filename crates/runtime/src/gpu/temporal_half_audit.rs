//! An opt-in instruction audit using local captures, the reference interpreter and the usual
//! conformance dispatcher. No title code or images are embedded in the test.
use rdna::asm::{Asm, Src::*};
use rdna::conformance::{self as c, Case, Slot};
use rdna::{Enc, Ext, Inst};
use std::collections::BTreeMap;

struct Instruction {
    words: Vec<u32>,
    scalar_sources: Vec<usize>,
    provenance: Vec<String>,
}

fn source(code: u16, port: usize, scalar: &mut Vec<usize>) -> u32 {
    match code {
        // VCC_LO/HI can hold ordinary uniform data too (the captured min_f16 reads HI).
        // These VALU instructions only read the bits; the fixture keeps the uniform source kind.
        0..=107 => { scalar.push(port); 16 + port as u32 }
        108..=127 => panic!("special scalar source {code}: needs an explicit fixture"),
        128..=255 => code as u32, // Inline constants and the original literal stay unchanged.
        _ => 256 + 10 + port as u32,
    }
}

/// Only register numbers change. Opcode, literal words, source kinds and every modifier stay.
/// Independent test inputs replace register aliases; this audits instruction semantics, not
/// the captured shader's register liveness or complete execution.
fn canonical(inst: &Inst, code: &[u32], name: &str) -> Instruction {
    let start = inst.pc as usize / 4;
    let mut w = code[start..start + inst.len as usize].to_vec();
    let mut scalar_sources = Vec::new();
    match inst.enc {
        Enc::Vop3 | Enc::Vop3p => {
            let n = match name {
                "v_fma_f16" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" | "v_pk_fma_f16" | "v_min3_f16" | "v_max3_f16" => 3,
                "v_rcp_f16" | "v_exp_f16" | "v_cvt_f32_f16" | "v_cvt_f16_f32" => 1,
                _ => 2,
            };
            w[0] = (w[0] & !255) | 5;
            for port in 0..n {
                let s = source(inst.src(port), port, &mut scalar_sources);
                w[1] = (w[1] & !(511 << (9 * port))) | s << (9 * port);
            }
        }
        Enc::Vop1 | Enc::Vop2 => {
            w[0] = (w[0] & !(255 << 17)) | 5 << 17;
            match inst.ext {
                Ext::None => {
                    let s = source(inst.src(0), 0, &mut scalar_sources);
                    w[0] = (w[0] & !511) | s;
                    if inst.enc == Enc::Vop2 { w[0] = (w[0] & !(255 << 9)) | 11 << 9; }
                }
                Ext::Sdwa(d) => {
                    let s0 = if d & (1 << 23) != 0 {
                        source((d & 255) as u16, 0, &mut scalar_sources)
                    } else { 10 };
                    w[1] = (w[1] & !255) | s0;
                    if inst.enc == Enc::Vop2 {
                        let s1 = if d & (1 << 31) != 0 {
                            source(((w[0] >> 9) & 255) as u16, 1, &mut scalar_sources)
                        } else { 11 };
                        w[0] = (w[0] & !(255 << 9)) | s1 << 9;
                    }
                }
                _ => panic!("{}: DPP or other extension needs an explicit fixture", inst.pc),
            }
        }
        _ => panic!("{}: unsupported audit encoding {:?}", inst.pc, inst.enc),
    }
    let decoded = rdna::decode_program(&w).unwrap();
    assert_eq!(decoded.len(), 1, "one instruction after register remapping");
    assert_eq!(decoded[0].base_name(), inst.base_name(), "opcode unchanged");
    Instruction { words: w, scalar_sources, provenance: Vec::new() }
}

const HALF: [u32; 16] = [0, 0x8000, 0x3C00, 0xBC00, 0x3800, 0x4000, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x7D01, 1, 0x03FF, 0x0400, 0x3555];
const FLOAT: [u32; 16] = [0, 0x80000000, 0x3F800000, 0xBF800000, 0x3F000000, 0x40000000, 0x477FE000, 0xC77FE000, 0x7F800000, 0xFF800000, 0x7FC00000, 0x7FA00001, 0x33800000, 0x38800000, 0x3EAAAAAB, 0x00800000];

fn input(round: usize, port: usize, lane: usize) -> u32 {
    let i = (lane * (2 * port + 1) + round * 7 + port * 3) % HALF.len();
    if round == 1 { FLOAT[i] } else { HALF[i] | HALF[(i * 7 + 3 + round) % HALF.len()] << 16 }
}

fn make_case(name: &str, instructions: &[Instruction]) -> Case {
    const LANES: usize = 64;
    const ROUNDS: usize = 4;
    let mut a = Asm::new();
    a.vop2("v_lshlrev_b32", 1, I(2), 0);
    let mut data = vec![0; ROUNDS * 4 * LANES];
    for round in 0..ROUNDS {
        for port in 0..4 {
            for lane in 0..LANES { data[(round * 4 + port) * LANES + lane] = input(round, port, lane); }
        }
    }
    let mut slots = Vec::new();
    for (index, inst) in instructions.iter().enumerate() {
        for round in 0..ROUNDS {
            for port in 0..4 {
                a.sop1("s_mov_b32", 20, L(((round * 4 + port) * LANES * 4) as u32));
                a.mubuf("buffer_load_dword", if port == 3 { 5 } else { 10 + port as u16 }, 1, 0, S(20), 0, true, false);
            }
            for &port in &inst.scalar_sources { a.sop1("s_mov_b32", 16 + port as u16, L(input(round, port, 0))); }
            a.sopp("s_waitcnt", 0);
            a.raw(&inst.words);
            let slot = index * ROUNDS + round;
            a.sop1("s_mov_b32", 21, L((slot * LANES * 4) as u32));
            a.mubuf("buffer_store_dword", 5, 1, 4, S(21), 0, true, false);
            slots.push(Slot {
                name: format!("{name} shape {index} round {round} [{}]", inst.provenance.join(",")),
                ulp: u32::from(matches!(name, "v_rcp_f16" | "v_exp_f16")),
                int: false,
                half: name != "v_cvt_f32_f16",
                args: Some((round * 4 * LANES, 4)),
            });
        }
    }
    a.end();
    Case { name: format!("captured temporal {name}"), wave64: true, waves: 1, lds: 0, code: a.words(), input: data, expect: vec![c::UNWRITTEN; slots.len() * LANES], slots }
}

#[test]
#[ignore = "local shader fixtures plus a RADV GPU; use the standard card wrapper and GPU lock"]
fn captured_temporal_half_instructions_match_interpreter() {
    let dir = std::env::var("DS_HALF_AUDIT_DIR").expect("local captured shaders, not embedded fixtures");
    let mut groups: BTreeMap<String, Vec<Instruction>> = BTreeMap::new();
    let mut occurrences = 0;
    for addr in [0x801eb2a00u64, 0x801ebad00, 0x801ebba00, 0x801ebbf00] {
        let bytes = std::fs::read(std::path::Path::new(&dir).join(format!("{addr:012x}.bin"))).unwrap();
        let words: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        for inst in rdna::decode_program(&words).unwrap() {
            let name = inst.base_name().expect("known captured opcode");
            if !name.contains("f16") && !name.starts_with("v_pk_") && !name.starts_with("v_pack_") { continue; }
            occurrences += 1;
            let mut item = canonical(&inst, &words, name);
            let at = format!("{addr:x}+{:x}", inst.pc);
            let group = groups.entry(name.to_string()).or_default();
            if let Some(old) = group.iter_mut().find(|old| old.words == item.words && old.scalar_sources == item.scalar_sources) {
                old.provenance.push(at);
            } else {
                item.provenance.push(at);
                group.push(item);
            }
        }
    }
    assert_eq!(occurrences, 445, "the reviewed four captured programs");
    // Reference first: unsupported instructions stop the audit before a GPU comparison.
    let mut cases = Vec::new();
    for (name, instructions) in &groups {
        let mut case = make_case(name, instructions);
        case.expect = c::run_emu(&case).unwrap_or_else(|e| panic!("{}: {e}", case.name));
        println!("CPU {}: {} instruction shapes, {} outputs", case.name, instructions.len(), case.expect.len());
        cases.push(case);
    }
    // SAFETY: the opt-in test runs alone, before runtime threads, through the card wrapper.
    unsafe { for (k, v) in [("DS_GPU", "1"), ("DS_FE2", "1")] { std::env::set_var(k, v); } }
    crate::mem::reserve_guest_range().unwrap();
    assert!(crate::sections::on() && crate::gpu::exec::enabled());
    for case in cases {
        let d = super::Dispatch {
            wave64: case.wave64, rsrc1: super::RSRC1_TITLE, rsrc2: case.rsrc2(),
            threads: [case.threads(), 1, 1], groups: [1, 1, 1], sized: None, lds: 0,
            code_orig: 0, code: case.code.clone(), user: case.user_data(c::INPUT_BASE, c::OUTPUT_BASE),
            buffers: vec![(c::INPUT_BASE, case.input.iter().flat_map(|w| w.to_le_bytes()).collect()), (c::OUTPUT_BASE, vec![c::UNWRITTEN; case.expect.len()].iter().flat_map(|w| w.to_le_bytes()).collect())],
            computes_addresses: false, from: None,
        };
        let out = d.run().unwrap();
        let differences = c::summary(&case, &super::words(&out[1]));
        assert!(differences.is_empty(), "{}:\n{}", case.name, differences.join("\n"));
        println!("CARD PASS {}", case.name);
    }
}
