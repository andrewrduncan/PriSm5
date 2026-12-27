//! What the interpreter (`rdna::emu`) cannot run of a program: `emu_cover <program.bin>...` runs
//! each instruction by itself in a wave of 32 lanes (memory reads as zeros, stores dropped) and
//! prints each distinct error but those of the instruction's data (an unmapped image, a branch out
//! of the one-instruction program), with its first address and count. Lists every gap at once
//! where a run stops at the first.

use std::collections::BTreeMap;

struct Zero;

impl rdna::emu::Env for Zero {
    fn read(&mut self, _addr: u64, out: &mut [u8]) -> bool {
        out.fill(0);
        true
    }
    fn write(&mut self, _addr: u64, _data: &[u8]) {}
    fn texel(&mut self, _t: &[u32; 8], _x: u32, _y: u32, _z: u32, _level: u32) -> Option<[u32; 4]> {
        Some([0; 4])
    }
    fn store_texel(&mut self, _t: &[u32; 8], _x: u32, _y: u32, _z: u32, _level: u32, _raw: [u32; 4]) {}
}

fn main() {
    for path in std::env::args().skip(1) {
        let words: Vec<u32> = std::fs::read(&path).expect("the program").chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let code = rdna::decode_program(&words).expect("a program");
        let mut gaps: BTreeMap<String, (u32, usize)> = BTreeMap::new();
        for ins in &code {
            let one = [*ins];
            let mut env = Zero;
            let launch = rdna::emu::Launch {
                wave64: false,
                local_size: [32, 1, 1],
                rsrc2: 0,
                user: Vec::new(),
                group: [0; 3],
                threads: [0; 3],
                lds_bytes: 65536,
                code_base: 0,
                float_mode: 0xC0,
                probe: None,
            };
            let mut g = rdna::emu::Group::new(&one, &mut env, launch);
            if let Err(e) = g.run(4) {
                if !e.contains("step limit") {
                    // The error without its address: one line per kind.
                    let kind = e.split_once(": ").map_or(e.clone(), |x| x.1.to_string());
                    let name = ins.base_name().unwrap_or("?");
                    let key = format!("{name}: {kind}");
                    let ent = gaps.entry(key).or_insert((ins.pc, 0));
                    ent.1 += 1;
                }
            }
        }
        println!("{path}: {} instructions, {} kinds the interpreter lacks", code.len(), gaps.len());
        for (k, (pc, n)) in gaps {
            println!("  {pc:#06x} x{n}: {k}");
        }
    }
}
