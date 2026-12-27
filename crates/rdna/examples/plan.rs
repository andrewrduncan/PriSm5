//! What a program's analysis finds: `plan <program.bin> <user SGPRs> [their first SGPR] [data|vsharps]` (the loads the GPU reads) prints
//! each resource with its descriptor's words, the errors and notes, the values it wants from the
//! vertex program (`rdna::flat`), and the upper bits of its own outputs that are the same all over
//! a draw.

use rdna::{analysis, flat};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let words: Vec<u32> = std::fs::read(&a[1]).expect("the program").chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
    let code = rdna::decode_program(&words).expect("a program");
    let users: u16 = a[2].parse().expect("a number");
    let base: u16 = a.get(3).map_or(0, |b| b.parse().expect("a number"));
    let how = match a.get(4).map(String::as_str) {
        Some("data") => analysis::GpuLoads::Data,
        Some("vsharps") => analysis::GpuLoads::Vsharps,
        _ => analysis::GpuLoads::Cpu,
    };
    let plan = analysis::analyze_opts(&code, users, base, how, true);
    println!("{} loads resolved when recorded", plan.loads.len());
    for (i, r) in plan.resources.iter().enumerate() {
        println!("{i} {:?}{}{}{}{}", r.kind, if r.read { " read" } else { "" }, if r.written { " written" } else { "" }, if r.runtime { " KNOWN ONLY AT RUN TIME" } else { "" }, if r.open { " length known only at run time" } else { "" });
        for d in &r.dwords {
            println!("    {d:?}");
        }
    }
    plan.errors.iter().for_each(|e| println!("error: {e}"));
    plan.notes.iter().for_each(|n| println!("note: {n}"));
    plan.flats.iter().enumerate().for_each(|(k, f)| println!("user data {} from the vertex program: {f:?}", users + k as u16));
    for (param, chan) in (0..32u8).flat_map(|p| (0..4u8).map(move |c| (p, c))) {
        let field = |shift: u8| flat::exported(&code, users, base, param, flat::FlatField { attr: param, chan, shift, width: 32 - shift }).map(|at| (shift, at));
        if let Some((shift, at)) = (0..32).find_map(field) {
            println!("parameter {param}.{chan} from bit {shift} on: {at:?}");
        }
    }
}
