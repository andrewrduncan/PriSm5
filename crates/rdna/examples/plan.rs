//! What a program's analysis finds: `plan <program.bin> <user SGPRs> [their first SGPR]` prints
//! each resource with its descriptor's words, and the errors and notes.

use rdna::analysis;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let words: Vec<u32> = std::fs::read(&a[1]).expect("the program").chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
    let code = rdna::decode_program(&words).expect("a program");
    let plan = analysis::analyze(&code, a[2].parse().expect("a number"), a.get(3).map_or(0, |b| b.parse().expect("a number")));
    for (i, r) in plan.resources.iter().enumerate() {
        println!("{i} {:?}{}{}{}{}", r.kind, if r.read { " read" } else { "" }, if r.written { " written" } else { "" }, if r.runtime { " KNOWN ONLY AT RUN TIME" } else { "" }, if r.open { " length known only at run time" } else { "" });
        for d in &r.dwords {
            println!("    {d:?}");
        }
    }
    plan.errors.iter().for_each(|e| println!("error: {e}"));
    plan.notes.iter().for_each(|n| println!("note: {n}"));
}
