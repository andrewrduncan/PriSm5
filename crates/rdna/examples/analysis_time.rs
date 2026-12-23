//! How long the analysis takes, and whether two builds find the same (`Plan`).
//!
//! `analysis_time same <file>...`: a line per program with a number made of its plan's text (its
//! words in any order: the plan's maps have none). Compare the output of two builds.
//! `analysis_time linked <store.code> <hash> <most>`: the program with that hash and the store's
//! others linked in as callees of its call, 1, 2, 4 ... of them: instructions and time.
//!
//! A file is one program (`.bin`) or a store of kept programs (`.code`: hash, word count, words).

use rdna::{analysis, pcflow};
use std::hash::{Hash, Hasher};

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect()
}

fn programs(path: &str) -> Vec<(String, Vec<u32>)> {
    let b = std::fs::read(path).expect("a file");
    if !path.ends_with(".code") {
        return vec![(path.rsplit('/').next().unwrap().to_string(), words(&b))];
    }
    let (mut at, mut v) = (0, Vec::new());
    while at + 12 <= b.len() {
        let h = u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
        let n = u32::from_le_bytes(b[at + 8..at + 12].try_into().unwrap()) as usize;
        v.push((format!("{h:016x}"), words(&b[at + 12..at + 12 + 4 * n])));
        at += 12 + 4 * n;
    }
    v
}

/// The same for two plans that say the same, whatever order their maps come in.
fn number(plan: &analysis::Plan) -> u64 {
    let text = format!("{plan:?}");
    text.split([' ', ',', '{', '}', '(', ')', '[', ']']).fold(text.len() as u64, |n, w| {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        w.hash(&mut h);
        n.wrapping_add(h.finish())
    })
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "same" => {
            for f in &a[2..] {
                for (name, w) in programs(f) {
                    let Ok(code) = rdna::decode_program(&w) else { continue };
                    // (Compute and pixel programs from s0, merged stages from s8.)
                    for (users, base) in [(16, 0), (32, 8)] {
                        let r = std::panic::catch_unwind(|| number(&analysis::analyze_opts(&code, users, base, true, true)));
                        println!("{name} {base} {}", r.map_or("panics".into(), |n| format!("{n:016x}")));
                    }
                }
            }
        }
        "linked" => {
            let all = programs(&a[2]);
            let main = &all.iter().find(|p| p.0 == a[3]).expect("the program").1;
            let code = rdna::decode_program(main).expect("a program");
            let back = code.iter().find(|i| i.name() == Some("s_swappc_b64")).expect("a call").sdst();
            // (A callee: its end is a return through the pair the call leaves its return point in.)
            let callees: Vec<Vec<u32>> = all.iter().filter(|p| p.0 != a[3] && (400..3000).contains(&p.1.len())).filter_map(|p| {
                let mut w = p.1.clone();
                let code = rdna::decode_program(&w).ok()?;
                for i in code.iter().filter(|i| i.is_endpgm()) {
                    w[i.pc as usize / 4] = 0xBE80_2000 | back as u32;
                }
                Some(w)
            }).collect();
            let (most, mut n) = (a[4].parse::<usize>().unwrap().min(callees.len()), 1);
            while n <= most {
                let mut at = 4 * main.len() as i64 + 256;
                let parts: Vec<(i64, &[u32])> = callees[..n].iter().map(|c| { let o = at; at += 4 * c.len() as i64 + 256; (o, &c[..]) }).collect();
                let code = pcflow::link(&code, &parts).expect("linked");
                let t = std::time::Instant::now();
                let plan = analysis::analyze_opts(&code, 16, 0, true, true);
                println!("{n} callees, {} instructions: {} ms, {} errors, plan {:016x}", code.len(), t.elapsed().as_millis(), plan.errors.len(), number(&plan));
                n *= 2;
            }
        }
        _ => panic!("same or linked"),
    }
}
