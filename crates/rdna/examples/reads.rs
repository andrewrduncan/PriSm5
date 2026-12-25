//! What a program's scalar loads are for: `reads <programs file> <instructions> [user SGPRs]` prints,
//! for each stored program ([code hash, word count, words], appended) of that many instructions,
//! its loads, those only calculated with (`Plan::load_data`), and the words its descriptors take.

use rdna::analysis::{self, Prov};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let b = std::fs::read(&a[1]).expect("the programs");
    let want: Vec<usize> = a[2].split(',').map(|n| n.parse().expect("a number")).collect();
    let users: u16 = a.get(3).map_or(32, |n| n.parse().expect("a number"));
    let mut at = 0;
    while at + 12 <= b.len() {
        let h = u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
        let n = u32::from_le_bytes(b[at + 8..at + 12].try_into().unwrap()) as usize;
        let end = at + 12 + 4 * n;
        if h == 0 || n == 0 || n > 1 << 18 || end > b.len() {
            at += 4;
            continue;
        }
        let words: Vec<u32> = b[at + 12..end].chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        at = end;
        let Ok(code) = rdna::decode_program(&words) else { continue };
        if !want.contains(&code.len()) {
            continue;
        }
        for gpu in [false, true] {
            let plan = analysis::analyze_opts(&code, users, 0, gpu, true);
            let data: Vec<_> = plan.loads.iter().zip(&plan.load_data).filter(|l| *l.1).map(|l| l.0).collect();
            let sum = |v: &[&analysis::ScalarLoad]| v.iter().map(|l| l.dwords).sum::<u32>();
            let mut bases: Vec<String> = data.iter().map(|l| format!("{:?}", l.ptr)).collect();
            bases.sort();
            bases.dedup();
            let mut kinds: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
            for r in &plan.resources {
                let e = kinds.entry(format!("{:?}", r.kind)).or_default();
                e.0 += 1;
                e.1 += r.dwords.iter().filter(|d| matches!(d, Prov::Mem(..) | Prov::Expr(..))).count();
            }
            println!("{h:016x}: {} instructions, data loads on the card {gpu}: {} loads of {} words, only calculated with {} of {} words from {} pointers; resources (their words from memory): {kinds:?}; errors {}",
                code.len(), plan.loads.len(), sum(&plan.loads.iter().collect::<Vec<_>>()), data.len(), sum(&data), bases.len(), plan.errors.len());
            if !gpu {
                bases.iter().take(12).for_each(|p| println!("      {}", &p[..p.len().min(200)]));
            }
        }
    }
}
