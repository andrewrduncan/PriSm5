//! Where the target address of each `s_swappc_b64` call in saved programs comes from.
//! cargo run -p rdna --example calls -- <shader-specs stem>...
//! (`<stem>.code` and `<stem>.txt`, as the runtime keeps them in its shaders folder.) One line per call:
//! program, stage, pc, the provenance of the address's low and high dwords; then the calls the analysis
//! never reaches, and a count by kind. Only user words and constants are linked before a draw.
use rdna::analysis::Prov;
use rdna::translate::Spec;
use std::collections::BTreeMap;

fn kind(p: &Prov, users: u16) -> String {
    match p {
        Prov::User(i) if *i < users => "user".into(),
        Prov::User(_) => "user past the program's".into(),
        Prov::Const(_) => "constant".into(),
        Prov::Unknown => "unknown".into(),
        Prov::Mem(..) => "loaded".into(),
        Prov::PtrLo(..) | Prov::PtrHi(..) => "pointer arithmetic".into(),
        Prov::Table(..) => "table".into(),
        Prov::Expr(_) => "computed".into(),
        Prov::Record(_) => "record".into(),
    }
}

fn main() {
    let mut by_kind: BTreeMap<String, usize> = BTreeMap::new();
    let (mut programs, mut with_calls, mut unreached) = (0usize, 0usize, 0usize);
    for stem in std::env::args().skip(1) {
        let store = std::fs::read(format!("{stem}.code")).expect("code");
        let text = std::fs::read_to_string(format!("{stem}.txt")).expect("specs");
        let mut at = 0;
        while at + 12 <= store.len() {
            let h = u64::from_le_bytes(store[at..at + 8].try_into().unwrap());
            let n = u32::from_le_bytes(store[at + 8..at + 12].try_into().unwrap()) as usize;
            if h == 0 || n == 0 || at + 12 + 4 * n > store.len() {
                at += 4;
                continue;
            }
            let words: Vec<u32> = store[at + 12..at + 12 + 4 * n].chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            at += 12 + 4 * n;
            if !words.iter().any(|w| w & 0xff80_ff00 == 0xbe80_2100) {
                continue;
            }
            let Ok(code) = rdna::decode_program(&words) else { continue };
            let all = code.iter().filter(|i| i.name() == Some("s_swappc_b64")).count();
            if all == 0 {
                continue;
            }
            programs += 1;
            let hex = format!("{h:016x}");
            let specs: Vec<Spec> = text
                .lines()
                .filter(|l| l.contains(&hex))
                .filter_map(|l| {
                    let t: Vec<_> = l.split_whitespace().collect();
                    let from = t.iter().position(|w| *w == "s1")?;
                    Spec::from_words(&t[from..t.len() - 1].join(" ")).ok()
                })
                .collect();
            let Some(spec) = specs.first() else {
                println!("{hex}: {all} calls, no spec saved");
                *by_kind.entry("no spec saved".into()).or_default() += all;
                continue;
            };
            let plan = rdna::analysis::analyze(&code, spec.user_sgprs, spec.user_base);
            with_calls += 1;
            for (pc, lo, hi) in &plan.calls {
                let (kl, kh) = (kind(lo, spec.user_sgprs), kind(hi, spec.user_sgprs));
                println!("{hex} {:?} users {} pc {pc:#x}: low {kl} ({lo:?}), high {kh} ({hi:?})", spec.stage, spec.user_sgprs);
                let k = if kl == kh { kl } else { format!("{kl} / {kh}") };
                *by_kind.entry(k).or_default() += 1;
            }
            if all > plan.calls.len() {
                println!("{hex}: {} of {all} calls never reached by the analysis", all - plan.calls.len());
                unreached += all - plan.calls.len();
            }
        }
    }
    println!("{programs} programs with calls ({with_calls} with a spec); calls never reached: {unreached}");
    for (k, n) in by_kind {
        println!("  {n:5} {k}");
    }
}
