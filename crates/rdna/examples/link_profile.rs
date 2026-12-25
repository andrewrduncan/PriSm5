//! What one linked program's analysis costs: `link_profile <caller address> <caller.bin> <user
//! SGPRs> <their first SGPR> <steps> <target=callee.bin>...` links the caller with its callees as
//! the runtime does (`pcflow::link`, a callee at its address's offset from the caller) and times
//! the link and `analysis::analyze_opts` over the first k callees, for `steps` values of k up to
//! all of them: how the cost grows with each callee. Run under `perf record` for which part of
//! the analysis takes it (Spider-Man 2's ray programs: 26,000-33,000 instructions linked, 0.9-1 s
//! an analysis, again at every new callee).

use std::time::Instant;

fn words(path: &str) -> Vec<u32> {
    std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}")).chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 7 {
        eprintln!("link_profile <caller address> <caller.bin> <user SGPRs> <their first SGPR> <steps> <target=callee.bin>...");
        std::process::exit(2);
    }
    let addr = u64::from_str_radix(a[1].trim_start_matches("0x"), 16).expect("an address");
    let main = rdna::decode_program(&words(&a[2])).expect("a program");
    let users: u16 = a[3].parse().expect("a number");
    let base: u16 = a[4].parse().expect("a number");
    let steps: usize = a[5].parse::<usize>().expect("a number").max(1);
    let callees: Vec<(i64, Vec<u32>)> = a[6..]
        .iter()
        .map(|c| {
            let (t, f) = c.split_once('=').expect("target=file");
            let t = u64::from_str_radix(t.trim_start_matches("0x"), 16).expect("an address");
            (t.wrapping_sub(addr) as i64, words(f))
        })
        .collect();
    println!("caller: {} instructions; callees: {}", main.len(), callees.len());
    let n = callees.len();
    let mut ks: Vec<usize> = (1..=steps).map(|s| n * s / steps).collect();
    ks.dedup();
    let mut last = None;
    for k in ks {
        let parts: Vec<(i64, &[u32])> = callees[..k].iter().map(|(o, w)| (*o, w.as_slice())).collect();
        let t0 = Instant::now();
        let linked = rdna::pcflow::link(&main, &parts).expect("linked");
        let link_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let plan = rdna::analysis::analyze_opts(&linked, users, base, false, true);
        let ms = t1.elapsed().as_secs_f64() * 1e3;
        let per = last.map(|(k0, ms0): (usize, f64)| format!(", {:+.1} ms a callee since {k0}", (ms - ms0) / (k - k0).max(1) as f64)).unwrap_or_default();
        println!("{k} callees: {} instructions linked; link {link_ms:.1} ms, analysis {ms:.1} ms ({} resources, {} errors){per}", linked.len(), plan.resources.len(), plan.errors.len());
        last = Some((k, ms));
    }
}
