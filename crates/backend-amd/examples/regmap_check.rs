//! regmap_check <regsets-N.txt> <set id | admit>: one captured guest register set (DS_CAPTURE_REGS) through
//! the re-emitter's register map, as host writes `addr value [lost bits]`, plus unknown and dropped
//! registers. For diffing against a host state that is known to work.
use backend_amd::pm4::regmap::{convert, Unknown};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args[2] == "admit" {
        // Every set of the file: admitted for a native draw, or why not.
        let text = std::fs::read_to_string(&args[1]).expect("regsets file");
        let mut id = 0;
        while let Some(g) = backend_amd::pm4::reemit::parse_regset(&text, id) {
            let (s, r) = backend_amd::pm4::reemit::State::from_guest(g);
            println!("set {id}: {}", r.admit(&s).map(|_| "admitted".to_string()).unwrap_or_else(|e| e));
            id += 1;
        }
        return;
    }
    let (path, id) = (&args[1], &args[2]);
    let text = std::fs::read_to_string(path).expect("regsets file");
    let mut on = false;
    let (mut writes, mut dropped, mut unknown) = (Vec::new(), 0, Vec::new());
    for l in text.lines() {
        if let Some(rest) = l.strip_prefix("regset ") {
            on = rest.split_whitespace().next() == Some(id.as_str());
            continue;
        }
        if !on {
            continue;
        }
        let mut it = l.split_whitespace();
        let (Some(a), Some(v)) = (it.next(), it.next()) else { continue };
        let a = u32::from_str_radix(a.trim_start_matches("0x"), 16).unwrap();
        let v = u32::from_str_radix(v.trim_start_matches("0x"), 16).unwrap();
        match convert(a, v) {
            Ok(Some(w)) => writes.push((w.addr, w.value, w.lost, a, v)),
            Ok(None) => dropped += 1,
            Err(Unknown(a)) => unknown.push((a, v)),
        }
    }
    writes.sort();
    for (a, v, lost, ga, gv) in &writes {
        let moved = if a != ga { format!(" from {ga:#07x}") } else { String::new() };
        let changed = if v != gv { format!(" guest {gv:#010x}") } else { String::new() };
        let lost = if *lost != 0 { format!(" LOST {lost:#010x}") } else { String::new() };
        println!("{a:#07x} {v:#010x}{moved}{changed}{lost}");
    }
    eprintln!("regmap_check: {} host writes, {dropped} dropped, {} unknown {unknown:x?}", writes.len(), unknown.len());
}
