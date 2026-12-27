//! Read-only static census: cargo run -p rdna --example census -- STORE.code ...
//! Counts distinct programs, never dynamic executions. Modifier signatures omit
//! register numbers; packed/SDWA/DPP control fields remain explicit. No guest bytes are printed.
//! Case matching is structural presence, not proof that a case checks that instruction.
use rdna::{coverage, Enc, Ext, Inst};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::hash::{Hash, Hasher};

fn destination(s: u16) -> &'static str {
    match s {
        106 | 107 => "vcc",
        126 | 127 => "exec",
        125 => "null",
        _ => "sgpr",
    }
}

// Register numbers do not distinguish operand forms. Preserve special scalar
// operands and inline/literal classes, and keep immediate values out of reports.
fn source(s: u16) -> String {
    match s {
        0..=105 => "sgpr".into(),
        106..=127 => format!("special-{s}"),
        128..=208 => "inline-int".into(),
        240..=248 => "inline-float".into(),
        255 => "literal".into(),
        256..=511 => "vgpr".into(),
        _ => format!("special-{s}"),
    }
}

fn form(i: &Inst) -> String {
    let mut f = Vec::new();
    match i.ext {
        Ext::Sdwa(w) => f.push(format!("sdwa={:08x}", w & !255)),
        Ext::Dpp16(w) => f.push(format!("dpp16={:08x}", w & !255)),
        Ext::Dpp8(w, fi) => f.push(format!("dpp8={:08x}/fi={fi}", w & !255)),
        _ => {}
    }
    // VOP3's raw source slots include unused slots; label them as raw rather
    // than claiming to have inferred each opcode's arity.
    let slots = match i.enc {
        Enc::Vop1 => 1,
        Enc::Vop2 | Enc::Vopc => 2,
        Enc::Vop3 | Enc::Vop3p => 3,
        _ => 0,
    };
    if matches!(i.ext, Ext::None) && slots > 0 {
        f.push(format!(
            "raw-src={}",
            (0..slots)
                .map(|n| source(i.src(n)))
                .collect::<Vec<_>>()
                .join(",")
        ));
    }
    if i.lit.is_some() {
        f.push("literal".into());
    }
    match i.enc {
        Enc::Vop3 => {
            if i.is_vop3b() {
                f.push(format!("sdst={}", destination(i.vop3_sdst())));
            } else {
                f.push(format!("abs={}/opsel={}", i.vop3_abs(), i.vop3_opsel()));
            }
            f.push(format!(
                "neg={}/clamp={}/omod={}",
                i.vop3_neg(),
                i.vop3_clamp(),
                i.vop3_omod()
            ));
            if i.base_name().is_some_and(|n| {
                n.starts_with("v_cmp") || matches!(n, "v_readlane_b32" | "v_readfirstlane_b32")
            }) {
                f.push(format!("dst={}", destination(i.vdst())));
            }
        }
        Enc::Vop3p => f.push(format!(
            "packed_ctrl={:04x}/{:02x}",
            (i.w0 >> 8) & 255,
            i.w1 >> 27
        )),
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Smem => {
            f.push(format!("dst={}", destination(i.sdst())))
        }
        Enc::Vopc => f.push(format!("dst={}", destination(i.sdwa_sdst().unwrap_or(106)))),
        _ => {}
    }
    if f.is_empty() {
        "base".into()
    } else {
        f.join(";")
    }
}

fn key(i: &Inst) -> (String, u16, String, String) {
    (
        coverage::enc_label(i.enc).into(),
        i.op,
        i.name().unwrap_or("unknown").into(),
        form(i),
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut paths: Vec<_> = std::env::args().skip(1).collect();
    let users: BTreeSet<String> = if paths.first().is_some_and(|s| s.starts_with("--users=")) {
        paths
            .remove(0)
            .trim_start_matches("--users=")
            .split(',')
            .map(str::to_string)
            .collect()
    } else {
        BTreeSet::new()
    };
    if paths.first().is_some_and(|s| s == "--emu") {
        let r = coverage::reference()
            .into_iter()
            .find(|r| coverage::enc_label(r.enc) == paths[1] && r.op.to_string() == paths[2])
            .ok_or("unknown row")?;
        let result = coverage::program(&r, None).map(|w| coverage::emulate(&r, &w));
        std::process::exit(match result {
            Some(coverage::Level::Yes) => 0,
            Some(coverage::Level::No(_)) => 1,
            _ => 2,
        });
    }
    if paths.is_empty() {
        return Err("provide saved .code stores".into());
    }
    let mut waves = BTreeMap::<u64, BTreeSet<bool>>::new();
    for path in &paths {
        if let Ok(text) = std::fs::read_to_string(std::path::Path::new(path).with_extension("txt"))
        {
            for line in text.lines() {
                let fields: Vec<_> = line.split_whitespace().collect();
                let mut add = |hash: &str, wave: &str| {
                    if let (Ok(h), "0" | "1") = (u64::from_str_radix(hash, 16), wave) {
                        waves.entry(h).or_default().insert(wave == "1");
                    }
                };
                if fields.first() == Some(&"G") {
                    let parts: Vec<_> = line.split(" ; ").collect();
                    if parts.len() == 4 && fields.len() >= 3 {
                        for (hash, stage) in [(fields[1], parts[1]), (fields[2], parts[2])] {
                            if let Some(w) = stage.split_whitespace().nth(1) {
                                add(hash, w);
                            }
                        }
                    }
                } else if fields.first() == Some(&"K") && fields.len() > 5 {
                    if let Some((_, rest)) = line.split_once(" s1 ") {
                        if let Some((body, _)) = rest.rsplit_once(' ') {
                            if let Some(spec) =
                                rdna::translate::Spec::from_words(&format!("s1 {body}"))
                            {
                                add(fields[1], if spec.wave64 { "1" } else { "0" });
                            }
                        }
                    }
                } else if fields.len() >= 6 {
                    add(fields[0], fields[5]);
                }
            }
        }
    }
    let mut cases = BTreeSet::new();
    for c in rdna::conformance::cases() {
        if let Ok(insts) = rdna::decode_program(&c.code) {
            cases.extend(insts.iter().map(key));
        }
    }
    let ops = coverage::conformance_ops();
    // Release builds may abort on panic. Isolate the existing base-form probe
    // so one unsupported instruction cannot terminate the entire inventory.
    let mut emu = BTreeMap::new();
    for r in coverage::reference()
        .into_iter()
        .filter(|_| users.is_empty())
    {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args(["--emu", coverage::enc_label(r.enc), &r.op.to_string()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()?;
        let level = match status.code() {
            Some(0) => "base-yes",
            Some(1) => "base-no",
            Some(2) => "n/a",
            _ => "probe-crashed",
        };
        emu.insert((coverage::enc_label(r.enc).to_string(), r.op), level);
    }
    let mut counts = BTreeMap::<_, [usize; 4]>::new();
    let mut hashes = HashSet::new();
    let (mut decoded, mut failed, mut records) = (0, 0, 0);
    for path in paths {
        let mut b = std::fs::read(&path)?;
        if path.ends_with(".bin") {
            if b.is_empty() || b.len() % 4 != 0 {
                return Err(format!("invalid binary: {path}").into());
            }
            let words: Vec<_> = b
                .chunks_exact(4)
                .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
                .collect();
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            words.hash(&mut hasher);
            let mut record = hasher.finish().to_le_bytes().to_vec();
            record.extend((words.len() as u32).to_le_bytes());
            record.append(&mut b);
            b = record;
        }
        let mut at = 0;
        while at < b.len() {
            if b.len() - at < 12 {
                return Err(format!("truncated header: {path}:{at}").into());
            }
            let h = u64::from_le_bytes(b[at..at + 8].try_into()?);
            let n = u32::from_le_bytes(b[at + 8..at + 12].try_into()?) as usize;
            if h == 0 || n == 0 || n > 1 << 18 || n > (b.len() - at - 12) / 4 {
                return Err(format!("invalid record: {path}:{at}").into());
            }
            let end = at + 12 + n * 4;
            let words: Vec<_> = b[at + 12..end]
                .chunks_exact(4)
                .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
                .collect();
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            words.hash(&mut hasher);
            if hasher.finish() != h {
                return Err(format!("hash mismatch: {path}:{at}").into());
            }
            records += 1;
            at = end;
            if !hashes.insert(h) {
                continue;
            }
            match rdna::decode_program(&words) {
                Ok(insts) => {
                    decoded += 1;
                    for name in insts
                        .iter()
                        .filter_map(Inst::base_name)
                        .filter(|n| users.contains(*n))
                        .collect::<BTreeSet<_>>()
                    {
                        println!("{h:016x}\t{name}\t{path}");
                    }
                    for k in insts.iter().map(key).collect::<BTreeSet<_>>() {
                        let c = counts.entry(k).or_default();
                        c[0] += 1;
                        if let Some(w) = waves.get(&h) {
                            c[1] += w.contains(&false) as usize;
                            c[2] += w.contains(&true) as usize;
                        } else {
                            c[3] += 1;
                        }
                    }
                }
                Err(_) => {
                    failed += 1;
                }
            }
        }
    }
    eprintln!("records={records} unique={} decoded={decoded} decode_failed={failed}; wave metadata from sibling .txt recipes only; interpreter column probes base form only", hashes.len());
    if !users.is_empty() {
        return Ok(());
    }
    println!("encoding\topcode\tname\tform\tprograms\twave32\twave64\twave_unknown\topcode_in_case\tform_in_case\tinterpreter");
    let mut rows: Vec<_> = counts.into_iter().collect();
    rows.sort_by(|a, b| b.1[0].cmp(&a.1[0]).then(a.0.cmp(&b.0)));
    for (k, [count, w32, w64, unknown]) in rows {
        let enc = coverage::reference()
            .into_iter()
            .find(|r| coverage::enc_label(r.enc) == k.0 && r.op == k.1)
            .map(|r| r.enc);
        println!(
            "{}\t{}\t{}\t{}\t{count}\t{w32}\t{w64}\t{unknown}\t{}\t{}\t{}",
            k.0,
            k.1,
            k.2,
            k.3,
            enc.is_some_and(|e| ops.contains(&(e, k.1))),
            cases.contains(&k),
            emu.get(&(k.0.clone(), k.1)).unwrap_or(&"unknown")
        );
    }
    Ok(())
}
