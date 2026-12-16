//! PriSm5's shader coverage of the gfx1013 instruction set (reference data/gfx1013-isa.txt):
//! `cargo test --release -p rdna coverage_report -- --ignored --nocapture`, with
//! `RDNACOV_GAPS=1` and `RDNACOV_TSV=<file>`. A test, not a binary: test builds unwind, so a
//! translator panic is a measured failure rather than the end of the run (release binaries
//! abort on panic).
//!
//! Prints per encoding how many reference rows decode, translate (and pass `spirv-val`, when it
//! is on PATH), run in the interpreter and are checked by a conformance case, then every
//! variant form's decode / translate counts. `RDNACOV_GAPS` lists each row that fails a level, with the
//! reason; `RDNACOV_TSV` writes one line per row for other tools (treemaps, diffs between commits).

use super::{self as coverage, Form, Level};
use std::collections::BTreeMap;
use std::io::Write;

#[derive(Default, Clone, Copy)]
struct Count {
    rows: u32,
    decoded: u32,
    translated: u32,
    valid: u32,
    emulated: u32,
    emu_rows: u32,
    conformance: u32,
}

#[test]
#[ignore]
fn coverage_report() {
    let tsv = std::env::var("RDNACOV_TSV").ok();
    // The optional device features the translator uses when the host has them (RADV does).
    crate::translate::set_float64(true);
    crate::translate::set_buffer_int64_atomics(true);
    crate::translate::set_shader_clock_div(1);
    crate::translate::set_image_int64_atomics(true);
    let gaps = std::env::var_os("RDNACOV_GAPS").is_some();
    let spirv_val = std::process::Command::new("spirv-val").arg("--version").output().is_ok();
    let tmp = std::env::temp_dir().join(format!("rdnacov-{}.spv", std::process::id()));
    let checked = coverage::conformance_ops();

    let rows = coverage::reference();
    let mut by_enc: BTreeMap<usize, (&'static str, Count)> = BTreeMap::new();
    let mut forms: BTreeMap<Form, (u32, u32, u32)> = BTreeMap::new();
    let mut gap_lines: Vec<String> = Vec::new();
    let mut tsv_out = String::from("encoding\topcode\tname\tsource\tdecoded\ttranslated\tspirv_valid\temulated\tconformance\tforms_failing\treason\n");

    for r in &rows {
        let words = coverage::program(r, None).expect("base form");
        let m = coverage::measure(r, &words);
        let valid = match (&m.translated, &m.spirv) {
            (Level::Yes, Some(spv)) if spirv_val => validate(spv, &tmp),
            (Level::Yes, _) => Level::NotApplicable,
            _ => Level::No("not translated".into()),
        };
        let emu = coverage::emulate(r, &words);
        let conf = checked.contains(&(r.enc, r.op));
        let c = &mut by_enc.entry(r.enc as usize).or_insert((coverage::enc_label(r.enc), Count::default())).1;
        c.rows += 1;
        c.decoded += m.decoded.yes() as u32;
        c.translated += m.translated.yes() as u32;
        c.valid += matches!(valid, Level::Yes | Level::NotApplicable) as u32 * m.translated.yes() as u32;
        if emu != Level::NotApplicable {
            c.emu_rows += 1;
            c.emulated += emu.yes() as u32;
        }
        c.conformance += conf as u32;

        let mut failing_forms = Vec::new();
        for &f in &r.forms {
            let Some(w) = coverage::program(r, Some(f)) else { continue };
            let fm = coverage::measure(r, &w);
            let e = forms.entry(f).or_default();
            e.0 += 1;
            e.1 += fm.decoded.yes() as u32;
            e.2 += fm.translated.yes() as u32;
            if !fm.translated.yes() && m.translated.yes() {
                failing_forms.push(f.label());
                if gaps {
                    gap_lines.push(format!("form  {:<7} {:<28} {:<6} {}", coverage::enc_label(r.enc), r.name, f.label(), reason(&fm.translated)));
                }
            }
        }

        let mut why = String::new();
        for (lvl, label) in [(&m.decoded, "decode"), (&m.translated, "translate"), (&valid, "spirv-val"), (&emu, "emu")] {
            if let Level::No(w) = lvl {
                if why.is_empty() {
                    why = format!("{label}: {}", one_line(w));
                }
                if gaps && !(label == "translate" && !m.decoded.yes()) && !(label == "spirv-val" && !m.translated.yes()) {
                    gap_lines.push(format!("{:<9} {:<7} {:<28} {:<6} {}", label, coverage::enc_label(r.enc), r.name, r.source, one_line(w)));
                }
            }
        }
        let yn = |l: &Level| match l {
            Level::Yes => "1",
            Level::No(_) => "0",
            Level::NotApplicable => "-",
        };
        tsv_out += &format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            coverage::enc_label(r.enc),
            r.op,
            r.name,
            r.source,
            yn(&m.decoded),
            yn(&m.translated),
            yn(&valid),
            yn(&emu),
            conf as u8,
            failing_forms.join(","),
            why
        );
    }
    let _ = std::fs::remove_file(&tmp);

    let pct = |a: u32, b: u32| if b == 0 { "-".to_string() } else { format!("{:.1}%", 100.0 * a as f64 / b as f64) };
    println!("gfx1013 instruction coverage: {} reference rows (data/gfx1013-isa.txt){}", rows.len(), if spirv_val { "" } else { "; spirv-val not found, SPIR-V not validated" });
    println!();
    println!("{:<8} {:>5} {:>8} {:>11} {:>10} {:>10} {:>12}", "enc", "rows", "decoded", "translated", "spirv-val", "emulated", "conformance");
    let mut t = Count::default();
    for (_, (label, c)) in &by_enc {
        println!(
            "{:<8} {:>5} {:>8} {:>11} {:>10} {:>10} {:>12}",
            label,
            c.rows,
            c.decoded,
            c.translated,
            c.valid,
            if c.emu_rows == 0 { "-".into() } else { format!("{}/{}", c.emulated, c.emu_rows) },
            c.conformance
        );
        t.rows += c.rows;
        t.decoded += c.decoded;
        t.translated += c.translated;
        t.valid += c.valid;
        t.emulated += c.emulated;
        t.emu_rows += c.emu_rows;
        t.conformance += c.conformance;
    }
    println!(
        "{:<8} {:>5} {:>8} {:>11} {:>10} {:>10} {:>12}",
        "total",
        t.rows,
        pct(t.decoded, t.rows),
        pct(t.translated, t.rows),
        pct(t.valid, t.rows),
        pct(t.emulated, t.emu_rows),
        pct(t.conformance, t.rows)
    );
    println!();
    println!("variant forms (of rows whose base form translates or not):");
    for (f, (n, d, tr)) in &forms {
        println!("  {:<6} {:>4} forms: decoded {:>4}, translated {:>4} ({})", f.label(), n, d, tr, pct(*tr, *n));
    }
    if gaps {
        println!();
        println!("gaps (level, encoding, name, source, reason):");
        for g in &gap_lines {
            println!("  {g}");
        }
    }
    if let Some(p) = tsv {
        std::fs::File::create(&p).and_then(|mut f| f.write_all(tsv_out.as_bytes())).expect("write tsv");
        eprintln!("wrote {p}");
    }
}

fn validate(spv: &[u32], tmp: &std::path::Path) -> Level {
    let bytes: Vec<u8> = spv.iter().flat_map(|w| w.to_le_bytes()).collect();
    if std::fs::write(tmp, bytes).is_err() {
        return Level::NotApplicable;
    }
    match std::process::Command::new("spirv-val").args(["--target-env", "vulkan1.1"]).arg(tmp).output() {
        Ok(o) if o.status.success() => Level::Yes,
        Ok(o) => Level::No(String::from_utf8_lossy(&o.stderr).lines().next().unwrap_or("invalid").to_string()),
        Err(_) => Level::NotApplicable,
    }
}

fn reason(l: &Level) -> String {
    match l {
        Level::No(w) => one_line(w),
        _ => String::new(),
    }
}

fn one_line(s: &str) -> String {
    let s = s.lines().next().unwrap_or("");
    s.chars().take(110).collect()
}

