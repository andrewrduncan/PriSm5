//! `recomp inventory <game archive or folder or module file> [module path in the game]`: what
//! a module's code holds, for planning its translation (default module: `eboot.bin`).

use std::path::Path;

fn read_module(src: &Path, member: &str) -> Result<Vec<u8>, String> {
    if src.is_file() && dsconfig::zar::is_archive_path(src) {
        let a = dsconfig::zar::Archive::open(src).map_err(|e| format!("{}: {e}", src.display()))?;
        let n = a.lookup(member).ok_or_else(|| format!("{member}: not in {}", src.display()))?;
        a.read_all(n).map_err(|e| e.to_string())
    } else if src.is_dir() {
        std::fs::read(src.join(member)).map_err(|e| e.to_string())
    } else {
        std::fs::read(src).map_err(|e| e.to_string())
    }
}

/// The game's modules: `eboot.bin` and the libraries in `sce_module`.
fn game_modules(src: &Path) -> Result<Vec<String>, String> {
    let mut out = vec!["eboot.bin".to_string()];
    let libs: Vec<String> = if src.is_file() && dsconfig::zar::is_archive_path(src) {
        let a = dsconfig::zar::Archive::open(src).map_err(|e| format!("{}: {e}", src.display()))?;
        match a.lookup("sce_module") {
            Some(n) => a.files_under(n).into_iter().map(|f| if f.starts_with("sce_module/") { f } else { format!("sce_module/{f}") }).collect(),
            None => vec![],
        }
    } else {
        std::fs::read_dir(src.join("sce_module")).map(|d| d.flatten().map(|e| format!("sce_module/{}", e.file_name().to_string_lossy())).collect()).unwrap_or_default()
    };
    out.extend(libs.into_iter().filter(|f| f.ends_with(".prx") || f.ends_with(".sprx")));
    out.sort();
    Ok(out)
}

/// Translates every instruction of the game's modules but the branches, calls and returns
/// (step 3's), and reports what does not translate.
fn coverage(src: &Path) -> Result<(), String> {
    use iced_x86::FlowControl;
    let mut fails: std::collections::BTreeMap<String, (usize, String)> = Default::default();
    let mut total = 0usize;
    for m in game_modules(src)? {
        let img = recomp::image::Image::from_file(read_module(src, &m)?).map_err(|e| format!("{m}: {e}"))?;
        for i in img.instructions().map_err(|e| format!("{m}: {e}"))? {
            if i.flow_control() != FlowControl::Next {
                continue;
            }
            total += 1;
            let mut a = recomp::a64::Asm::new();
            if let Err(e) = recomp::lift::Lifter::new(&mut a, recomp::state::flag::ARITH).lift(&i) {
                let f = fails.entry(format!("{:?}", i.code())).or_insert((0, format!("{i}: {}", e.0)));
                f.0 += 1;
            }
        }
    }
    let n: usize = fails.values().map(|f| f.0).sum();
    println!("{total} instructions (not control flow), {n} not translated");
    for (c, (k, ex)) in &fails {
        println!("  {k:>7} {c}: {ex}");
    }
    Ok(())
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let r = match a.first().map(String::as_str) {
        Some("inventory") if a.len() >= 2 => inventory(Path::new(&a[1]), a.get(2).map_or("eboot.bin", String::as_str)),
        Some("difftest") if a.len() >= 2 => difftest(&a[1..]),
        Some("coverage") if a.len() >= 2 => coverage(Path::new(&a[1])),
        Some("lift") if a.len() >= 2 => lift_hex(&a[1..]),
        _ => Err("usage: recomp inventory <game archive|folder|module> [module path]\n       recomp difftest <game> [--module M] [--only MNEMONIC] [--per N] [--states N] [--seed N] [--oracle PATH]".into()),
    };
    if let Err(e) = r {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

fn inventory(src: &Path, member: &str) -> Result<(), String> {
    let t = std::time::Instant::now();
    let img = recomp::image::Image::from_file(read_module(src, member)?)?;
    let inv = recomp::inventory::take(&img)?;
    print!("{}", inv.report());
    println!("(analysed in {:.2?})", t.elapsed());
    Ok(())
}

#[cfg(target_arch = "aarch64")]
fn difftest(a: &[String]) -> Result<(), String> {
    let src = Path::new(&a[0]);
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|p| a.get(p + 1)).cloned();
    let member = opt("--module").unwrap_or_else(|| "eboot.bin".into());
    let per: usize = opt("--per").and_then(|v| v.parse().ok()).unwrap_or(4);
    let states: usize = opt("--states").and_then(|v| v.parse().ok()).unwrap_or(16);
    let seed: u64 = opt("--seed").and_then(|v| v.parse().ok()).unwrap_or(0x9e37_79b9);
    let oracle = opt("--oracle").map(std::path::PathBuf::from).unwrap_or_else(|| {
        let exe = std::env::current_exe().unwrap();
        exe.parent().unwrap().parent().unwrap().join("x86_64-apple-darwin/release/recomp-oracle")
    });
    let members = if member == "all" { game_modules(src)? } else { member.split(',').map(String::from).collect() };
    let mut insns = Vec::new();
    for m in &members {
        let img = recomp::image::Image::from_file(read_module(src, m)?).map_err(|e| format!("{m}: {e}"))?;
        let n = img.instructions().map_err(|e| format!("{m}: {e}"))?;
        eprintln!("{m}: {} instructions", n.len());
        insns.extend(n);
    }
    let mut o = recomp::difftest::Oracle::spawn(&oracle).map_err(|e| format!("{}: {e}", oracle.display()))?;
    let t = std::time::Instant::now();
    let tally = recomp::difftest::run_tests(&mut o, &insns, per, states, opt("--only").as_deref(), seed);
    let (mut pass, mut fail, mut unsup, mut forms) = (0, 0, 0, 0);
    let mut rows: Vec<_> = tally.iter().collect();
    rows.sort_by_key(|(_, t)| std::cmp::Reverse((t.fail > 0, t.unsupported == 0, t.samples)));
    for (m, t) in &rows {
        pass += t.pass;
        fail += t.fail;
        unsup += t.unsupported;
        forms += t.samples;
        let status = if t.fail > 0 { "FAIL" } else if t.unsupported > 0 { "todo" } else { "ok" };
        println!("{status:4} {m:<14} samples {:>3} states {:>5} pass {:>5} fail {:>4} unsupported {:>3}", t.samples, t.states, t.pass, t.fail, t.unsupported);
        if let Some(f) = &t.first_failure {
            println!("     first failure: {}", f.trim_end().replace('\n', "\n     "));
        }
        if t.fail == 0 {
            if let Some(u) = &t.first_unsupported {
                println!("     unsupported: {u}");
            }
        }
    }
    let ok = rows.iter().filter(|(_, t)| t.fail == 0 && t.unsupported == 0).count();
    println!("mnemonics {} (all passing {ok}), forms {forms}; states pass {pass}, fail {fail}; unsupported forms {unsup} ({:.1?})", rows.len(), t.elapsed());
    Ok(())
}

#[cfg(not(target_arch = "aarch64"))]
fn difftest(_: &[String]) -> Result<(), String> {
    Err("difftest runs on arm64".into())
}

/// `recomp lift <hex bytes> [rip]`: one instruction's translation, disassembled (all flags live).
fn lift_hex(a: &[String]) -> Result<(), String> {
    let hex: String = a[0].chars().filter(|c| c.is_ascii_hexdigit()).collect();
    let bytes: Vec<u8> = (0..hex.len() / 2).map(|k| u8::from_str_radix(&hex[2 * k..2 * k + 2], 16).unwrap()).collect();
    let rip = a.get(1).and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(recomp::state::TEST_RIP);
    let i = iced_x86::Decoder::with_ip(64, &bytes, rip, iced_x86::DecoderOptions::NONE).decode();
    println!("{i}");
    let mut asm = recomp::a64::Asm::new();
    recomp::lift::Lifter::new(&mut asm, recomp::state::flag::ARITH).lift(&i).map_err(|e| e.0)?;
    asm.finish()?;
    let dir = std::env::temp_dir().join(format!("recomp-lift-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let src: Vec<String> = asm.code.iter().map(|w| format!(".inst {w:#010x}")).collect();
    std::fs::write(dir.join("l.s"), src.join("\n") + "\n").map_err(|e| e.to_string())?;
    let ok = std::process::Command::new("clang").args(["-c", "-arch", "arm64", "-x", "assembler"]).arg(dir.join("l.s")).arg("-o").arg(dir.join("l.o")).status().map_err(|e| e.to_string())?;
    if ok.success() {
        let out = std::process::Command::new("otool").args(["-tv"]).arg(dir.join("l.o")).output().map_err(|e| e.to_string())?;
        for l in String::from_utf8_lossy(&out.stdout).lines().skip(2) {
            println!("  {}", l.split_once('\t').map_or(l, |x| x.1));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
