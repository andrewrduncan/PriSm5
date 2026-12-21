//! Local-only corpus coverage. Never log shader source or compiler source excerpts.
use super::*;
use std::{
    collections::{BTreeMap, HashSet},
    path::Path,
    time::{Duration, Instant},
};

fn hex(s: &str) -> u32 {
    u32::from_str_radix(s.trim_start_matches("0x"), 16).unwrap()
}
fn field<'a>(words: &[&'a str], name: &str) -> &'a str {
    words
        .iter()
        .position(|w| *w == name)
        .map(|i| words[i + 1])
        .unwrap_or("0")
}
fn reg(words: &[&str], name: &str) -> u32 {
    hex(field(words, name))
}
fn program_at(dir: &Path, words: &[&str]) -> Program {
    let address = u64::from_str_radix(words[1].trim_start_matches("0x"), 16).unwrap();
    let bytes =
        std::fs::read(dir.join(format!("{address:012x}.bin"))).expect("captured binary missing");
    Program::new(
        &bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect::<Vec<_>>(),
    )
}
fn stage<'a>(lines: &'a [&str], name: &str) -> Option<Vec<&'a str>> {
    lines
        .iter()
        .map(|l| l.split_whitespace().collect::<Vec<_>>())
        .find(|w| w.first() == Some(&name) && w.get(2) == Some(&"rsrc1"))
}
fn users(w: &[&str]) -> u16 {
    ((reg(w, "rsrc2") >> 1) & 31) as u16
}
fn pattern(e: &str) -> String {
    // The compiler diagnostic contains source excerpts on subsequent lines.
    let first = e
        .lines()
        .find_map(|l| l.split_once("error:").map(|(_, v)| v.trim()));
    first
        .unwrap_or("Metal diagnostic")
        .chars()
        .take(180)
        .collect()
}

type Outcome = Result<(), (&'static str, String)>;

fn capture_compile_graphics(
    device: &Device,
    key: &Key,
    source: shader_msl::GraphicsMsl,
    target_error: Option<&str>,
) -> Outcome {
    if let Some(reason) = target_error {
        device
            .newLibraryWithSource_options_error(
                &NSString::from_str(&source.source),
                Some(&compile_options()),
            )
            .map_err(|e| ("MSL", pattern(&e.localizedDescription().to_string())))?;
        return Err(("pipeline", reason.into()));
    }
    compile_source(device, key, source, None)
        .map(|_| ())
        .map_err(|e| {
            if e.starts_with("graphics MSL:") {
                ("MSL", pattern(&e))
            } else {
                (
                    "pipeline",
                    e.lines()
                        .next()
                        .unwrap_or("Metal pipeline diagnostic")
                        .chars()
                        .take(180)
                        .collect(),
                )
            }
        })
}

// Metal's synchronous compiler can spend minutes on a single program.
// The optional subprocess budget keeps a coverage run moving and records
// the timeout separately from a rejected MSL or pipeline.
fn compile_with_budget(
    event: usize,
    stage: &str,
    seconds: u64,
    elapsed: &mut Option<Duration>,
) -> Outcome {
    use std::process::{Command, Stdio};
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "metal::draw::capture_coverage::des_capture",
            "--exact",
            "--ignored",
            "--nocapture",
        ])
        .env("MSL_CAPTURE_WORKER", format!("{event}/{stage}"))
        .env_remove("MSL_CAPTURE_TIMEOUT")
        .env_remove("MSL_CAPTURE_SHARD")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("start Metal compiler worker");
    let start = Instant::now();
    loop {
        if child.try_wait().expect("check compiler worker").is_some() {
            let output = child.wait_with_output().expect("read compiler outcome");
            let output = String::from_utf8_lossy(&output.stdout);
            let Some(result) = output
                .lines()
                .find_map(|line| line.strip_prefix("WORKER\t"))
            else {
                return Err(("worker error", "no compiler outcome".into()));
            };
            let (ns, result) = result.split_once('\t').expect("worker timing");
            *elapsed = Some(Duration::from_nanos(ns.parse().expect("worker timing")));
            let (kind, reason) = result.split_once('\t').unwrap_or((result, ""));
            return match kind {
                "compiled" => Ok(()),
                "MSL" => Err(("MSL", reason.into())),
                "pipeline" => Err(("pipeline", reason.into())),
                "unsupported" => Err(("unsupported", reason.into())),
                _ => Err(("worker error", "unexpected compiler outcome".into())),
            };
        }
        if start.elapsed() >= Duration::from_secs(seconds) {
            child.kill().expect("stop timed-out Metal compiler worker");
            child.wait().expect("reap worker");
            *elapsed = Some(start.elapsed());
            return Err(("timeout", format!("{}s compiler budget", seconds)));
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[derive(Default)]
struct Stats {
    counts: BTreeMap<(&'static str, &'static str), usize>,
    causes: BTreeMap<String, usize>,
    details: BTreeMap<String, usize>,
    source_bytes: BTreeMap<&'static str, Vec<usize>>,
    dispatchers: BTreeMap<&'static str, usize>,
    approximate_wave_operations: BTreeMap<&'static str, usize>,
    compiled_times: BTreeMap<&'static str, Vec<Duration>>,
    times: Vec<(Duration, Duration, &'static str, usize)>,
}
impl Stats {
    fn add(
        &mut self,
        stage: &'static str,
        result: Result<(), (&'static str, String)>,
        t: Duration,
        c: Duration,
        event: usize,
    ) {
        if std::env::var_os("MSL_CAPTURE_WORKER").is_some() {
            match result {
                Ok(()) => println!("WORKER\t{}\tcompiled", c.as_nanos()),
                Err((kind, reason)) => println!("WORKER\t{}\t{kind}\t{reason}", c.as_nanos()),
            }
            return;
        }
        let kind = match result {
            Ok(()) => "compiled",
            Err((kind, reason)) => {
                if kind != "translated" {
                    *self.causes.entry(format!("{kind}: {reason}")).or_default() += 1;
                }
                kind
            }
        };
        if kind == "compiled" {
            self.compiled_times.entry(stage).or_default().push(c);
            if stage != "graphics pair" {
                self.compiled_times.entry("programs").or_default().push(c);
            }
            println!("COMPILED_TIME\t{stage}\t{}", c.as_nanos());
        }
        *self.counts.entry((stage, kind)).or_default() += 1;
        self.times.push((t, c, stage, event));
        if self.times.len() % 100 == 0 {
            println!("progress: {} uses", self.times.len());
        }
    }
    fn note_source(&mut self, stage: &'static str, source: &str) {
        if std::env::var_os("MSL_CAPTURE_WORKER").is_some()
            && std::env::var_os("MSL_CAPTURE_TRANSLATE_ONLY").is_some()
        {
            println!(
                "worker source shape {stage}: bytes={} loops={} do_loops={} switches={} loads={} stores={} formatted_calls={}",
                source.len(),
                source.matches("while(").count(),
                source.matches("do {").count(),
                source.matches("switch(").count(),
                source.matches("load_word(").count(),
                source.matches("store_word(").count(),
                source.matches("formatted_load(").count()
            );
        }
        self.source_bytes
            .entry(stage)
            .or_default()
            .push(source.len());
        if source.contains("switch(pc)") || source.contains("switch(step)") {
            *self.dispatchers.entry(stage).or_default() += 1;
        }
    }
    fn note(&mut self, error: Option<&shader_msl::Unsupported>, code: &[u32]) {
        if std::env::var_os("MSL_CAPTURE_WORKER").is_some() {
            if let Ok(instructions) = rdna::decode_program(code) {
                let mut counts = BTreeMap::new();
                for i in &instructions {
                    *counts
                        .entry(i.base_name().unwrap_or("unknown"))
                        .or_insert(0usize) += 1;
                }
                let mut counts = counts.into_iter().collect::<Vec<_>>();
                counts.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
                println!(
                    "worker instruction counts: {} total, {:?}",
                    instructions.len(),
                    &counts[..counts.len().min(20)]
                );
            }
        }
        let Some(error) = error else { return };
        let Some(pc) = error.pc else { return };
        let Ok(instructions) = rdna::decode_program(code) else {
            return;
        };
        let Some(i) = instructions
            .iter()
            .find(|i| i.pc == pc && error.feature.ends_with(i.base_name().unwrap_or("?")))
        else {
            return;
        };
        let ext = match i.ext {
            rdna::Ext::None => "none",
            rdna::Ext::Dpp16(_) => "dpp16",
            rdna::Ext::Dpp8(..) => "dpp8",
            rdna::Ext::Sdwa(_) => "sdwa",
        };
        let detail = if error.feature.starts_with("wave64 pixel shader: s_mov") {
            format!(
                "{} dst m0={}, dst null={}, src special={}",
                error.feature,
                i.sdst() == 124,
                i.sdst() == 125,
                matches!(i.ssrc0(),100..=127|251..=253)
            )
        } else if error.feature.starts_with("wave64 pixel shader: s_load") {
            format!(
                "{} base ordinary={}, dest m0={}, dest null={}, dest vcc={}, dest exec={}",
                error.feature,
                i.smem_sbase() < 100,
                i.sdst() == 124,
                i.sdst() == 125,
                matches!(i.sdst(), 106..=107),
                matches!(i.sdst(), 126..=127)
            )
        } else if i.enc == rdna::Enc::Exp {
            format!(
                "export target={} enable={} compressed={}",
                i.exp_target(),
                i.exp_en(),
                i.exp_compr()
            )
        } else if i.enc == rdna::Enc::Mimg {
            format!(
                "{} dim={} a16={} d16={} tfe/lwe={}",
                error.feature,
                i.mimg_dim(),
                i.mimg_a16(),
                i.mimg_d16(),
                i.mimg_tfe_lwe()
            )
        } else {
            format!("{} extension={ext}", error.feature)
        };
        *self.details.entry(detail).or_default() += 1;
    }
    fn print(&mut self) {
        for (stage, sizes) in &mut self.source_bytes {
            sizes.sort_unstable();
            let n = sizes.len();
            println!(
                "MSL source bytes {stage}: n={n} median={} p90={} max={} dispatchers={}",
                sizes[(n - 1) / 2],
                sizes[(n * 9).div_ceil(10) - 1],
                sizes[n - 1],
                self.dispatchers.get(stage).copied().unwrap_or(0)
            );
        }
        for (stage, times) in &mut self.compiled_times {
            times.sort_unstable();
            let n = times.len();
            println!(
                "compile distribution {stage}: n={n} median={:?} p90={:?} max={:?}",
                times[(n - 1) / 2],
                times[(n * 9).div_ceil(10) - 1],
                times[n - 1]
            );
        }
        println!(
            "approximate wave operations: {:?}",
            self.approximate_wave_operations
        );
        println!("stage/outcome: {:?}", self.counts);
        let mut totals = BTreeMap::new();
        for (&(stage, kind), &n) in &self.counts {
            if stage != "graphics pair" {
                *totals.entry(kind).or_insert(0usize) += n;
            }
        }
        println!("program totals: {:?}", totals);
        let mut details: Vec<_> = self.details.iter().collect();
        details.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
        println!(
            "instruction detail: {:?}",
            details.into_iter().take(15).collect::<Vec<_>>()
        );
        println!("cause counts: {:?}", self.causes);
        let mut causes: Vec<_> = self.causes.iter().collect();
        causes.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
        for (reason, n) in causes.into_iter().take(25) {
            println!("{n:5} {reason}");
        }
        println!(
            "translation total {:?}; compilation total {:?}",
            self.times.iter().map(|x| x.0).sum::<Duration>(),
            self.times.iter().map(|x| x.1).sum::<Duration>()
        );
        for index in 0..2 {
            self.times
                .sort_by_key(|x| std::cmp::Reverse(if index == 0 { x.0 } else { x.1 }));
            println!(
                "worst {} (translation, compile, stage, event): {:?}",
                if index == 0 {
                    "translation"
                } else {
                    "compilation"
                },
                &self.times[..10.min(self.times.len())]
            );
        }
    }
}
enum ArchiveJob {
    Compute(Program, Launch, shader_msl::Msl),
    Graphics(Key, shader_msl::GraphicsMsl),
}

impl ArchiveJob {
    fn library(&self) -> (String, &str) {
        match self {
            Self::Compute(program, launch, msl) => (
                archive::key(&(&*program.words, launch, false), &msl.source),
                &msl.source,
            ),
            Self::Graphics(key, msl) => (archive::key(key, &msl.source), &msl.source),
        }
    }
    fn reopen(&self, device: &Device, archive: &mut archive::Archive) -> bool {
        match self {
            Self::Compute(program, launch, _) => {
                archived_compute(device, program, launch, false, archive).is_some()
            }
            Self::Graphics(key, _) => archived_graphics(device, key, archive).is_some(),
        }
    }
    fn build(&self, device: &Device, archive: &mut archive::Archive) -> bool {
        match self {
            Self::Compute(program, launch, msl) => compile_compute(
                device,
                program,
                launch,
                false,
                shader_msl::Msl {
                    source: msl.source.clone(),
                    entry: msl.entry,
                    simd_width: msl.simd_width,
                    scratch_bytes_per_lane: msl.scratch_bytes_per_lane,
                    images: msl.images.clone(),
                    lds_bytes: msl.lds_bytes,
                    wave_width: msl.wave_width,
                },
                Some(archive),
            )
            .is_ok(),
            Self::Graphics(key, msl) => compile_source(
                device,
                key,
                shader_msl::GraphicsMsl {
                    source: msl.source.clone(),
                    mesh_images: msl.mesh_images.clone(),
                    fragment_images: msl.fragment_images.clone(),
                    approximate_wave_operations: msl.approximate_wave_operations,
                },
                Some(archive),
            )
            .is_ok(),
        }
    }
}

fn build_archive(device: &Device, jobs: &[ArchiveJob], root: std::path::PathBuf) {
    let start = Instant::now();
    let mut archive = archive::Archive::open(device, root.clone()).expect("archive directory");
    let dir = archive.dir.clone();
    let mut seen = HashSet::new();
    let jobs: Vec<_> = jobs
        .iter()
        .filter(|job| seen.insert(job.library().0))
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let failures = std::sync::atomic::AtomicUsize::new(0);
    use std::sync::atomic::Ordering::Relaxed;
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().unwrap().get() {
            scope.spawn(|| {
                let device = MTLCreateSystemDefaultDevice().unwrap();
                while let Some(job) = jobs.get(next.fetch_add(1, Relaxed)) {
                    autoreleasepool(|_| {
                        let (id, source) = job.library();
                        if archive::Archive::library_at(&dir, &device, &id, source).is_none() {
                            failures.fetch_add(1, Relaxed);
                        }
                    });
                }
            });
        }
    });
    println!(
        "offline libraries: {} failures of {}, elapsed {:?}",
        failures.load(Relaxed),
        jobs.len(),
        start.elapsed()
    );
    let mut built = 0;
    for (index, job) in jobs.iter().enumerate() {
        if autoreleasepool(|_| job.build(device, &mut archive)) {
            built += 1;
        }
        if (index + 1) % 100 == 0 {
            println!(
                "archive progress: {}/{}, {} successful",
                index + 1,
                jobs.len(),
                built
            );
        }
    }
    drop(archive);
    println!(
        "archive build: {built}/{} pipelines, elapsed {:?}, archive bytes {}",
        jobs.len(),
        start.elapsed(),
        std::fs::metadata(dir.join("pipelines.metalarc")).map_or(0, |m| m.len())
    );
    let mut archive = archive::Archive::open(device, root).unwrap();
    archive.strict = true;
    let mut times = Vec::new();
    for job in &jobs {
        let started = Instant::now();
        if autoreleasepool(|_| job.reopen(device, &mut archive)) {
            times.push(started.elapsed());
        }
    }
    times.sort_unstable();
    let n = times.len();
    if n != 0 {
        println!(
            "indexed archive reopen: {n}/{} pipelines, median {:?}, p90 {:?}, max {:?}",
            jobs.len(),
            times[(n - 1) / 2],
            times[(n * 9).div_ceil(10) - 1],
            times[n - 1]
        );
    }
}

#[test]
#[ignore = "requires local DeS capture and Metal GPU"]
fn des_capture() {
    let root = std::path::PathBuf::from(std::env::var_os("HOME").unwrap())
        .join(".cache/PriSm5/des-capture");
    let Ok(text) = std::fs::read_to_string(root.join("capture-2600.txt")) else {
        println!("capture absent");
        return;
    };
    let dir = root.join("shaders");
    if !dir.is_dir() {
        println!("shader directory absent");
        return;
    }
    let device = MTLCreateSystemDefaultDevice().expect("Metal GPU");
    let worker = std::env::var("MSL_CAPTURE_WORKER").ok();
    let worker = worker.as_deref().map(|value| {
        let (event, stage) = value.split_once('/').unwrap();
        (event.parse::<usize>().unwrap(), stage)
    });
    let budget = std::env::var("MSL_CAPTURE_TIMEOUT")
        .ok()
        .map(|v| v.parse::<u64>().unwrap());
    let shard = std::env::var("MSL_CAPTURE_SHARD").ok();
    let (shard_index, shard_count) = shard
        .as_deref()
        .map(|v| {
            let (index, count) = v.split_once('/').unwrap();
            (
                index.parse::<usize>().unwrap(),
                count.parse::<usize>().unwrap(),
            )
        })
        .unwrap_or((0, 1));
    assert!(shard_count > 0 && shard_index < shard_count);
    let mut stats = Stats::default();
    let archive_root = std::env::var_os("MSL_CAPTURE_ARCHIVE").map(std::path::PathBuf::from);
    if let Some(path) = &archive_root {
        let cache = std::path::PathBuf::from(std::env::var_os("HOME").unwrap())
            .join("Library/Caches/PriSm5");
        // Captured titles must never write shader-derived files to the checkout.
        assert!(
            path.is_absolute()
                && !path
                    .components()
                    .any(|c| c == std::path::Component::ParentDir)
                && (path.starts_with(&cache) || path.starts_with(std::env::temp_dir())),
            "capture archive path must be in the local title cache or temporary test directory"
        );
        let ancestor = path.ancestors().find(|p| p.exists()).unwrap();
        let ancestor = ancestor.canonicalize().unwrap();
        let cache_parent = cache
            .ancestors()
            .find(|p| p.exists())
            .unwrap()
            .canonicalize()
            .unwrap();
        let tmp = std::env::temp_dir().canonicalize().unwrap();
        assert!(
            ancestor.starts_with(cache_parent) || ancestor.starts_with(tmp),
            "capture archive path traverses a symlink outside the local cache"
        );
    }
    let admission_only = std::env::var_os("MSL_CAPTURE_ADMISSION_ONLY").is_some();
    let mut admission = BTreeMap::new();
    let mut admission_samplers = HashMap::new();
    let mut jobs = Vec::new();
    let translate_only = std::env::var_os("MSL_CAPTURE_TRANSLATE_ONLY").is_some();
    let mut compute_seen = HashSet::new();
    let mut graphics_seen = HashSet::new();
    let mut stage_seen = HashSet::new();
    let mut lines: Vec<&str> = Vec::new();
    let mut event = 0;
    for line in text.lines().chain(std::iter::once("draw end")) {
        if line.starts_with("draw ") || line.starts_with("dispatch ") {
            if lines.first().is_some_and(|line| line.starts_with("draw ") || line.starts_with("dispatch ")) {
                autoreleasepool(|_| {
                    if worker.is_some_and(|(e, _)| e != event) {
                        return;
                    }
                    let header: Vec<_> = lines[0].split_whitespace().collect();
                    if worker.is_none() && archive_root.is_none() && event % shard_count == shard_index {
                        let kind = header[0];
                        *admission.entry((kind, "events".into())).or_insert(0usize) += 1;
                        let reasons = capture_admission(&device, &lines, &mut admission_samplers);
                        if reasons.is_empty() {
                            *admission.entry((kind, "descriptor and target checks passed".into())).or_default() += 1;
                        }
                        for reason in reasons {
                            *admission.entry((kind, reason)).or_default() += 1;
                        }
                    }
                    if admission_only {
                        return;
                    }
                    if header[0] == "dispatch" {
                        let Some(cs) = stage(&lines, "cs") else {
                            return;
                        };
                        let program = program_at(&dir, &cs);
                        let threads: Vec<u32> = field(&header, "threads")
                            .split('x')
                            .map(|s| s.parse().unwrap())
                            .collect();
                        let launch = Launch {
                            user_sgprs: users(&cs),
                            rsrc1: reg(&cs, "rsrc1"),
                            rsrc2: reg(&cs, "rsrc2"),
                            threads: threads.try_into().unwrap(),
                            wave64: reg(&header, "initiator") & 0x8000 == 0,
                        };
                        if !compute_seen.insert((cs[1].to_string(), launch)) {
                            return;
                        }
                        if event % shard_count != shard_index {
                            return;
                        }
                        let start = Instant::now();
                        let source = shader_msl::translate_dispatch(&program.words, &launch);
                        if shader_msl::per_lane_dispatch(&program.words) {
                            let source = &source.as_ref().expect("per-lane capture translates").source;
                            let kernel = source.split_once("kernel void rdna_main").unwrap().1;
                            assert!(!kernel.contains("wave_pcs") && !kernel.contains("exchange"));
                        }
                        let t = start.elapsed();
                        if let Ok(s) = &source {
                            stats.note_source("compute", &s.source);
                        }
                        if translate_only {
                            stats.note(source.as_ref().err(), &program.words);
                            if let Some(err) = source
                                .as_ref()
                                .err()
                                .filter(|e| e.feature == "dynamic image descriptor table")
                            {
                                if let Ok(code) = rdna::decode_program(&program.words) {
                                    let plan = rdna::analysis::analyze(&code, launch.user_sgprs, 0);
                                    if let Some(&(r, _)) =
                                        err.pc.as_ref().and_then(|pc| plan.inst_res.get(pc))
                                    {
                                        let res = &plan.resources[r];
                                        let detail = format!(
                                            "table kind={:?} words={} extent={} picked={} known_count={}",
                                            res.kind,
                                            res.dwords.len(),
                                            res.extent.is_some(),
                                            res.table.is_some_and(|pc| plan
                                                .table_picks
                                                .contains_key(&pc)),
                                            res.layout.count.is_some()
                                        );
                                        *stats.details.entry(detail).or_default() += 1;
                                    }
                                }
                            }
                        }
                        if archive_root.is_some() {
                            if let Ok(msl) = source {
                                jobs.push(ArchiveJob::Compute(program, launch, msl));
                            }
                            return;
                        }
                        let start = Instant::now();
                        let mut compile_elapsed = None;
                        let result =
                            source
                                .map_err(|e| ("unsupported", e.feature))
                                .and_then(|source| {
                                    if translate_only {
                                        return Err(("translated", "translation-only run".into()));
                                    }
                                    if let Some(seconds) = budget {
                                        return compile_with_budget(
                                            event,
                                            "compute",
                                            seconds,
                                            &mut compile_elapsed,
                                        );
                                    }
                                    let opts = compile_options();
                                    let library = device
                                        .newLibraryWithSource_options_error(
                                            &NSString::from_str(&source.source),
                                            Some(&opts),
                                        )
                                        .map_err(|e| {
                                            ("MSL", pattern(&e.localizedDescription().to_string()))
                                        })?;
                                    let f = library
                                        .newFunctionWithName(&NSString::from_str(source.entry))
                                        .ok_or(("pipeline", "missing entry".into()))?;
                                    let p = device
                                        .newComputePipelineStateWithFunction_error(&f)
                                        .map_err(|e| {
                                            (
                                                "pipeline",
                                                pattern(&e.localizedDescription().to_string()),
                                            )
                                        })?;
                                    if p.threadExecutionWidth() != source.simd_width as usize {
                                        return Err(("pipeline", "SIMD width".into()));
                                    }
                                    Ok(())
                                });
                        stats.add(
                            "compute",
                            result,
                            t,
                            compile_elapsed.unwrap_or_else(|| start.elapsed()),
                            event,
                        );
                    } else {
                        let Some(gs) = stage(&lines, "es") else {
                            return;
                        };
                        let ps = stage(&lines, "ps");
                        let find = |prefix: &str| {
                            lines
                                .iter()
                                .find(|l| l.trim_start().starts_with(prefix))
                                .map(|l| l.split_whitespace().collect::<Vec<_>>())
                                .unwrap_or_default()
                        };
                        let viewport = find("viewport ");
                        let input = find("ps_in_control ");
                        let state = find("state ");
                        let depth_line = find("depth 0x");
                        let mut regs = BTreeMap::new();
                        for i in 0..8u32 {
                            let cb = find(&format!("cb{i} "));
                            if cb.is_empty() {
                                continue;
                            }
                            regs.insert(
                                0x28c70 + i * 0x3c,
                                reg(&cb, "info") & !((1 << 28) | (1 << 13)),
                            );
                        }
                        let mut formats = [MTLPixelFormat::Invalid; 8];
                        let mut classes = [0; 8];
                        let mut permutations = [[0, 1, 2, 3]; 8];
                        let mut target_error = None;
                        for i in 0..8 {
                            match color(&|a| *regs.get(&a).unwrap_or(&0), i as u32) {
                                Ok(Some(t)) => {
                                    formats[i] = t.format;
                                    classes[i] = t.class;
                                    permutations[i] = t.permutation;
                                }
                                Ok(None) => {}
                                Err(e) => {
                                    target_error.get_or_insert(e);
                                }
                            }
                        }
                        let mut blends = [0; 8];
                        for word in state
                            .iter()
                            .skip_while(|w| **w != "blend")
                            .skip(1)
                            .take_while(|w| **w != "blend_color")
                        {
                            if let Some((i, b)) = word.trim_matches(['[', ']']).split_once(':') {
                                blends[i.parse::<usize>().unwrap()] = hex(b);
                            }
                        }
                        let guest_mask = reg(&state, "target_mask") & reg(&viewport, "shader_mask");
                        let masks =
                            permutations
                                .iter()
                                .enumerate()
                                .fold(0u32, |mask, (i, permutation)| {
                                    permutation.iter().enumerate().fold(
                                        mask,
                                        |mask, (channel, src)| {
                                            mask | (((guest_mask >> (4 * i + *src as usize)) & 1)
                                                << (4 * i + channel))
                                        },
                                    )
                                });
                        let stages = reg(&header, "stages");
                        let wave = if stages & (1 << 22) == 0 { 64 } else { 32 };
                        let configured = reg(&header, "ge_cntl") & 511;
                        let configured = if configured >= 3 { configured } else { wave };
                        let group = if reg(&header, "prim") & 63 == 4 {
                            configured / 3 * 3
                        } else {
                            configured
                        };
                        let mesh_threads = group.div_ceil(wave) * wave;
                        let psi = field(&viewport, "ps_input")
                            .split('/')
                            .map(hex)
                            .collect::<Vec<_>>();
                        let control = reg(&input, "ps_in_control");
                        let inputs = input
                            .iter()
                            .skip_while(|w| **w != "input_cntl")
                            .skip(1)
                            .take_while(|w| !w.starts_with("z_format"))
                            .filter_map(|w| {
                                let w = w.trim_matches(['[', ']']);
                                (!w.is_empty()).then(|| hex(w))
                            })
                            .collect();
                        let vte = reg(&state, "vte");
                        let spec = Graphics {
                            gs_user_sgprs: users(&gs),
                            gs_wave64: wave == 64,
                            mesh_threads,
                            ps_user_sgprs: ps.as_ref().map_or(0, |w| users(w)),
                            ps_wave64: control & (1 << 15) == 0,
                            gs_lds_bytes: ((reg(&gs, "rsrc2") >> 19) & 255) * 512,
                            ps_input_addr: *psi.get(1).unwrap_or(&0),
                            ps_input_ena: psi[0],
                            ps_inputs: inputs,
                            color_formats: std::array::from_fn(|i| {
                                if formats[i] != MTLPixelFormat::Invalid {
                                    ((reg(&viewport, "col_format") >> (4 * i)) & 15) as u8
                                } else {
                                    0
                                }
                            }),
                            color_classes: classes,
                            color_permutations: permutations,
                            depth_export: reg(&input, "z_format") != 0,
                            flip_x: viewport.get(2).is_some_and(|w| w.starts_with("(-")),
                            flip_y: viewport.get(3).is_some_and(|w| !w.starts_with('-')),
                            gl_depth: reg(&state, "clip") & (1 << 19) == 0,
                            screen_position: vte & 15 == 0,
                            raw_xy: vte & (1 << 8) != 0,
                            raw_z: vte & (1 << 9) != 0,
                        };
                        let key = Key {
                            vertex: false,
                            rectangles: false,
                            gs: program_at(&dir, &gs),
                            ps: ps
                                .as_ref()
                                .map_or_else(|| Program::new(&[]), |w| program_at(&dir, w)),
                            shader: spec,
                            formats,
                            depth: match reg(&depth_line, "z_info") & 3 {
                                1 => MTLPixelFormat::Depth16Unorm,
                                3 => MTLPixelFormat::Depth32Float,
                                _ => MTLPixelFormat::Invalid,
                            },
                            stencil: MTLPixelFormat::Invalid,
                            blends,
                            masks,
                        };
                        if !graphics_seen.insert((
                            gs[1].to_string(),
                            ps.as_ref().map(|w| w[1].to_string()),
                            key.clone(),
                            target_error.clone(),
                        )) {
                            return;
                        }
                        for (stage, address) in [
                            ("mesh", Some(gs[1])),
                            ("fragment", ps.as_ref().map(|w| w[1])),
                        ] {
                            if archive_root.is_some() {
                                continue;
                            }
                            let Some(address) = address else { continue };
                            if !stage_seen.insert((stage, address.to_string())) {
                                continue;
                            }
                            if event % shard_count != shard_index
                                || worker.is_some_and(|(_, s)| s != stage)
                            {
                                continue;
                            }
                            let mut probe = key.clone();
                            if stage == "mesh" {
                                probe.ps = Program::new(&[]);
                            } else {
                                probe.gs = Program::new(&[]);
                            }
                            let start = Instant::now();
                            let source = shader_msl::translate_graphics(
                                &probe.gs.words,
                                &probe.ps.words,
                                &probe.shader,
                            );
                            let t = start.elapsed();
                            if let Ok(s) = &source {
                                stats.note_source(stage, &s.source);
                                *stats.approximate_wave_operations.entry(stage).or_default() +=
                                    s.approximate_wave_operations;
                            }
                            if translate_only {
                                if source.as_ref().err().is_some_and(|e| e.feature.contains("export target")) {
                                    let vs_out = reg(&state, "vs_out");
                                    let x = rdna::translate::clip_bits(vs_out);
                                    *stats
                                        .details
                                        .entry(format!(
                                            "export clip_count={} cull_count={} misc={}",
                                            (x >> 8 & 255).count_ones(),
                                            (x >> 16 & 255).count_ones(),
                                            vs_out & (1 << 21) != 0
                                        ))
                                        .or_default() += 1;
                                }
                                stats.note(
                                    source.as_ref().err(),
                                    if stage == "mesh" {
                                        &probe.gs.words
                                    } else {
                                        &probe.ps.words
                                    },
                                );
                            }
                            let start = Instant::now();
                            let mut compile_elapsed = None;
                            let result =
                                source
                                    .map_err(|e| ("unsupported", e.feature))
                                    .and_then(|s| {
                                        if translate_only {
                                            return Err((
                                                "translated",
                                                "translation-only run".into(),
                                            ));
                                        }
                                        if let Some(seconds) = budget {
                                            return compile_with_budget(
                                                event,
                                                stage,
                                                seconds,
                                                &mut compile_elapsed,
                                            );
                                        }
                                        capture_compile_graphics(
                                            &device,
                                            &probe,
                                            s,
                                            target_error.as_deref(),
                                        )
                                    });
                            stats.add(
                                stage,
                                result,
                                t,
                                compile_elapsed.unwrap_or_else(|| start.elapsed()),
                                event,
                            );
                        }
                        if event % shard_count != shard_index
                            || worker.is_some_and(|(_, s)| s != "graphics pair")
                        {
                            return;
                        }
                        let start = Instant::now();
                        let source = shader_msl::translate_graphics(
                            &key.gs.words,
                            &key.ps.words,
                            &key.shader,
                        );
                        let t = start.elapsed();
                        if let Ok(s) = &source {
                            stats.note_source("graphics pair", &s.source);
                            *stats
                                .approximate_wave_operations
                                .entry("graphics pair")
                                .or_default() += s.approximate_wave_operations;
                        }
                        if archive_root.is_some() {
                            if target_error.is_none() {
                                if let Ok(msl) = source {
                                    jobs.push(ArchiveJob::Graphics(key, msl));
                                }
                            }
                            return;
                        }
                        let start = Instant::now();
                        let mut compile_elapsed = None;
                        let result = source
                            .map_err(|e| ("unsupported", e.feature))
                            .and_then(|s| {
                                if translate_only {
                                    return Err(("translated", "translation-only run".into()));
                                }
                                if let Some(seconds) = budget {
                                    return compile_with_budget(
                                        event,
                                        "graphics pair",
                                        seconds,
                                        &mut compile_elapsed,
                                    );
                                }
                                capture_compile_graphics(&device, &key, s, target_error.as_deref())
                            });
                        stats.add(
                            "graphics pair",
                            result,
                            t,
                            compile_elapsed.unwrap_or_else(|| start.elapsed()),
                            event,
                        );
                    }
                });
            }
            if worker.is_some_and(|(e, _)| e == event) {
                return;
            }
            lines.clear();
            event += 1;
        }
        lines.push(line);
    }
    if let Some(root) = archive_root {
        build_archive(&device, &jobs, root);
    } else {
        if !admission_only {
            stats.print();
        }
        for ((kind, reason), count) in admission {
            println!("admission {kind} {count:6} {reason}");
        }
    }
}

// The capture contains descriptors and register snapshots, but no mapping table,
// metadata contents, or GPU-produced descriptor updates. Validate the recorded
// state without creating guest allocations or replaying work.
fn capture_admission(
    device: &Device,
    lines: &[&str],
    samplers: &mut HashMap<[u32; 4], Result<(), String>>,
) -> HashSet<String> {
    let header: Vec<_> = lines[0].split_whitespace().collect();
    let mut reasons = HashSet::new();
    let mut target_ranges: Vec<Range<u64>> = Vec::new();
    if header[0] == "draw" {
        let mut regs = BTreeMap::new();
        let mut active = 0;
        for line in lines.iter().skip(1) {
            let line = line.trim_start();
            let w: Vec<_> = line.split_whitespace().collect();
            let Some(name) = w.first() else { continue };
            if let Some(n) = name.strip_prefix("cb").and_then(|n| n.parse::<u32>().ok()) {
                let base = 0x28c60 + n * 0x3c;
                let (width, height) = w[8].split_once('x').unwrap();
                let width: u32 = width.parse().unwrap();
                let height: u32 = height.parse().unwrap();
                let cmask = u64::from_str_radix(field(&w, "cmask").trim_start_matches("0x"), 16).unwrap();
                let view = reg(&w, "view");
                let address = u64::from_str_radix(w[1].trim_start_matches("0x"), 16).unwrap();
                let dcc = u64::from_str_radix(field(&w, "dcc").trim_start_matches("0x"), 16).unwrap();
                let sw = field(&w, "sw_mode").parse::<u32>().unwrap();
                let ty = field(&w, "type").parse::<u32>().unwrap();
                regs.extend([
                    (base, (address >> 8) as u32),
                    (base + 0xc, view),
                    (base + 0x10, reg(&w, "info")),
                    (base + 0x14, reg(&w, "attrib")),
                    (base + 0x18, reg(&w, "ctl")),
                    (base + 0x1c, (cmask >> 8) as u32),
                    (base + 0x34, (dcc >> 8) as u32),
                    (0x28e40 + n * 4, (address >> 40) as u32),
                    (0x28ea0 + n * 4, (dcc >> 40) as u32),
                    (0x28e60 + n * 4, (cmask >> 40) as u32),
                    (0x28ec0 + n * 4, ((width - 1) << 14) | (height - 1)),
                    // The dump omits the two ATTRIB3 alignment fields.
                    // Validate the surrounding geometry and flag metadata
                    // separately instead of treating it as expanded.
                    (0x28ee0 + n * 4, ((view >> 13) & 0x1fff) | (sw << 14) | (ty << 24) | (1 << 27)),
                ]);
            } else if *name == "state" {
                regs.extend([
                    (0x28000, reg(&w, "db_render")),
                    (0x2881c, reg(&w, "vs_out")),
                    (0x28800, reg(&w, "depth_ctl")),
                    (0x2880c, reg(&w, "db_shader")),
                    (0x28238, reg(&w, "target_mask")),
                    (0x28be0, reg(&w, "aa")),
                ]);
                active = reg(&w, "target_mask");
            } else if *name == "viewport" {
                regs.insert(0x2823c, reg(&w, "shader_mask"));
            } else if *name == "ps_in_control" {
                regs.insert(0x28710, reg(&w, "z_format"));
            } else if *name == "depth" && w.get(1).is_some_and(|s| s.starts_with("0x")) {
                let address = |value: &str| u64::from_str_radix(value.trim_start_matches("0x"), 16).unwrap();
                let depth = address(w[1]);
                let stencil = address(field(&w, "stencil"));
                // The capture has the read bases only. Check overlap at the
                // recorded addresses, using the same base for the omitted write side.
                regs.extend([
                    (0x28040, reg(&w, "z_info")),
                    (0x28044, reg(&w, "s_info")),
                    (0x2801c, reg(&w, "size")),
                    (0x28048, (depth >> 8) as u32),
                    (0x28050, (depth >> 8) as u32),
                    (0x2804c, (stencil >> 8) as u32),
                    (0x28054, (stencil >> 8) as u32),
                    (0x2806c, (stencil >> 40) as u32),
                    (0x28074, (stencil >> 40) as u32),
                ]);
            }
        }
        let ctx = |reg| regs.get(&reg).copied().unwrap_or(0);
        let mut check = |target: Result<Option<Target>, String>| {
            let result = target.and_then(|t| {
                let Some(t) = t else { return Ok(()) };
                let layout = target_layout(t)?;
                let range = t.range(&layout);
                if range.start != 0 {
                    if target_ranges.iter().any(|old| overlaps(old, &range)) {
                        return Err("overlapping render targets".into());
                    }
                    target_ranges.push(range);
                }
                if t.dcc.is_some() {
                    return Err("DCC render target metadata unavailable in capture".into());
                }
                Ok(())
            });
            if let Err(reason) = result {
                reasons.insert(reason);
            }
        };
        for i in 0..8 {
            if (active & ctx(0x2823c)) >> (i * 4) & 15 != 0 {
                check(color(&ctx, i));
            }
        }
        if ctx(0x28800) & 0xe != 0 || ctx(0x2880c) & 1 != 0 {
            check(depth(&ctx));
        }
        if ctx(0x28800) & 1 != 0 {
            check(stencil(&ctx));
        }
        if ctx(0x28040) & (1 << 29) != 0 && (ctx(0x28800) & 15 != 0 || ctx(0x2880c) & 1 != 0) {
            reasons.insert("HTILE metadata unavailable in capture".into());
        }
        if ctx(0x28000) & 3 != 0 {
            reasons.insert("depth/stencil clear control".into());
        }
        if ctx(0x2880c) & 4 != 0 {
            reasons.insert("sample mask shader export".into());
        }
        if !matches!(ctx(0x28710) & 15, 0 | 1 | 2 | 9) {
            reasons.insert("unsupported depth/stencil export format".into());
        }
        if rdna::translate::clip_bits(ctx(0x2881c)) != 0 || ctx(0x2881c) & 0x0e1b_0000 != 0 {
            reasons.insert("vertex clip, cull, or position side outputs".into());
        }
        if ctx(0x28be0) & 7 != 0 {
            reasons.insert("MSAA".into());
        }
    }
    let mut images: Vec<([u32; 8], bool, bool, Vec<image::ImagePart>)> = Vec::new();
    for line in lines.iter().skip(1) {
        if let Some((info, words)) = line.split_once(" T# ").and_then(|(_, l)| l.split_once(" [")) {
            let t: [u32; 8] = words
                .trim_end_matches(']')
                .split_whitespace()
                .map(hex)
                .collect::<Vec<_>>()
                .try_into()
                .expect("captured T# words");
            // The printed view type is available even when the shader's
            // descriptor provenance cannot be reconstructed from the dump.
            let dim = match t[3] >> 28 {
                8 => 0,
                9 => 1,
                10 => 2,
                11 => 3,
                12 => 4,
                13 => 5,
                _ => u32::MAX,
            };
            let written = info.split_whitespace().any(|w| matches!(w, "w" | "rw"));
            match image::image_view(device, t, dim, written, false) {
                Err(reason) => { reasons.insert(reason); }
                Ok(view) => {
                    if t[6] & (1 << 21) != 0 {
                        reasons.insert("DCC image metadata unavailable in capture".into());
                    }
                    let ranges = view.subresources();
                    let staging = view.needs_staging(device, view.address);
                    if (written || !staging)
                        && target_ranges.iter().any(|target| ranges.iter().any(|part| overlaps(target, &part.bytes))) {
                        reasons.insert("render target image feedback".into());
                    }
                    let identity = image::texture_words(t);
                    for (old_t, old_written, old_staging, old_ranges) in &images {
                        if *old_t != identity && (written || *old_written) && (staging || *old_staging)
                            && old_ranges.iter().any(|a| ranges.iter().any(|b| a.overlaps(b)))
                        {
                            reasons.insert("overlapping private image views".into());
                        }
                    }
                    images.push((identity, written, staging, ranges));
                }
            }
        }
        if let Some((_, words)) = line.split_once(" S# ") {
            let s: [u32; 4] = words.split_whitespace().take(4).map(hex)
                .collect::<Vec<_>>().try_into().expect("captured S# words");
            if let Err(reason) = samplers.entry(s).or_insert_with(|| image::make_samplers(device, s, false).map(|_| ())) {
                reasons.insert(reason.clone());
            }
        }
    }
    reasons
}


fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}
