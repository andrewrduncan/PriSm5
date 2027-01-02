//! Shared recipes contain declarative build inputs only. All code comes from this
//! player's supplied shader files, created objects, or authorized local code store.
pub(crate) mod loading;
pub(crate) mod reconcile;
pub(crate) mod guard;
use super::*;
use dsconfig::shader_recipes as wire;
use rdna::analysis::{GpuLoads, Plan, ResKind};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{self, Read},
    path::Path,
};

const MAX_CODE_FILE: u64 = 256 << 20;
const MAX_STORES: usize = 32;

#[derive(Default, Debug)]
pub(crate) struct ExportReport {
    pub stores: usize,
    pub source_rows: usize,
    pub code_programs: usize,
    pub compute: usize,
    pub graphics: usize,
    pub prepared_only: usize,
    pub unproven_use: usize,
    pub missing_code: usize,
    pub incompatible: usize,
    pub malformed: usize,
    pub bytes: usize,
    pub omissions: BTreeMap<String,usize>,
}

fn read_file(path: &Path, limit: u64) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(limit + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "shader input size limit",
        ));
    }
    Ok(bytes)
}

fn dimension(d: ImageDim) -> u8 {
    match d {
        ImageDim::D1 => 0,
        ImageDim::D2 => 1,
        ImageDim::D3 => 2,
        ImageDim::Cube => 3,
        ImageDim::D1Array => 4,
        ImageDim::D2Array => 5,
        ImageDim::D2Msaa => 6,
        ImageDim::D2MsaaArray => 7,
        ImageDim::CubeArray => 8,
        ImageDim::D3OrD2 => 9,
    }
}
fn class(c: NumClass) -> u8 {
    match c {
        NumClass::Float => 0,
        NumClass::Sint => 1,
        NumClass::Uint => 2,
    }
}
fn resource(r: &ResSpec, kind: ResKind, paged: bool) -> Option<wire::Resource> {
    if paged && kind != ResKind::Buffer {
        return None;
    }
    Some(match r {
        ResSpec::Buffer { format, dst_sel } if kind == ResKind::Buffer => wire::Resource::Buffer {
            format: if *format == rdna::translate::FORMAT_RT {
                wire::BufferFormat::Runtime
            } else {
                wire::BufferFormat::Fixed(*format)
            },
            selectors: *dst_sel,
            paged,
        },
        ResSpec::Image {
            dim,
            class: c,
            depth,
            order,
        } if matches!(
            kind,
            ResKind::Image | ResKind::ImageTable | ResKind::RuntimeImage
        ) =>
        {
            wire::Resource::Image {
                dimension: dimension(*dim),
                class: class(*c),
                depth: *depth,
                order: *order,
            }
        }
        // A resident table has a different shader ABI from an ordinary image
        // table. Version one's image metadata cannot distinguish that ABI.
        // Count it as incompatible instead of exporting an ambiguous recipe.
        ResSpec::Sampler | ResSpec::TexelSampler if kind == ResKind::Sampler => {
            wire::Resource::Sampler {
                unnormalized: matches!(r, ResSpec::TexelSampler),
            }
        }
        ResSpec::Global if kind == ResKind::Global => wire::Resource::Global,
        _ => return None,
    })
}

/// What a version holds for a resource nothing is bound for.
const NOTHING_BOUND: ResSpec = ResSpec::Buffer { format: 0, dst_sel: 0 };
/// A base the program computes itself: its accesses take the guest page table, no instruction names
/// the resource and nothing is bound for it (`rdna::analysis`). Any analysis of the program finds it
/// by itself, so a list leaves it out.
fn placeholder(r: &rdna::analysis::Resource) -> bool {
    r.kind == ResKind::Buffer && r.runtime && !r.written
}

/// `Spec::gpu_res` where only holes in the title's memory set it (`gpu::holes`). None: the version
/// also reads on the GPU what this machine's own settings chose (batched draws, chains of loads),
/// which a list can't say.
fn paged_by_holes(s: &Spec) -> Option<u64> {
    (s.gpu_loads == 0 && !s.pt_linear && !(s.batched && s.gpu_res != 0)).then_some(s.gpu_res)
}

fn anchored_checked(plan: &Plan, resources: &[ResSpec], paged: u64) -> Result<Vec<wire::Binding>, &'static str> {
    if !plan.errors.is_empty() { return Err("analysis_errors"); }
    if plan.resources.len() != resources.len() { return Err("resource_count"); }
    if paged & !crate::gpu::holes::fitting(plan.resources.iter().map(crate::gpu::holes::fits)) != 0 { return Err("paged_resource"); }
    let mut sites = vec![Vec::new(); resources.len()];
    for (&pc, &(r, sampler)) in &plan.inst_res {
        sites.get_mut(r).ok_or("resource_index")?.push(wire::Site { pc, sampler: false });
        if let Some(r) = sampler {
            sites.get_mut(r).ok_or("sampler_index")?.push(wire::Site { pc, sampler: true });
        }
    }
    resources.iter().zip(&plan.resources).zip(sites).enumerate()
        .filter(|(i, ((r, p), sites))| !(sites.is_empty() && placeholder(p) && **r == NOTHING_BOUND && (*i >= 64 || paged >> i & 1 == 0)))
        .map(|(i, ((r, p), mut sites))| {
        if sites.is_empty() { return Err("resource_without_instruction_site"); }
        sites.sort_unstable(); sites.dedup();
        Ok(wire::Binding { sites, resource: resource(r,p.kind,i<64&&paged>>i&1==1).ok_or("resource_kind_or_abi")? })
    }).collect()
}

fn project_bindings_checked(code: &[rdna::Inst], users: u16, base: u16, resources: &[ResSpec], paged: u64, modes: &[(GpuLoads,bool)]) -> Result<Vec<wire::Binding>, &'static str> {
    let mut choices = Vec::new();
    let mut last = "no_analysis_mode";
    for &(mode,lengths) in modes {
        let plan = rdna::analysis::analyze_opts(code,users,base,mode,lengths);
        match anchored_checked(&plan,resources,paged).and_then(|b|wire::canonical_bindings(b).ok_or("conflicting_instruction_sites")) {
            Ok(bindings) => if !choices.contains(&bindings) { choices.push(bindings); },
            Err(why) => last=why,
        }
    }
    match choices.len() {
        1 => Ok(choices.remove(0)),
        0 => Err(last),
        _ => Err("ambiguous_analysis_modes"),
    }
}
fn project_bindings(code: &[rdna::Inst], users: u16, base: u16, resources: &[ResSpec], paged: u64, modes: &[(GpuLoads,bool)]) -> Option<Vec<wire::Binding>> {
    project_bindings_checked(code,users,base,resources,paged,modes).ok()
}

type Codes = HashMap<u64, std::sync::Arc<Vec<u32>>>;

/// A stage's program: its words, and for a vertex stage joined from two halves (`FusedCode`) those of
/// the front half with the back half beside them.
#[derive(Clone)]
struct StageCode {
    hash: u64,
    words: std::sync::Arc<Vec<u32>>,
    back: Option<(super::super::shaders::FusedCode, std::sync::Arc<Vec<u32>>)>,
}
impl StageCode {
    fn one(hash: u64, words: std::sync::Arc<Vec<u32>>) -> Self { Self { hash, words, back: None } }
    fn joined(source: super::super::shaders::FusedCode, front: std::sync::Arc<Vec<u32>>, back: std::sync::Arc<Vec<u32>>) -> Self {
        Self { hash: source.hash(), words: front, back: Some((source, back)) }
    }
    /// The code a recorded stage ran, among a store's programs.
    fn recorded(hash: u64, s: &StageSeen, codes: &Codes) -> Option<Self> {
        Some(match s.fused {
            Some(f) => Self::joined(f, codes.get(&f.front)?.clone(), codes.get(&f.back)?.clone()),
            None => Self::one(hash, codes.get(&hash)?.clone()),
        })
    }
    /// Whether the words are those the hashes name.
    fn sound(&self) -> bool {
        use super::super::shaders::names_code;
        match &self.back {
            Some((f, back)) => f.hash() == self.hash && names_code(&self.words, f.front) && names_code(back, f.back),
            None => names_code(&self.words, self.hash),
        }
    }
    fn insts(&self) -> Option<Vec<rdna::Inst>> {
        match &self.back {
            Some((f, back)) => super::super::shaders::join_halves(&self.words, back, f.offset).ok(),
            None => super::super::shaders::decode_named(&self.words, self.hash).ok(),
        }
    }
    /// How a list names it. None: a back half at a place the format cannot say (before the front half).
    fn named(&self) -> Option<(wire::Fingerprint, Option<wire::Fused>)> {
        let words = wire::Fingerprint::of_words(&self.words).ok()?;
        let Some((f, back)) = &self.back else { return Some((words, None)) };
        let offset = u32::try_from(f.offset).ok().filter(|o| o & 3 == 0 && *o < wire::MAX_FUSED_OFFSET)?;
        let back = wire::Fingerprint::of_words(back).ok()?;
        Some((wire::Fingerprint::fused(words, back, offset).ok()?, Some(wire::Fused { front: words, back, offset })))
    }
}

fn stage_omission(s:&StageSeen,code:&StageCode,vertex:bool)-> &'static str {
    if s.fused.is_some() && !vertex { return "fused_stage"; }
    if !code.sound() { return "code_hash_mismatch"; }
    if code.named().is_none() { return "fused_offset"; }
    let exact=s.exact.as_deref().and_then(Spec::from_words);
    if let Some(p)=exact.as_ref() {
        if p.tess!=0 { return "tessellation"; }
        if paged_by_holes(p).is_none() { return "guest_loads"; }
        if p.ngg_mesh {
            if !vertex { return "primitive_on_pixel_stage"; }
            if p.cs_rsrc2 & !(255<<15)!=0 { return "primitive_register_bits"; }
            if p.cs_local_size!=[1,1,1] && p.cs_local_size!=[rdna::translate::mesh::NGG_TRI_THREADS,1,1] { return "primitive_local_marker"; }
        }
    }
    let Some(code)=code.insts() else { return "program_decode"; };
    let modes=match s.mode {
        Some(0)=>vec![(GpuLoads::Cpu,true)],
        Some(1)=>vec![(GpuLoads::Data,true),(GpuLoads::Data,false)],
        Some(2)=>vec![(GpuLoads::Vsharps,true),(GpuLoads::Vsharps,false)],
        _=>vec![(GpuLoads::Cpu,true),(GpuLoads::Data,true),(GpuLoads::Data,false)],
    };
    let resources=exact.as_ref().map_or(s.resources.as_slice(),|p|p.resources.as_slice());
    project_bindings_checked(&code,s.user_sgprs,if vertex {8}else{0},resources,exact.as_ref().and_then(paged_by_holes).unwrap_or(0),&modes).err().unwrap_or("stage_fields")
}
fn graphics_omission(r:&GfxRecipe,codes:&Codes)-> &'static str {
    let Some(code)=StageCode::recorded(r.vs,&r.vs_seen,codes) else { return "missing_vertex_code"; };
    if stage_record(&r.vs_seen,&code,true).is_none() { return stage_omission(&r.vs_seen,&code,true); }
    if r.ps!=0 {
        let Some(s)=r.ps_seen.as_ref() else {return "missing_pixel_settings";};
        let Some(code)=StageCode::recorded(r.ps,s,codes) else {return "missing_pixel_code";};
        if stage_record(s,&code,false).is_none() {return stage_omission(s,&code,false);}
    }
    "graphics_state"
}

/// `Spec::learn` for a list, and back as this renderer's settings allow it.
fn learned_wire(l: Learn) -> wire::Learned {
    match l {
        Learn::No => wire::Learned::No,
        Learn::Tables(g) => wire::Learned::Tables(g),
        Learn::Pools(g) => wire::Learned::Pools(g),
    }
}
fn learned_native(l: Option<wire::Learned>, plan: &Plan) -> Learn {
    match l {
        // (Not said: as for a program without a record.)
        None => super::super::shaders::guess_learn(plan),
        Some(wire::Learned::Tables(g)) if super::super::tune::learn_tables() > 0 => Learn::Tables(g),
        Some(wire::Learned::Pools(g)) if super::super::tune::learn_tables() > 1 => Learn::Pools(g),
        Some(_) => Learn::No,
    }
}

fn compute_record(
    hash: u64,
    s: &Spec,
    words: &[u32],
    modes: &[(GpuLoads, bool)],
    rank: u32,
    waits: bool,
) -> Option<wire::Record> {
    if s.stage != rdna::translate::Stage::Compute
        || s.user_base != 0
        || !s.cs_local_size.iter().all(|&n| (1..=1024).contains(&n))
        || s.cs_local_size
            .iter()
            .try_fold(1u64, |a, &n| a.checked_mul(n as u64))
            .is_none_or(|n| n > 1024)
    {
        return None;
    }
    if !super::super::shaders::names_code(words, hash) {
        return None;
    }
    let code = super::super::shaders::decode_named(words, hash).ok()?;
    let bindings = project_bindings(&code, s.user_sgprs, 0, &s.resources, paged_by_holes(s)?, modes)?;
    Some(wire::Record {
        recipe: wire::Recipe::Compute(wire::Compute {
            code: wire::Fingerprint::of_words(words).ok()?,
            rsrc2: s.cs_rsrc2,
            local: s.cs_local_size,
            wave64: s.wave64,
            batched: s.batched,
            partial: Some(s.partial),
            learned: Some(learned_wire(s.learn)),
            waits,
            bindings,
        }),
        runs: 0,
        runs_exact: false,
        first_use: rank,
        source_count: 1,
    })
}

fn stage_record(s: &StageSeen, program: &StageCode, vertex: bool) -> Option<wire::Stage> {
    if s.fused.is_some() && !vertex || !program.sound() {
        return None;
    }
    let (named, fused) = program.named()?;
    let exact = s.exact.as_deref().and_then(Spec::from_words);
    // Mesh and tessellation records require their guest register inputs; do not
    // silently turn an incomplete old recipe into an ordinary vertex pipeline.
    if exact
        .as_ref()
        .is_some_and(|p| p.tess != 0 || paged_by_holes(p).is_none())
    {
        return None;
    }
    let primitive = if let Some(p) = exact.as_ref().filter(|p| p.ngg_mesh) {
        if !vertex || p.cs_rsrc2 & !(255 << 15) != 0 {
            return None;
        }
        let triangles = match p.cs_local_size {
            [1, 1, 1] => false,
            [rdna::translate::mesh::NGG_TRI_THREADS, 1, 1] => true,
            _ => return None,
        };
        Some(wire::Primitive {
            lds_bytes: ((p.cs_rsrc2 >> 15) & 255) * 512,
            triangles,
        })
    } else {
        None
    };
    let code = program.insts()?;
    let modes: Vec<_> = match s.mode {
        Some(0) => vec![(GpuLoads::Cpu, true)],
        Some(1) => vec![(GpuLoads::Data, true), (GpuLoads::Data, false)],
        Some(2) => vec![(GpuLoads::Vsharps, true), (GpuLoads::Vsharps, false)],
        _ => vec![
            (GpuLoads::Cpu, true),
            (GpuLoads::Data, true),
            (GpuLoads::Data, false),
        ],
    };
    let resources = exact
        .as_ref()
        .map_or(s.resources.as_slice(), |p| p.resources.as_slice());
    let bindings = project_bindings(
        &code,
        s.user_sgprs,
        if vertex { 8 } else { 0 },
        resources,
        exact.as_ref().and_then(paged_by_holes).unwrap_or(0),
        &modes,
    )?;
    Some(wire::Stage {
        code: named,
        users: u8::try_from(s.user_sgprs).ok()?,
        wave64: s.wave64,
        batched: exact.as_ref().is_some_and(|p| p.batched),
        base_instance: s.base_instance.and_then(|n| u8::try_from(n).ok()),
        position: s.pos_xform,
        ps_input_addr: s.ps_input_addr,
        inputs: s
            .ps_inputs
            .iter()
            .map(|p| wire::Input {
                parameter: p.param,
                flat: p.flat,
                default: p.default,
                custom: p.custom,
            })
            .collect(),
        targets: std::array::from_fn(|i| {
            let m = s.mrt[i];
            wire::Target {
                export: m.export_format,
                class: m.num_class(),
                target: m.target(i as u8),
                permutation: m.perm(),
            }
        }),
        early_tests: s.early_tests,
        early_ok: s.early_ok,
        depth_side: match s.depth_side {
            rdna::translate::DepthSide::Any => 0,
            rdna::translate::DepthSide::Less => 1,
            rdna::translate::DepthSide::Greater => 2,
        },
        tessellation: 0,
        learned: Some(learned_wire(s.learn)),
        fused,
        primitive,
        bindings,
    })
}

fn graphics_record(
    r: &GfxRecipe,
    codes: &Codes,
    rank: u32,
) -> Option<wire::Record> {
    let vertex = stage_record(&r.vs_seen, &StageCode::recorded(r.vs, &r.vs_seen, codes)?, true)?;
    let pixel = if r.ps == 0 {
        None
    } else {
        let seen = r.ps_seen.as_ref()?;
        Some(stage_record(seen, &StageCode::recorded(r.ps, seen, codes)?, false)?)
    };
    let s = r.state;
    Some(wire::Record {
        recipe: wire::Recipe::Graphics {
            vertex,
            pixel,
            state: wire::GraphicsState {
                rectangle: s.rect,
                colors: s.colors.map(|n| u32::try_from(n).unwrap_or(u32::MAX)),
                blend: s.blend,
                masks: s.masks,
                depth: u32::try_from(s.depth).ok()?,
                topology: s.topology_class,
                depth_clamp: s.depth_clamp,
                fill: s.fill,
                #[cfg(gpu_vulkan)]
                places: s.sample_locs.map_or([0; 16], |p| p.register_words()),
                #[cfg(not(gpu_vulkan))]
                places: [0; 16],
            },
        },
        runs: 1,
        runs_exact: false,
        first_use: rank,
        source_count: 1,
    })
}

fn exact_portable(rest: &str) -> Option<(u64, u64, Spec)> {
    let (body, sum) = rest.rsplit_once(' ')?;
    if fnv64(body.as_bytes()) != u64::from_str_radix(sum, 16).ok()? {
        return None;
    }
    let mut h = body.splitn(4, ' ');
    let code = u64::from_str_radix(h.next()?, 16).ok()?;
    let old_key = u64::from_str_radix(h.next()?, 16).ok()?;
    let rules = h.next()?.strip_prefix('r')?;
    if rules.is_empty() || !rules.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let s = Spec::from_words(h.next()?)?;
    Some((code, old_key, s))
}

#[derive(Default)]
struct Uses {
    by_key: BTreeMap<u64, BTreeMap<u64, u32>>,
}
fn uses(path: &Path) -> Uses {
    let Ok(bytes) = read_file(path, wire::MAX_FILE_BYTES as u64) else {
        return Uses::default();
    };
    let mut out = Uses::default();
    let mut ranks = BTreeMap::<u64, u32>::new();
    let mut seen = BTreeSet::new();
    for line in bytes.split(|&b| b == b'\n') {
        let Ok(line) = std::str::from_utf8(line) else {
            continue;
        };
        let mut f = line.split_ascii_whitespace();
        let Some(session) = f.next().and_then(|x| x.parse::<u64>().ok()) else {
            continue;
        };
        let Some(key) = f.next().and_then(|x| u64::from_str_radix(x, 16).ok()) else {
            continue;
        };
        if !seen.insert((session, key)) {
            continue;
        }
        let rank = ranks.entry(session).or_default();
        out.by_key.entry(key).or_default().insert(session, *rank);
        *rank = rank.saturating_add(1);
    }
    out
}
fn key_modes(
    code: u64,
    sh: u64,
    s: &Spec,
    used: &Uses,
) -> (Vec<(GpuLoads, bool)>, BTreeMap<u64, u32>) {
    let mut modes = Vec::new();
    let mut witnesses = BTreeMap::<u64, u32>::new();
    let salts = [
        (GpuLoads::Cpu, true, 0u64),
        (GpuLoads::Data, true, 0xd6e8_feb8_6659_fd93),
        (GpuLoads::Data, false, 0x9e37_79b9_7f4a_7c15),
        (
            GpuLoads::Vsharps,
            true,
            0xd6e8_feb8_6659_fd93u64.rotate_left(17),
        ),
        (
            GpuLoads::Vsharps,
            false,
            0x9e37_79b9_7f4a_7c15u64.rotate_left(17),
        ),
    ];
    for (mode, lengths, salt) in salts {
        let key = code
            ^ (s.user_sgprs as u64) << 48
            ^ (s.user_base as u64) << 56
            ^ salt
            ^ sh.rotate_left(1);
        for push in [0, 0x9e37_79b9_7f4a_7c15] {
            if let Some(runs) = used.by_key.get(&(key ^ push)) {
                if !modes.contains(&(mode, lengths)) {
                    modes.push((mode, lengths));
                }
                for (&run, &rank) in runs {
                    witnesses
                        .entry(run)
                        .and_modify(|v| *v = (*v).min(rank))
                        .or_insert(rank);
                }
            }
        }
    }
    (modes, witnesses)
}
#[derive(Default)]
struct Gather {
    runs: BTreeSet<u64>,
    lower_bound: bool,
    first: u32,
    sources: BTreeSet<usize>,
}
fn gather(
    into: &mut BTreeMap<wire::Recipe, Gather>,
    record: wire::Record,
    witnesses: impl Iterator<Item = (u64, u32)>,
    lower_bound: bool,
    source: usize,
) -> bool {
    let Some(bytes) = wire::encode_line(&record) else {
        return false;
    };
    let Some(record) = wire::decode_line(&bytes) else {
        return false;
    };
    let e = into.entry(record.recipe).or_insert_with(|| Gather {
        first: record.first_use,
        ..Default::default()
    });
    e.first = e.first.min(record.first_use);
    e.lower_bound |= lower_bound;
    e.sources.insert(source);
    for (run, rank) in witnesses {
        e.runs.insert(run);
        e.first = e.first.min(rank);
    }
    true
}

/// Explicit local stores only. Run/session identifiers are used for counting here
/// and never serialized. Legacy rows without reconstructible witnesses carry a
/// lower bound, rather than claiming that every stored preparation was played.
pub(crate) fn export(stores: &[std::path::PathBuf], output: &Path) -> io::Result<ExportReport> {
    if stores.is_empty() || stores.len() > MAX_STORES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "supply one to thirty-two local stores",
        ));
    }
    let mut report = ExportReport::default();
    let mut collected = BTreeMap::<wire::Recipe, Gather>::new();
    let mut distinct = BTreeSet::new();
    for input in stores {
        let specs = if input.is_dir() {
            input.join("shader-specs.txt")
        } else {
            input.clone()
        };
        let text = read_file(&specs, wire::MAX_FILE_BYTES as u64)?;
        // Deduplicate the same supplied store, not its recipe text: two stores
        // can contain identical preparations and different actual-use histories.
        if !distinct.insert(std::fs::canonicalize(&specs)?) {
            continue;
        }
        report.stores += 1;
        let code_bytes = read_file(&specs.with_extension("code"), MAX_CODE_FILE)?;
        let (codes, _, _) = parse_codes(&code_bytes);
        report.code_programs += codes.len();
        let mut usage_path = specs.as_os_str().to_os_string();
        usage_path.push(".used");
        let used = uses(Path::new(&usage_path));
        let source_text=String::from_utf8_lossy(&text);
        let mut rows:Vec<(&str,bool)>=source_text.lines().map(|l|(l,false)).collect();
        let evidence=match read_file(&specs.parent().unwrap_or(Path::new(".")).join("shader-used.txt"),wire::MAX_FILE_BYTES as u64) {
            Ok(bytes)=>bytes,Err(e)if e.kind()==io::ErrorKind::NotFound=>Vec::new(),Err(e)=>return Err(e)
        };
        let evidence=String::from_utf8_lossy(&evidence);
        for line in evidence.lines() {
            if line.len()>wire::MAX_LINE_BYTES {report.malformed+=1;continue;}
            let Some((sum,body))=line.strip_prefix("U ").and_then(|s|s.split_once(' ')) else {report.malformed+=1;continue;};
            if sum.len()!=16 || u64::from_str_radix(sum,16).ok()!=Some(fnv64(body.as_bytes())) || !(["K ","W ","G "].iter().any(|k|body.starts_with(k))) {
                report.malformed+=1;continue;
            }
            rows.push((body,true));
        }
        for (rank,(line,executed)) in rows.into_iter().enumerate() {
            report.source_rows += 1;
            if line.len() > wire::MAX_LINE_BYTES {
                report.malformed += 1;
                continue;
            }
            let rank = u32::try_from(rank).unwrap_or(u32::MAX);
            let waits = line.starts_with("W ");
            if let Some(rest) = line.strip_prefix("K ").or_else(|| line.strip_prefix("W ")) {
                let Some((h, sh, s)) = exact_portable(rest) else {
                    report.malformed += 1;
                    continue;
                };
                if s.stage != rdna::translate::Stage::Compute {
                    continue;
                }
                let (mut modes, witnesses) = key_modes(h, sh, &s, &used);
                if !executed && witnesses.is_empty() {
                    report.prepared_only += 1;
                    continue;
                }
                // (A line of the use record says which form ran; a store's K line of an older
                // session, by the key that ran.)
                if waits { modes=vec![(GpuLoads::Data,true)]; }
                else if executed { modes=vec![(GpuLoads::Cpu,true)]; }
                if modes.is_empty() {
                    modes=vec![(GpuLoads::Cpu,true),(GpuLoads::Data,true),(GpuLoads::Data,false),(GpuLoads::Vsharps,true),(GpuLoads::Vsharps,false)];
                }
                let Some(words) = codes.get(&h) else {
                    report.missing_code += 1;
                    continue;
                };
                let first = witnesses.values().copied().min().unwrap_or(rank);
                let Some(record) = compute_record(h, &s, words, &modes, first, waits) else {
                    let why=super::super::shaders::decode_named(words,h).ok().map(|code|paged_by_holes(&s).map_or(Some("guest_loads"),|paged|project_bindings_checked(&code,s.user_sgprs,0,&s.resources,paged,&modes).err()).unwrap_or("compute_fields")).unwrap_or("program_decode");
                    *report.omissions.entry(format!("compute:{why}")).or_default()+=1;
                    report.incompatible += 1;
                    continue;
                };
                if !gather(
                    &mut collected,
                    record,
                    witnesses.into_iter(),
                    executed,
                    report.stores,
                ) {
                    report.incompatible += 1;
                }
            } else if let Some(rest) = line.strip_prefix("G ") {
                if !executed {report.prepared_only+=1;report.unproven_use+=1;continue;}
                let Some(r) = parse_gfx(rest) else {
                    report.malformed += 1;
                    continue;
                };
                let Some(record) = graphics_record(&r, &codes, rank) else {
                    report.incompatible += 1;
                    *report.omissions.entry(format!("graphics:{}",graphics_omission(&r,&codes))).or_default()+=1;
                    continue;
                };
                // Only the actual-use stream proves this exact pair and state.
                // The general G list also contains pipeline creation paths.
                if !gather(
                    &mut collected,
                    record,
                    std::iter::empty(),
                    true,
                    report.stores,
                ) {
                    report.incompatible += 1;
                }
            } else if parse(line).is_some() {
                // A learned/wanted spec may name the specialization queued
                // beside a run-time fallback, not the version that ran.
                report.prepared_only+=1;
                report.unproven_use+=1;
            }
            if collected.len() > wire::MAX_RECORDS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "shared recipe record limit",
                ));
            }
        }
    }
    let mut book = wire::Book::default();
    for (recipe, g) in collected {
        let runs = u32::try_from(g.runs.len())
            .unwrap_or(u32::MAX)
            .max(g.lower_bound as u32);
        let record = wire::Record {
            recipe,
            runs,
            // .used compaction retains only last visits, even in one store.
            // Witness counts are verified lower bounds, never lifetime totals.
            runs_exact: false,
            first_use: g.first,
            source_count: g.sources.len() as u32,
        };
        match &record.recipe {
            wire::Recipe::Compute(_) => report.compute += 1,
            wire::Recipe::Graphics { .. } => report.graphics += 1,
        };
        if matches!(book.insert(record),wire::Insertion::Full|wire::Insertion::ShaderFull) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "shared recipe record limit",
            ));
        }
    }
    let mut bytes = Vec::new();
    report.bytes = wire::write(&book, &mut bytes)?;
    let (_, check) = wire::read(bytes.as_slice())?;
    if check.skipped != 0 || check.limited {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "shared export did not revalidate",
        ));
    }
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let mut temporary = output.as_os_str().to_os_string();
    temporary.push(format!(
        ".p5-{}-{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let temporary = std::path::PathBuf::from(temporary);
    if let Some(p) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(p)?;
    }
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    use std::io::Write;
    let result = file.write_all(&bytes).and_then(|_| file.sync_all());
    drop(file);
    if let Err(e) = result {
        let _ = std::fs::remove_file(&temporary);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&temporary, output) {
        let _ = std::fs::remove_file(&temporary);
        return Err(e);
    }
    Ok(report)
}

/// Adds what the local `stores` saw used of `game` to its shipped list under `assets`
/// (`<title ID>/<content version>.jsonl.zst`), made if there is none: the union of the two, so a
/// list only grows, session by session. The list's path, its recipes before and after, and the
/// export's report. A file is written only where something was added.
pub(crate) fn update(assets: &Path, game: &Path, stores: &[std::path::PathBuf]) -> io::Result<(std::path::PathBuf, usize, usize, ExportReport)> {
    let (id, version) = dsconfig::game::check(game).map(|g| (g.id, g.version)).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, format!("{e:?}")))?;
    let plain = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'.') && !s.starts_with('.');
    if !plain(&id) || !plain(&version) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "the game's ID or version is no file name"));
    }
    let list = assets.join(&id).join(format!("{version}.jsonl.zst"));
    let (before, after, report) = add_to_list(&list, stores)?;
    Ok((list, before, after, report))
}

fn add_to_list(list: &Path, stores: &[std::path::PathBuf]) -> io::Result<(usize, usize, ExportReport)> {
    let invalid = |why: &'static str| io::Error::new(io::ErrorKind::InvalidData, why);
    // (An unreadable list is an error, not an empty one: it would be replaced by this session's.)
    let mut book = match read_file(list, wire::MAX_PACKED_BYTES as u64) {
        Ok(bytes) => {
            let (book, r) = wire::read_asset(&bytes)?;
            if r.skipped != 0 || r.limited {
                return Err(invalid("the present list has entries this version cannot keep"));
            }
            book
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => wire::Book::default(),
        Err(e) => return Err(e),
    };
    let before: BTreeSet<wire::Recipe> = book.records().into_iter().map(|r| r.recipe.clone()).collect();
    if let Some(p) = list.parent() {
        std::fs::create_dir_all(p)?;
    }
    let part = list.with_extension(format!("{}.part", std::process::id()));
    let made = export(stores, &part).and_then(|report| Ok((report, wire::read_asset(&std::fs::read(&part)?)?.0)));
    let _ = std::fs::remove_file(&part);
    let (report, new) = made?;
    for r in new.records() {
        if matches!(book.insert(r.clone()), wire::Insertion::Full | wire::Insertion::ShaderFull) {
            return Err(invalid("shared recipe record limit"));
        }
    }
    // (By the recipes, not their number: one may take the place of a less exact one.)
    if book.records().into_iter().any(|r| !before.contains(&r.recipe)) {
        let mut text = Vec::new();
        wire::write(&book, &mut text)?;
        std::fs::write(&part, wire::compress_asset(&text)?)?;
        std::fs::rename(&part, list)?;
    }
    Ok((before.len(), book.len(), report))
}

/// Runs before game/backend initialization on every host. Metadata export never
/// opens a graphics device, loads a title, or reads a user's settings/save home.
pub(crate) fn cli() -> Option<i32> {
    let mut args = std::env::args_os().skip(1);
    let flag = args.next()?;
    if flag == "--export-shader-recipes" {
        let Some(output) = args.next() else {
            eprintln!("usage: --export-shader-recipes OUTPUT STORE...");
            return Some(2);
        };
        let stores: Vec<_> = args.map(std::path::PathBuf::from).collect();
        return Some(match export(&stores, Path::new(&output)) {
            Ok(r) => {
                println!(
                    "{}",
                    serde_json::json!({"stores":r.stores,"source_rows":r.source_rows,"code_programs":r.code_programs,"compute":r.compute,"graphics":r.graphics,"prepared_only_omitted":r.prepared_only,"unproven_use_omitted":r.unproven_use,"missing_code":r.missing_code,"incompatible":r.incompatible,"malformed":r.malformed,"bytes":r.bytes,"omissions":r.omissions})
                );
                0
            }
            Err(e) => {
                eprintln!("shader recipe export failed ({:?})", e.kind());
                2
            }
        });
    }
    if flag == "--update-shader-recipes" {
        let paths: Vec<_> = args.map(std::path::PathBuf::from).collect();
        let [assets, game, stores @ ..] = &paths[..] else {
            eprintln!("usage: --update-shader-recipes ASSETS GAME STORE...");
            return Some(2);
        };
        return Some(match update(assets, game, stores) {
            Ok((list, before, after, r)) => {
                println!("{}: {before} recipes before, {after} now ({} compute and {} graphics in these stores; {} left out: {:?})", list.display(), r.compute, r.graphics, r.incompatible + r.missing_code + r.malformed, r.omissions);
                0
            }
            Err(e) => {
                eprintln!("shader recipe update failed: {e}");
                2
            }
        });
    }
    if flag == "--validate-shader-recipes" {
        let paths: Vec<_> = args.map(std::path::PathBuf::from).collect();
        if paths.is_empty() {
            eprintln!("usage: --validate-shader-recipes FILE...");
            return Some(2);
        }
        let mut ok = true;
        let mut accepted = 0;
        let mut skipped = 0;
        let mut unique = 0;
        for path in paths {
            match read_file(&path,wire::MAX_PACKED_BYTES as u64).and_then(|bytes|wire::read_asset(&bytes)) {
                Ok((book, r)) => {
                    accepted += r.accepted;
                    skipped += r.skipped;
                    unique += book.len();
                    ok &= r.skipped == 0 && !r.limited;
                }
                Err(_) => ok = false,
            }
        }
        println!(
            "{}",
            serde_json::json!({"valid":ok,"accepted":accepted,"skipped":skipped,"recipes":unique})
        );
        return Some(if ok { 0 } else { 2 });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Temp(std::path::PathBuf);
    impl Temp {
        fn new() -> Self {
            static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let p = std::env::temp_dir().join(format!(
                "p5-shared-test-{}-{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn source(root: &Path, played: bool) -> u64 {
        let words = [0xbf810000u32];
        let code = crate::gpu::shaders::hash_words(&words);
        let mut spec = Spec::compute([1, 1, 1]);
        spec.cs_rsrc2 = 4;
        let sh = spec_hash_of(&spec);
        let body = format!(
            "{code:016x} {sh:016x} r{} {}",
            super::super::super::compbench::PREPARATION_RULES,
            spec.to_words()
        );
        let text = format!("K {body} {:016x}\n", fnv64(body.as_bytes()));
        std::fs::write(root.join("shader-specs.txt"), text).unwrap();
        let mut bytes = Vec::new();
        bytes.extend(code.to_le_bytes());
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(words[0].to_le_bytes());
        std::fs::write(root.join("shader-specs.code"), bytes).unwrap();
        if played {
            let key = code ^ (spec.user_sgprs as u64) << 48 ^ sh.rotate_left(1);
            std::fs::write(
                root.join("shader-specs.txt.used"),
                format!("1 {key:016x}\n1 {key:016x}\n2 {key:016x}\n"),
            )
            .unwrap();
        }
        code
    }
    #[test]
    fn primitive_stage_keeps_the_ordinary_vertex_local_marker() {
        // Ordinary primitive stages retain the vertex default, not the mesh
        // translator's workgroup width, in the recorded key.
        let words = vec![0xbf810000];
        let code = StageCode::one(crate::gpu::shaders::hash_words(&words), words.into());
        let mut spec = Spec::compute([1, 1, 1]);
        spec.stage = rdna::translate::Stage::Vertex;
        spec.user_base = 8;
        spec.ngg_mesh = true;
        spec.cs_rsrc2 = 1 << 15;
        let mut seen = StageSeen::of(&spec);
        seen.exact = Some(spec.to_words());
        let record = stage_record(&seen, &code, true)
            .expect("a recorded ordinary primitive stage must be representable");
        assert_eq!(record.primitive, Some(wire::Primitive { lds_bytes: 512, triangles: false }));
        let mut triangle = spec;
        triangle.cs_local_size = [rdna::translate::mesh::NGG_TRI_THREADS, 1, 1];
        let mut seen = StageSeen::of(&triangle);
        seen.exact = Some(triangle.to_words());
        assert!(stage_record(&seen, &code, true).unwrap().primitive.unwrap().triangles);
    }

    /// A list keeps what earlier sessions added, and is left alone where there is nothing new.
    #[test]
    fn a_list_grows_by_what_a_session_used() {
        let t = Temp::new();
        let (played, unplayed) = (t.0.join("a"), t.0.join("b"));
        std::fs::create_dir_all(&played).unwrap();
        std::fs::create_dir_all(&unplayed).unwrap();
        source(&played, true);
        source(&unplayed, false);
        let list = t.0.join("lists/T/1.jsonl.zst");
        let (before, after, _) = add_to_list(&list, &[played.clone()]).unwrap();
        assert_eq!((before, after), (0, 1));
        let bytes = std::fs::read(&list).unwrap();
        assert_eq!(wire::read_asset(&bytes).unwrap().0.len(), 1);
        for s in [&unplayed, &played] {
            let (before, after, _) = add_to_list(&list, &[s.clone()]).unwrap();
            assert_eq!((before, after), (1, 1));
            assert_eq!(std::fs::read(&list).unwrap(), bytes);
        }
        // A damaged list is not replaced.
        std::fs::write(&list, b"\x28\xb5\x2f\xfdnot a list").unwrap();
        assert!(add_to_list(&list, &[played]).is_err());
        assert!(std::fs::read(&list).unwrap().ends_with(b"not a list"));
        assert_eq!(std::fs::read_dir(list.parent().unwrap()).unwrap().count(), 1);
    }

    #[test]
    fn export_requires_real_use_for_exact_prepared_rows() {
        let t = Temp::new();
        source(&t.0, false);
        let out = t.0.join("recipes.jsonl");
        let r = export(&[t.0.clone()], &out).unwrap();
        assert_eq!(r.prepared_only, 1);
        assert_eq!(r.compute, 0);
        assert_eq!(std::fs::read(out).unwrap(), b"");
    }
    #[test]
    fn a_legacy_learned_variant_is_not_an_execution_witness() {
        let t=Temp::new();let h=source(&t.0,true);
        let legacy=Seen{rsrc2:4,local:[2,1,1],wave64:false,resources:Vec::new(),batched:false,learn:Learn::No,partial:Some(false)};
        let mut text=std::fs::read_to_string(t.0.join("shader-specs.txt")).unwrap();
        text.push_str(&format_line(h,&legacy));
        std::fs::write(t.0.join("shader-specs.txt"),text).unwrap();
        let out=t.0.join("recipes.jsonl");
        let report=export(&[t.0.clone()],&out).unwrap();
        assert_eq!(report.compute,1,"only the exact key with a real-use witness is exported");
        assert_eq!(report.unproven_use,1);
    }
    #[test]
    fn an_explicit_used_row_carries_exact_tail_without_a_usage_sidecar() {
        let t=Temp::new();source(&t.0,false);
        let line=std::fs::read_to_string(t.0.join("shader-specs.txt")).unwrap();
        let line=line.trim_end();
        std::fs::write(t.0.join("shader-used.txt"),format!("U {:016x} {line}\n",fnv64(line.as_bytes()))).unwrap();
        let out=t.0.join("recipes.jsonl");
        let report=export(&[t.0.clone()],&out).unwrap();
        assert_eq!(report.compute,1);
        let (book,_)=wire::read(std::fs::read(out).unwrap().as_slice()).unwrap();
        let wire::Recipe::Compute(c)=&book.records()[0].recipe else {panic!("compute")};
        assert_eq!(c.partial,Some(false));
        assert_eq!(book.records()[0].runs,1,"explicit use is a verified lower bound");
    }
    #[test]
    fn independent_sources_are_counted_without_counting_visits_twice() {
        let a = Temp::new();
        let b = Temp::new();
        source(&a.0, true);
        source(&b.0, true);
        let out = a.0.join("recipes.jsonl");
        let r = export(&[a.0.clone(), b.0.clone(), a.0.clone()], &out).unwrap();
        assert_eq!(r.stores, 2);
        let (book, check) = wire::read(std::fs::read(out).unwrap().as_slice()).unwrap();
        assert_eq!(check.skipped, 0);
        assert_eq!(book.len(), 1);
        let row = book.records()[0];
        assert_eq!(row.source_count, 2);
        assert_eq!(row.runs, 2, "overlapping session IDs must not be added");
    }

    #[test]
    fn code_stays_local_and_repeated_visits_do_not_inflate_runs() {
        let t = Temp::new();
        source(&t.0, true);
        let out = t.0.join("recipes.jsonl");
        let r = export(&[t.0.clone(), t.0.clone()], &out).unwrap();
        assert_eq!(r.stores, 1);
        assert_eq!(r.compute, 1, "{r:?}");
        let bytes = std::fs::read(out).unwrap();
        let (book, check) = wire::read(bytes.as_slice()).unwrap();
        assert_eq!(check.skipped, 0);
        let rows = book.records();
        assert_eq!(rows[0].runs, 2);
        assert_eq!(rows[0].source_count, 1);
        assert!(
            !rows[0].runs_exact,
            "a local history may have been compacted"
        );
        let wire::Recipe::Compute(c) = &rows[0].recipe else {
            panic!("compute")
        };
        assert_eq!(c.code, wire::Fingerprint::of_words(&[0xbf810000]).unwrap());
        assert_eq!(c.local, [1, 1, 1]);
        let text = std::str::from_utf8(&bytes).unwrap();
        for bad in [
            "bf810000",
            ".code",
            "code_base",
            "translation",
            "driver",
            "path",
            t.0.to_str().unwrap(),
        ] {
            assert!(!text.contains(bad));
        }
    }
}
