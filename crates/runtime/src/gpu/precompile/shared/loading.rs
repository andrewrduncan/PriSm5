//! Resolve portable metadata against this player's code and current renderer.
//! No metadata row supplies code, an address, or a native pipeline handle.
use super::*;
use std::sync::{Arc, OnceLock};

// Reviewed declarative inputs only; the bounded reader verifies their transport.
// (Every list in assets/shader-recipes, by the build script: a new one needs no line here.
// `--update-shader-recipes` makes them.)
const SHIPPED: &[(&str, &str, &[u8])] = include!(concat!(env!("OUT_DIR"), "/shader_recipes.rs"));

#[derive(Default)]
struct Catalog {
    revision: u64,
    compute: BTreeMap<wire::Fingerprint, Vec<(u32, wire::Compute)>>,
    graphics: Vec<wire::Record>,
    graphics_by_code: BTreeMap<wire::Fingerprint, Vec<usize>>,
}
impl Catalog {
    fn from_book(book: wire::Book) -> Self {
        let Ok(revision) = book_revision(&book) else {
            crate::warn!(
                "shared recipes: inventory identity unavailable; ordinary preparation retained"
            );
            return Self::default();
        };
        let mut out = Self {
            revision,
            ..Self::default()
        };
        let mut invalid_states=0;
        for mut r in book.records().into_iter().cloned() {
            // The queue reserves the high bit for its own startup flag.
            r.first_use = r.first_use.min(super::super::STARTUP - 1);
            match r.recipe.clone() {
                wire::Recipe::Compute(c) => out
                    .compute
                    .entry(c.code)
                    .or_default()
                    .push((r.first_use, c)),
                wire::Recipe::Graphics { vertex, pixel, ref state } => {
                    if valid_state(state).is_none() {invalid_states+=1;continue;}
                    let i = out.graphics.len();
                    for fp in std::iter::once(&vertex)
                        .chain(pixel.as_ref())
                        .flat_map(programs_of)
                        .collect::<BTreeSet<_>>()
                    {
                        out.graphics_by_code.entry(fp).or_default().push(i);
                    }
                    out.graphics.push(r);
                }
            }
        }
        if invalid_states!=0 {crate::warn!("shared recipes: {invalid_states} unsupported graphics states skipped");}
        out
    }
    fn needs(&self, fp: wire::Fingerprint) -> bool {
        self.compute.contains_key(&fp) || self.graphics_by_code.contains_key(&fp)
    }
}
// This is an inventory identity, not a translator or driver identity. A list
// update must not inherit a "done" record containing only the old guesses.
fn book_revision(book: &wire::Book) -> io::Result<u64> {
    if book.is_empty() {
        return Ok(0);
    }
    let mut bytes = Vec::new();
    wire::write(book, &mut bytes)?;
    let mut hash = dsconfig::sha::Sha256::new()?;
    hash.update(b"P5RECIPES1\0")?;
    hash.update(&bytes)?;
    Ok(u64::from_le_bytes(hash.finish()?[..8].try_into().unwrap()).max(1))
}
pub(crate) fn revision() -> u64 {
    CATALOG.get().map_or(0, |c| c.revision)
}

static CATALOG: OnceLock<Catalog> = OnceLock::new();

// Package labels choose what is read first. An older list can still prepare
// unchanged programs: the supplied code's fingerprint is the authority.
fn selected_lists<T: Copy>(
    entries: &[(&str, &str, T)],
    game: &str,
    version: &str,
) -> Vec<T> {
    entries
        .iter()
        .filter(|(id, v, _)| *id == game && *v == version)
        .chain(
            entries
                .iter()
                .filter(|(id, v, _)| *id == game && *v != version),
        )
        .map(|(_, _, text)| *text)
        .collect()
}

/// Called for both normal execution and the app's preparation, before workers.
/// A diagnostic override never uploads or adds a file to the shipped registry.
pub(crate) fn configure(game_code: &str, content_version: &str) {
    CATALOG.get_or_init(|| {
        let mut book = wire::Book::default();
        let mut merge = |bytes: &[u8]| {
            if let Ok((loaded, report)) = wire::read_asset(bytes) {
                crate::info!(
                    "shared recipes: {} accepted, {} skipped, limited={}",
                    report.accepted,
                    report.skipped,
                    report.limited
                );
                let mut excess=0;
                for row in loaded.records() {
                    if matches!(book.insert(row.clone()),wire::Insertion::Full|wire::Insertion::ShaderFull){excess+=1;}
                }
                if excess>0 {crate::warn!("shared recipes: {excess} entries exceeded the merged game or shader limit; skipped");}
            }
        };
        for text in selected_lists(SHIPPED, game_code, content_version) {
            merge(text);
        }
        if let Some(path) = std::env::var_os("DS_SHADER_RECIPES") {
            match read_file(Path::new(&path), wire::MAX_PACKED_BYTES as u64) {
                Ok(bytes) => merge(&bytes),
                Err(e) => crate::warn!(
                    "shared recipes: diagnostic list unavailable ({:?})",
                    e.kind()
                ),
            }
        }
        Catalog::from_book(book)
    });
}

fn image_dim(n: u8) -> Option<ImageDim> {
    Some(match n {
        0 => ImageDim::D1,
        1 => ImageDim::D2,
        2 => ImageDim::D3,
        3 => ImageDim::Cube,
        4 => ImageDim::D1Array,
        5 => ImageDim::D2Array,
        6 => ImageDim::D2Msaa,
        7 => ImageDim::D2MsaaArray,
        8 => ImageDim::CubeArray,
        9 => ImageDim::D3OrD2,
        _ => return None,
    })
}
fn number_class(n: u8) -> Option<NumClass> {
    Some(match n {
        0 => NumClass::Float,
        1 => NumClass::Sint,
        2 => NumClass::Uint,
        _ => return None,
    })
}
fn native_resource(r: &wire::Resource, kind: ResKind) -> Option<ResSpec> {
    Some(match r {
        wire::Resource::Buffer { format, selectors, .. } if kind == ResKind::Buffer => {
            ResSpec::Buffer {
                format: match format {
                    wire::BufferFormat::Runtime => rdna::translate::FORMAT_RT,
                    wire::BufferFormat::Fixed(n) => *n,
                },
                dst_sel: *selectors,
            }
        }
        wire::Resource::Image {
            dimension,
            class,
            depth,
            order,
        } => {
            let (dim, class) = (image_dim(*dimension)?, number_class(*class)?);
            match kind {
                ResKind::Image | ResKind::ImageTable | ResKind::RuntimeImage => ResSpec::Image {
                    dim,
                    class,
                    depth: *depth,
                    order: *order,
                },
                _ => return None,
            }
        }
        wire::Resource::Sampler { unnormalized } if kind == ResKind::Sampler => {
            if *unnormalized {
                ResSpec::TexelSampler
            } else {
                ResSpec::Sampler
            }
        }
        wire::Resource::Global if kind == ResKind::Global => ResSpec::Global,
        _ => return None,
    })
}

/// Rebind by instruction site, allowing the current analysis to split or join
/// resource ordinals. Every saved site and every current binding must agree. With the resources
/// those read page by page (`Spec::gpu_res`).
fn rebind(plan: &Plan, bindings: &[wire::Binding]) -> Option<(Vec<ResSpec>, u64)> {
    if !plan.errors.is_empty() || plan.resources.len() > wire::MAX_SITES {
        return None;
    }
    let mut supplied = BTreeMap::new();
    for b in bindings {
        for &site in &b.sites {
            if supplied
                .insert(site, &b.resource)
                .is_some_and(|old| old != &b.resource)
            {
                return None;
            }
        }
    }
    let mut resources = vec![None; plan.resources.len()];
    let mut matched = BTreeSet::new();
    for (&pc, &(r, sampler)) in &plan.inst_res {
        for (index, is_sampler) in [Some((r, false)), sampler.map(|s| (s, true))]
            .into_iter()
            .flatten()
        {
            let site = wire::Site {
                pc,
                sampler: is_sampler,
            };
            let property = supplied.get(&site)?;
            let paged = matches!(property, wire::Resource::Buffer { paged: true, .. });
            if paged && !(index < 64 && crate::gpu::holes::fits(plan.resources.get(index)?)) {
                return None;
            }
            let value = (native_resource(property, plan.resources.get(index)?.kind)?, paged);
            let slot = resources.get_mut(index)?;
            if slot.as_ref().is_some_and(|old| old != &value) {
                return None;
            }
            *slot = Some(value);
            matched.insert(site);
        }
    }
    if matched.len() != supplied.len() {
        return None;
    }
    // (One the list names no place for: only what this analysis too finds nothing is bound for.)
    let resources: Vec<(ResSpec, bool)> = resources.into_iter().zip(&plan.resources)
        .map(|(r, p)| r.or_else(|| placeholder(p).then_some((NOTHING_BOUND, false))))
        .collect::<Option<_>>()?;
    let paged = resources.iter().enumerate().fold(0, |m, (i, r)| if r.1 { m | 1 << i } else { m });
    Some((resources.into_iter().map(|r| r.0).collect(), paged))
}

/// The version reads these buffers page by page, as `shaders` sets it for a hole it met.
fn read_paged(spec: &mut Spec, paged: u64) {
    if paged != 0 {
        spec.gpu_res |= paged;
        spec.pt_linear = false;
    }
}

fn compute_rows(rows: &[&wire::Compute], code: &[u32], h: u64, addr: u64, modifier: u32, own: &[&[ResSpec]]) -> Vec<Spec> {
    if code.len() > 1 << 18 || !crate::gpu::shaders::names_code(code, h) {
        return Vec::new();
    }
    let Ok(fp) = wire::Fingerprint::of_words(code) else {
        return Vec::new();
    };
    if !rows.iter().any(|c|c.code==fp){return Vec::new();}
    let Ok(insts) = crate::gpu::shaders::decode_named(code, h) else {
        return Vec::new();
    };
    crate::gpu::shaders::note_program(code, &insts, h);
    let mut plans = BTreeMap::new();
    let mut ready = Vec::new();
    for &c in rows {
        if c.code != fp {
            continue;
        }
        let users = ((c.rsrc2 >> 1) & 31).min(16) as u16;
        let plan = plans.entry(users).or_insert_with(|| {
            crate::gpu::shaders::kept_plan(&insts, h, users, 0)
        });
        if let Some((resources, paged)) = rebind(plan, &c.bindings) {
            ready.push((c, users, resources, paged));
        }
    }
    // As for the player's learned records: seed the whole set together. Seeding
    // one row at a time would incorrectly call a format single-valued.
    let resources: Vec<&[ResSpec]> = ready.iter().map(|(_, _, r, _)| r.as_slice()).chain(own.iter().copied()).collect();
    crate::gpu::shaders::seed_formats(h, &resources);
    let mut out = Vec::new();
    let mut excess=0usize;
    for (c, users, resources, paged) in ready {
        let mut spec = crate::gpu::shaders::compute_spec(
            addr, h, c.rsrc2, c.local, c.wave64, resources, c.batched,
        );
        spec.learn = super::learned_native(c.learned, &plans[&users]);
        if c.partial == Some(true) {
            crate::gpu::shaders::make_partial(&mut spec);
        }
        crate::gpu::shaders::key_learned_spec(h, &insts, &plans[&users], &mut spec);
        read_paged(&mut spec, paged);
        let builds=if c.partial.is_none() {
            crate::gpu::shaders::with_partial(vec![spec],modifier)
        } else {vec![spec]};
        for spec in builds.into_iter().flat_map(crate::gpu::shaders::variants_ahead) {
            if !out.contains(&spec) {
                if out.len()<wire::MAX_VARIANTS_PER_SHADER {out.push(spec);}else{excess+=1;}
            }
        }
    }
    if excess>0 {crate::warn!("shared shader list: {excess} excess compute variants skipped for {h:016x}");}
    out
}
#[cfg(test)]
fn compute_spec(c: &wire::Compute, code: &[u32], h: u64, addr: u64) -> Option<Vec<Spec>> {
    let specs = compute_rows(&[c], code, h, addr, 0, &[]);
    (!specs.is_empty()).then_some(specs)
}

#[derive(Default)]
struct Supplied {
    fingerprints: HashMap<u64, wire::Fingerprint>,
    code: BTreeMap<wire::Fingerprint, (u64, Arc<Vec<u32>>)>,
    installed: BTreeSet<usize>,
    secondary: BTreeSet<usize>,
    /// The graphics recipes the list names, the player's own among them.
    listed: BTreeSet<usize>,
    words: usize,
}
static SUPPLIED: Mutex<Option<Supplied>> = Mutex::new(None);

/// Bounded retained code, exclusively programs actually supplied by the player.
/// Unknown programs retain only a fingerprint, never a second copy of their code.
pub(crate) fn supplied(h: u64, code: Arc<Vec<u32>>) {
    let Some(catalog) = CATALOG
        .get()
        .filter(|c| !c.compute.is_empty() || !c.graphics.is_empty())
    else {
        return;
    };
    if code.len() > 1 << 18 || !crate::gpu::shaders::names_code(&code, h) {
        return;
    }
    let waits;
    let candidates = {
        let mut locked = SUPPLIED.lock();
        let state = locked.get_or_insert_with(Supplied::default);
        if state.fingerprints.contains_key(&h) || state.fingerprints.len() >= wire::MAX_RECORDS {
            return;
        }
        let Ok(fp) = wire::Fingerprint::of_words(&code) else {
            return;
        };
        state.fingerprints.insert(h, fp);
        waits = catalog.compute.get(&fp).is_some_and(|v| v.iter().any(|(_, c)| c.waits));
        if !catalog.needs(fp) || state.words.saturating_add(code.len()) > (64 << 20) / 4 {
            return;
        }
        state.words += code.len();
        state.code.insert(fp, (h, code.clone()));
        catalog
            .graphics_by_code
            .get(&fp)
            .cloned()
            .unwrap_or_default()
    };
    super::super::load();
    // (Before its first dispatch.)
    if waits {
        take_waiter(h);
    }
    CODES.lock().get_or_insert_with(HashMap::new).insert(h,code);
    for i in candidates {
        install_graphics(catalog, i);
    }
}

/// The list says that the program `h` waits for data: that form from here on.
fn take_waiter(h: u64) -> bool {
    let new = crate::gpu::shaders::known_waiters() && !crate::gpu::shaders::data_waiter(h);
    if new {
        crate::gpu::shaders::know_waiters([h]);
        super::super::forget_plain(h);
    }
    new
}

/// `own`: the resources of the player's own versions, for the formats.
pub(crate) fn compute(h: u64, code: &[u32], addr: u64, modifier: u32, own: &[&[ResSpec]]) -> Vec<Spec> {
    // Added to the player's own versions by keyed_learned_specs. (Until 2026-12-29 a program with one
    // version of the player's own got none of the list's: from the second start on that was every
    // common program, though most of its versions were still to come.)
    if code.len() > 1 << 18 {
        return Vec::new();
    }
    let Some(catalog) = CATALOG.get().filter(|c| !c.compute.is_empty()) else {
        return Vec::new();
    };
    let Ok(fp) = wire::Fingerprint::of_words(code) else {
        return Vec::new();
    };
    let mut rows: Vec<&wire::Compute> = catalog
        .compute
        .get(&fp)
        .into_iter()
        .flatten()
        .map(|(_, c)| c)
        .collect();
    // A program with a version that waits for data runs in that form from its first use.
    let waits = crate::gpu::shaders::known_waiters() && (crate::gpu::shaders::data_waiter(h) || rows.iter().any(|c| c.waits));
    // (Then its own older versions are of the other form, `forget_plain`.)
    let own = if waits && take_waiter(h) { &[] } else { own };
    rows.retain(|c| c.waits == waits);
    if rows.is_empty() {
        return Vec::new();
    }
    compute_rows(&rows, code, h, addr, modifier, own)
}

/// A valid nonempty game list remains a list even if this card cannot use a row.
pub(crate) fn has_list() -> bool { revision()!=0 }

pub(crate) fn knows_compute(code:&[u32])->bool {
    let Some(c)=CATALOG.get() else{return false};
    let Ok(fp)=wire::Fingerprint::of_words(code) else{return false};
    c.compute.contains_key(&fp)
}

pub(crate) fn active() -> bool {
    CATALOG
        .get()
        .is_some_and(|c| !c.compute.is_empty() || !c.graphics.is_empty())
}

pub(crate) fn has_graphics() -> bool {
    CATALOG.get().is_some_and(|c| !c.graphics.is_empty())
}

pub(crate) fn priority(h: u64) -> Option<u32> {
    let state = SUPPLIED.lock();
    let fp = state.as_ref()?.fingerprints.get(&h)?;
    let c = CATALOG.get()?;
    c.compute
        .get(fp)
        .into_iter()
        .flatten()
        .map(|(r, _)| *r)
        .chain(
            c.graphics_by_code
                .get(fp)
                .into_iter()
                .flatten()
                .map(|&i| c.graphics[i].first_use),
        )
        .min()
}

pub(crate) fn rank(h: u64) -> Option<u32> {
    let state = SUPPLIED.lock();
    let fp = state.as_ref()?.fingerprints.get(&h)?;
    CATALOG
        .get()?
        .compute
        .get(fp)?
        .iter()
        .map(|(rank, _)| *rank)
        .min()
}

// Mode 2 was selected for the sender's viewport-clamp capability. Match the
// ordinary draw path on the recipient; mode 1 is guest-requested no clipping.
fn local_depth_clamp(recorded: u8, viewport_clamp: bool) -> u8 {
    if recorded == 2 && !viewport_clamp {0} else {recorded}
}

/// Whether a draw of this player can have the recorded samples (`GfxState::fill`): several only
/// where multisampled targets are multisampled images (`images::ms_real`).
fn samples_fit(fill: u8, several: bool) -> bool {
    fill & 0xF0 == 0 || several
}

fn valid_state(s: &wire::GraphicsState) -> Option<crate::gpu::exec::GfxState> {
    let valid = |raw: u32, depth: bool| {
        raw == 0
            || i32::try_from(raw).ok().is_some_and(|v| {
                let f = crate::gpu::hal::Format::from_raw(v);
                f.name().is_some() && f.is_depth() == depth && f.texel_bytes() > 0
            })
    };
    if !s.colors.iter().all(|&f| valid(f, false)) || !valid(s.depth, true) {
        return None;
    }
    Some(crate::gpu::exec::GfxState {
        #[cfg(gpu_vulkan)]
        sample_locs: crate::gpu::sample_locs::Locations::from_words(1 << (s.fill >> 4 & 3), s.places),
        rect: s.rectangle,
        colors: s.colors.map(|f| f as i32),
        blend: s.blend,
        masks: s.masks,
        depth: s.depth as i32,
        topology_class: s.topology,
        depth_clamp: s.depth_clamp,
        fill: s.fill,
    })
}

/// The programs a listed stage is made of: its own, or the two halves of a joined one.
fn programs_of(s: &wire::Stage) -> impl Iterator<Item = wire::Fingerprint> + use<> {
    match s.fused {
        Some(f) => [Some(f.front), Some(f.back)],
        None => [Some(s.code), None],
    }
    .into_iter()
    .flatten()
}

/// The code of a listed stage among the programs at hand.
fn stage_code(s: &wire::Stage, find: impl Fn(&wire::Fingerprint) -> Option<(u64, Arc<Vec<u32>>)>) -> Option<StageCode> {
    let Some(f) = s.fused else {
        let (hash, words) = find(&s.code)?;
        return Some(StageCode::one(hash, words));
    };
    let ((front, words), (back, back_words)) = (find(&f.front)?, find(&f.back)?);
    Some(StageCode::joined(crate::gpu::shaders::FusedCode { front, back, offset: f.offset as u64 }, words, back_words))
}

fn stage_spec(
    s: &wire::Stage,
    program: &StageCode,
    vertex: bool,
    blend: u32,
    measure: bool,
) -> Option<StageSeen> {
    // Unsupported linking/mesh inputs are not guessed from incomplete metadata.
    if s.batched
        || s.fused.is_some() && !vertex
        || s.tessellation != 0
        || program.named()? != (s.code, s.fused)
    {
        return None;
    }
    let h = program.hash;
    let insts = program.insts()?;
    if program.back.is_none() {
        crate::gpu::shaders::note_program(&program.words, &insts, h);
    }
    let plan = crate::gpu::shaders::kept_plan(&insts, h, s.users as u16, if vertex { 8 } else { 0 });
    let (resources, paged) = rebind(&plan, &s.bindings)?;
    let mut spec = if vertex {
        crate::gpu::shaders::vertex_spec(
            0,
            s.users as u16,
            s.wave64,
            s.base_instance.map(u16::from),
            resources,
            s.position,
        )?
    } else {
        let mut mrt = [MrtSpec::default(); 8];
        for (i, t) in s.targets.iter().enumerate() {
            mrt[i] = MrtSpec {
                export_format: t.export,
                class: t.class,
                swizzle: MrtSpec::pack_perm(t.permutation),
            }
            .with_target(i as u8, t.target);
        }
        if crate::gpu::shaders::dual_source_on() && s.targets[0].target == Some(0) {
            MrtSpec::apply_dual_source(&mut mrt, blend);
        }
        let inputs = s
            .inputs
            .iter()
            .map(|p| PsInput {
                param: p.parameter,
                flat: p.flat,
                default: p.default,
                custom: p.custom,
            })
            .collect();
        let side = match s.depth_side {
            0 => rdna::translate::DepthSide::Any,
            1 => rdna::translate::DepthSide::Less,
            2 => rdna::translate::DepthSide::Greater,
            _ => return None,
        };
        crate::gpu::shaders::pixel_spec(
            0,
            s.users as u16,
            s.wave64,
            s.ps_input_addr,
            inputs,
            mrt,
            s.early_tests,
            s.early_ok,
            side,
            resources,
            measure,
        )
    };
    if let Some(p) = s.primitive {
        if !vertex
            || !crate::gpu::hal::caps().mesh_shader
            || !rdna::translate::mesh::makes_primitives(&insts)
        {
            return None;
        }
        spec.ngg_mesh = true;
        spec.cs_local_size = [
            if p.triangles {
                rdna::translate::mesh::NGG_TRI_THREADS
            } else {
                // Ordinary draws keep the vertex default in their key. The
                // mesh translator chooses its workgroup width independently.
                1
            },
            1,
            1,
        ];
        spec.cs_rsrc2 = (p.lds_bytes / 512) << 15;
        spec.wave_sg64 = crate::gpu::hal::translation().wave64_compute;
        // (As the draw's own preparation chooses, `shaders::ngg_spec`.)
        if program.back.is_some() || rdna::translate::mesh::counts_lanes(&insts, spec.wave64) {
            spec.pair_waves = crate::gpu::shaders::mesh_pair_waves();
        }
        spec.batched = false;
        spec.addresses = false;
    }
    // Ordinary graphics do not take compute's apply_modes or buffer-format
    // normalization. Their typed formats remain specialized; pixel interlock
    // follows the current device, as ps_spec does on an ordinary draw.
    if !vertex {
        spec.pops_interlock = crate::gpu::hal::translation().pixel_interlock;
    }
    spec.learn = super::learned_native(s.learned, &plan);
    crate::gpu::shaders::table_policy_spec(&mut spec);
    read_paged(&mut spec, paged);
    if let Some((source, _)) = &program.back {
        spec.fused_back = source.offset as u32;
    }
    let mut seen = StageSeen::of(&spec);
    seen.exact = Some(spec.to_words());
    seen.fused = program.back.as_ref().map(|b| b.0);
    Some(seen)
}

fn stage_variants(
    s: &wire::Stage,
    program: &StageCode,
    vertex: bool,
    blend: u32,
) -> Vec<StageSeen> {
    let mut out = Vec::new();
    for measure in [false, true] {
        if vertex && measure {
            continue;
        }
        if let Some(spec) = stage_spec(s, program, vertex, blend, measure) {
            if !out.contains(&spec) {
                out.push(spec);
            }
        }
    }
    out
}
/// Instrumentation variants follow guesses, rather than changing a donor's
/// renderer policy or being admitted beside a running title.
pub(crate) fn is_secondary(index: usize) -> bool {
    SUPPLIED
        .lock()
        .as_ref()
        .is_some_and(|s| s.secondary.contains(&index))
}
pub(crate) fn is_listed(index: usize) -> bool {
    SUPPLIED.lock().as_ref().is_some_and(|s| s.listed.contains(&index))
}
pub(crate) fn known_words(hash: u64) -> Option<usize> {
    let s = SUPPLIED.lock();
    let s = s.as_ref()?;
    let fp = s.fingerprints.get(&hash)?;
    Some(s.code.get(fp)?.1.len())
}

fn install_graphics(catalog: &Catalog, i: usize) {
    let wire::Recipe::Graphics {
        vertex,
        pixel,
        state,
    } = &catalog.graphics[i].recipe
    else {
        return;
    };
    let (vs, ps) = {
        let state = SUPPLIED.lock();
        let Some(s) = state.as_ref() else { return };
        if s.installed.contains(&i) {
            return;
        }
        let find = |fp: &wire::Fingerprint| s.code.get(fp).cloned();
        let Some(vs) = stage_code(vertex, find) else {
            return;
        };
        let ps = match pixel {
            Some(p) => match stage_code(p, find) {
                Some(p) => Some(p),
                None => return,
            },
            None => None,
        };
        (vs, ps)
    };
    let Some(mut native) = valid_state(state) else {
        return;
    };
    // Catalog validation precedes device initialization; only installation may
    // consult recipient capabilities, just like the stage constructors below.
    native.depth_clamp=local_depth_clamp(native.depth_clamp,crate::gpu::hal::caps().viewport_clamp);
    if !samples_fit(native.fill, crate::gpu::images::ms_real()) {
        return;
    }
    let Some(vs_seen) = stage_spec(vertex, &vs, true, state.blend[0], false) else {
        return;
    };
    let choices: Vec<(Option<StageSeen>, bool)> = match (pixel, ps.as_ref()) {
        (Some(s), Some(c)) => stage_variants(s, c, false, state.blend[0])
            .into_iter()
            .enumerate()
            .map(|(k, s)| (Some(s), k != 0))
            .collect(),
        (None, None) => vec![(None, false)],
        _ => return,
    };
    if choices.is_empty() {
        return;
    }
    let recipes: Vec<_> = choices
        .into_iter()
        .map(|(ps_seen, secondary)| {
            (
                GfxRecipe {
                    vs: vs.hash,
                    vs_seen: vs_seen.clone(),
                    ps: ps.as_ref().map_or(0, |p| p.hash),
                    ps_seen,
                    state: native,
                },
                secondary,
            )
        })
        .collect();
    let mut supplied = SUPPLIED.lock();
    if !supplied.as_mut().is_some_and(|s| s.installed.insert(i)) {
        return;
    }
    drop(supplied);
    super::super::load();
    {
        let mut codes = CODES.lock();
        let codes = codes.get_or_insert_with(HashMap::new);
        for c in std::iter::once(vs).chain(ps) {
            match c.back {
                Some((f, back)) => {
                    codes.insert(f.front, c.words);
                    codes.insert(f.back, back);
                }
                None => {
                    codes.insert(c.hash, c.words);
                }
            }
        }
    }
    // Do not insert into the learned set: a later real use must still be
    // recorded, rather than mistaken for a previous player's observation.
    // Readers inspect secondary status after releasing GFX. Holding SUPPLIED
    // here makes the recipe and its admission class visible together.
    let mut supplied = SUPPLIED.lock();
    let Some(supplied) = supplied.as_mut() else {
        return;
    };
    let mut g = GFX.lock();
    let g = g.get_or_insert_with(GfxLearned::default);
    let rank = catalog.graphics[i].first_use;
    for (recipe, secondary) in recipes {
        let (index, new) = match g.recipes.iter().position(|(_, r)| *r == recipe) {
            Some(i) => (i, false),
            None => {
                let i = g.recipes.len();
                super::super::add_recipe(g, rank, recipe);
                (i, true)
            }
        };
        supplied.listed.insert(index);
        if !secondary {
            supplied.secondary.remove(&index);
        } else if new || supplied.secondary.contains(&index) {
            supplied.secondary.insert(index);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_multisampled_draws_version_is_prepared_only_where_draws_have_samples() {
        for fill in [0u8, 2] {
            assert!(samples_fit(fill, false) && samples_fit(fill, true), "{fill:#x}");
        }
        for fill in [0x10u8, 0x20, 0xA0, 0xA2] {
            assert!(!samples_fit(fill, false) && samples_fit(fill, true), "{fill:#x}");
        }
    }
    #[test]
    fn recipient_depth_clamp_matches_ordinary_draws() {
        for clip in [0,1 << 16,1 << 26,1 << 27] {
            for over in [0,1 << 16] {
                for sender in [false,true] {
                    for recipient in [false,true] {
                        let recorded=crate::gpu::exec::draw::depth_mode_of(clip,over,sender);
                        // An incapable sender cannot record the absent guest
                        // clamp bit. The reverse direction is fully known.
                        if sender || !recipient {
                            assert_eq!(local_depth_clamp(recorded,recipient),
                                crate::gpu::exec::draw::depth_mode_of(clip,over,recipient));
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn package_version_orders_lists_without_discarding_unchanged_code() {
        let entries = [("A", "1", "old"), ("B", "2", "other"), ("A", "2", "new")];
        assert_eq!(selected_lists(&entries, "A", "2"), ["new", "old"]);
        assert_eq!(selected_lists(&entries, "A", "3"), ["old", "new"]);
        assert!(selected_lists(&entries, "C", "1").is_empty());
    }

    #[test]
    fn inventory_identity_is_canonical_and_queue_rank_has_no_flags() {
        let row = |code, rank| wire::Record {
            recipe: wire::Recipe::Compute(wire::Compute {
                code: wire::Fingerprint([code; 32]),
                rsrc2: 0,
                local: [1, 1, 1],
                wave64: true,
                batched: false,
                partial: Some(false),
                learned: Some(wire::Learned::No),
                waits: false,
                bindings: Vec::new(),
            }),
            runs: 1,
            runs_exact: false,
            first_use: rank,
            source_count: 1,
        };
        let (mut a, mut b) = (wire::Book::default(), wire::Book::default());
        assert_eq!(book_revision(&a).unwrap(), 0);
        a.insert(row(1, 0));
        a.insert(row(2, u32::MAX));
        b.insert(row(2, u32::MAX));
        b.insert(row(1, 0));
        assert_eq!(book_revision(&a).unwrap(), book_revision(&b).unwrap());
        let old = book_revision(&a).unwrap();
        b.insert(row(3, 1));
        assert_ne!(old, book_revision(&b).unwrap());
        let catalog = Catalog::from_book(a);
        assert_eq!(
            catalog.compute[&wire::Fingerprint([2; 32])][0].0,
            super::super::super::STARTUP - 1
        );
    }

    #[test]
    fn current_resource_ordinals_can_change_but_sites_cannot() {
        // Two buffer reads with distinct descriptor SGPRs.
        let words = [
            0xe030_0000,
            0x8000_0001,
            0xe030_0000,
            0x8001_0002,
            0xbf81_0000,
        ];
        let code = rdna::decode_program(&words).unwrap();
        let mut plan = rdna::analysis::analyze_opts(&code, 8, 0, false, false);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        assert_eq!(plan.resources.len(), 2);
        let expected = vec![
            ResSpec::Buffer {
                format: 4,
                dst_sel: 0xfac,
            },
            ResSpec::Buffer {
                format: 7,
                dst_sel: 0xfac,
            },
        ];
        // (The second one read page by page: the mark goes with its sites too.)
        let bindings = anchored_checked(&plan, &expected, 2).unwrap();
        assert_eq!(rebind(&plan, &bindings), Some((expected.clone(), 2)));
        assert!(anchored_checked(&plan, &expected, 4).is_err(), "no such resource");
        plan.resources.swap(0, 1);
        for (r, s) in plan.inst_res.values_mut() {
            *r = 1 - *r;
            assert!(s.is_none());
        }
        assert_eq!(
            rebind(&plan, &bindings),
            Some((vec![expected[1].clone(), expected[0].clone()], 1))
        );
        // One the program writes goes by pages only where the backend takes such stores, and one it
        // uses with atomics nowhere (`holes::fits`).
        plan.resources[0].written = true;
        assert_eq!(rebind(&plan, &bindings).is_some(), crate::gpu::holes::written_too());
        plan.resources[0].atomic = true;
        assert!(rebind(&plan, &bindings).is_none(), "atomics are never made by pages");
        (plan.resources[0].written, plan.resources[0].atomic) = (false, false);
        // One nothing is bound for has no instruction: left out, and found again by the analysis.
        let mut with = plan.resources[0].clone();
        (with.runtime, with.written) = (true, false);
        plan.resources.push(with);
        let mut all = vec![expected[1].clone(), expected[0].clone(), NOTHING_BOUND];
        let left_out = anchored_checked(&plan, &all, 1).unwrap();
        assert_eq!(wire::canonical_bindings(left_out), wire::canonical_bindings(bindings.clone()));
        assert_eq!(rebind(&plan, &bindings), Some((all.clone(), 1)));
        all[2] = expected[0].clone();
        assert!(anchored_checked(&plan, &all, 1).is_err(), "another setting there is not left out unseen");
        plan.resources[2].runtime = false;
        assert!(rebind(&plan, &bindings).is_none(), "a resource somebody binds must be named");
        plan.resources.pop();
        let first_pc = *plan.inst_res.keys().next().unwrap();
        plan.inst_res.remove(&first_pc);
        assert!(
            rebind(&plan, &bindings).is_none(),
            "lost site must fall back"
        );
    }
    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore = "needs Vulkan capabilities; run through evo-turn and gpu.lock"]
    fn reconstructed_compute_matches_the_ordinary_key_and_spirv() {
        crate::hle::kernel::time::init();
        crate::gpu::fe2::specs_as_hosted();
        crate::gpu::vk::init().unwrap();
        let words = [0xe030_0000, 0x8000_0001, 0xbf81_0000];
        let h = crate::gpu::shaders::hash_words(&words);
        let insts = rdna::decode_program(&words).unwrap();
        crate::gpu::shaders::note_program(&words, &insts, h);
        let mode = crate::gpu::shaders::gpu_loads(h);
        let lengths = crate::gpu::shaders::gpu_lengths();
        let plan = rdna::analysis::analyze_opts(&insts, 4, 0, mode, lengths);
        assert_eq!(plan.resources.len(), 1);
        let resources = vec![ResSpec::Buffer {
            format: 0,
            dst_sel: 0,
        }];
        let mut ordinary =
            crate::gpu::shaders::compute_spec(0, h, 8, [1, 1, 1], true, resources, false);
        crate::gpu::shaders::key_learned_spec(h, &insts, &plan, &mut ordinary);
        let record = compute_record(h, &ordinary, &words, &[(mode, lengths)], 0, false).unwrap();
        let bytes = wire::encode_line(&record).unwrap();
        let wire::Recipe::Compute(c) = wire::decode_line(&bytes).unwrap().recipe else {
            panic!("compute");
        };
        let reconstructed = compute_spec(&c, &words, h, 0).unwrap();
        let ordinary_again = ordinary.clone();
        let expected_of = |s: &Spec| crate::gpu::shaders::variants_ahead(s.clone()).remove(0);
        let expected = crate::gpu::shaders::variants_ahead(ordinary);
        assert_eq!(
            reconstructed, expected,
            "current settings and resource ABI must agree"
        );
        for (a, b) in reconstructed.into_iter().zip(expected) {
            let actual = crate::gpu::shaders::translate_code_for_spec(&words, h, a).unwrap();
            let unchanged = rdna::translate::translate(&insts, &plan, &b).unwrap();
            assert_eq!(
                &*actual.spirv(),
                &unchanged.spirv,
                "same shader, byte-identical module"
            );
        }
        // How the version bound its tables is part of its key and comes back.
        for learn in [Learn::Tables(0), Learn::Pools(0), Learn::Pools(1)] {
            let ran = Spec { learn, ..expected_of(&ordinary_again) };
            let r = compute_record(h, &ran, &words, &[(mode, lengths)], 0, false).unwrap();
            let wire::Recipe::Compute(c) = wire::decode_line(&wire::encode_line(&r).unwrap()).unwrap().recipe else { panic!("compute") };
            assert_eq!(compute_spec(&c, &words, h, 0).unwrap()[0], ran);
        }
        // Unknown history follows the same object-modifier rule as old local
        // records. Known whole/partial records must stay exact.
        let mut unknown = c.clone();
        unknown.partial = None;
        let whole = compute_rows(&[&c], &words, h, 0, 0, &[]);
        let both = whole.clone().into_iter().flat_map(|s| crate::gpu::shaders::with_partial(vec![s], 1 << 5)).collect::<Vec<_>>();
        assert_eq!(compute_rows(&[&unknown], &words, h, 0, 1 << 5, &[]), both);
        assert_eq!(compute_rows(&[&unknown], &words, h, 0, 0, &[]), whole);
        assert_eq!(compute_rows(&[&c], &words, h, 0, 1 << 5, &[]), whole);
        let mut partial=c.clone();
        partial.partial=Some(true);
        let mut expected=whole[0].clone();
        crate::gpu::shaders::make_partial(&mut expected);
        assert_eq!(compute_rows(&[&partial], &words, h, 0, 1 << 5, &[]), [expected]);
        // A valid but wrong setting can only build a different native key.
        // The real dispatch still looks up its unchanged ordinary key.
        let mut other=c.clone();other.local=[2,1,1];
        let wrong_specs=compute_spec(&other,&words,h,0).unwrap();
        let real_keys:std::collections::HashSet<_>=whole.iter().flat_map(|s|crate::gpu::before_play::compute_store_keys(crate::gpu::shaders::key_for_spec(h,s))).collect();
        for s in wrong_specs {
            let key=crate::gpu::shaders::key_for_spec(h,&s);
            assert!(crate::gpu::before_play::compute_store_keys(key).iter().all(|k|!real_keys.contains(k)),"wrong settings cannot satisfy an ordinary dispatch");
        }
        let mut wrong = c.clone();
        wrong.code = wire::Fingerprint::of_words(&[0xbf810000]).unwrap();
        assert!(
            compute_spec(&wrong, &words, h, 0).is_none(),
            "fingerprint mismatch must use the ordinary fallback"
        );
        // A program known to wait for data: its entry gives the other plan's key, from the first use.
        // (s_load_dword s8, [s0:1]; the read's offset is s8, its descriptor s4 to s7.)
        let words = [0xf400_0200, 0xfa00_0000, 0xe030_0000, 0x0801_0001, 0xbf81_0000];
        let h = crate::gpu::shaders::hash_words(&words);
        let insts = rdna::decode_program(&words).unwrap();
        crate::gpu::shaders::note_program(&words, &insts, h);
        let plain = compute_key(h);
        crate::gpu::shaders::know_waiters([h]);
        assert_eq!(crate::gpu::shaders::gpu_loads(h), GpuLoads::Data);
        assert_ne!(compute_key(h), plain);
        let plan = rdna::analysis::analyze_opts(&insts, 8, 0, GpuLoads::Data, true);
        let resources = plan.resources.iter().map(|r| if r.kind == ResKind::Buffer { ResSpec::Buffer { format: 0, dst_sel: 0 } } else { ResSpec::Global }).collect();
        let mut ran = crate::gpu::shaders::compute_spec(0, h, 16, [1, 1, 1], true, resources, false);
        crate::gpu::shaders::key_learned_spec(h, &insts, &plan, &mut ran);
        let ran = crate::gpu::shaders::variants_ahead(ran).remove(0);
        let r = compute_record(h, &ran, &words, &[(GpuLoads::Data, true)], 0, true).unwrap();
        let wire::Recipe::Compute(c) = wire::decode_line(&wire::encode_line(&r).unwrap()).unwrap().recipe else { panic!("compute") };
        assert!(c.waits);
        assert_eq!(compute_spec(&c, &words, h, 0).unwrap()[0], ran);
    }
    /// The inventory of a session's programs by `PRISM_THREADS` threads (default 8) finds what one
    /// thread finds, each build once; how long it takes is printed. Local data:
    /// `PRISM_RECIPE_SOURCE`, a store with its code.
    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore]
    fn the_inventory_finds_the_same_with_any_number_of_threads() {
        crate::hle::kernel::time::init();
        crate::gpu::fe2::specs_as_hosted();
        crate::gpu::vk::init().unwrap();
        configure("PPSA38500", "01.002.001");
        let root = std::path::PathBuf::from(std::env::var_os("PRISM_RECIPE_SOURCE").expect("explicit local source"));
        let (codes, _, _) = parse_codes(&read_file(&root.join("shader-specs.code"), MAX_CODE_FILE).unwrap());
        let threads: usize = std::env::var("PRISM_THREADS").ok().map_or(8, |v| v.parse().unwrap());
        let catalog = CATALOG.get().unwrap();
        let programs: Vec<_> = codes
            .into_iter()
            .map(|(h, code)| {
                let row = catalog.compute.get(&wire::Fingerprint::of_words(&code).unwrap()).map(|r| (r[0].1.rsrc2, r[0].1.local, 0));
                (h, code, row)
            })
            .collect();
        let look = |threads: usize| {
            let inventory = crate::gpu::before_play::Inventory::new(Vec::new(), 0);
            let next = std::sync::atomic::AtomicUsize::new(0);
            let t = std::time::Instant::now();
            std::thread::scope(|s| {
                for _ in 0..threads {
                    std::thread::Builder::new()
                        .stack_size(8 << 20)
                        .spawn_scoped(s, || {
                            while let Some((h, code, row)) = programs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                                let Ok(insts) = crate::gpu::shaders::decode_named(code, *h) else { continue };
                                inventory.look_at(0, code.clone(), &insts, *h, *row);
                            }
                        })
                        .unwrap();
                }
            });
            println!("INVENTORY of {} programs by {threads} threads: {:.2} s, {} builds", programs.len(), t.elapsed().as_secs_f64(), inventory.found_ids().len());
            inventory.found_ids()
        };
        let many = look(threads);
        let one = look(1);
        assert!(many.len() > 2000);
        assert_eq!(many, one);
        // Every entry of the list whose programs are all here is among them.
        println!("INVENTORY entries installed {} of {}", SUPPLIED.lock().as_ref().unwrap().installed.len(), catalog.graphics.len());
    }

    /// What a prepared start's pause would make of a session's store, and that every compute version
    /// the session used is among it (`PRISM_RECIPE_SOURCE`, a copy: a store with its code and uses).
    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore]
    fn before_play_makes_every_used_version_and_few_others() {
        crate::hle::kernel::time::init();
        crate::gpu::fe2::specs_as_hosted();
        crate::gpu::vk::init().unwrap();
        let root = std::path::PathBuf::from(std::env::var_os("PRISM_RECIPE_SOURCE").expect("explicit local source"));
        crate::gpu::precompile::set_store(root.join("shader-specs.txt"));
        let used = crate::gpu::precompile::used::told(&std::fs::read_to_string(root.join("shader-used.txt")).unwrap());
        let (codes, _, _) = parse_codes(&read_file(&root.join("shader-specs.code"), MAX_CODE_FILE).unwrap());
        let (mut made, mut stored, mut kept, mut lost, mut nocode) = (0, 0, 0, 0, 0);
        for (h, (_, seen)) in &used {
            let Some(code) = codes.get(h) else { nocode += seen.len(); continue };
            let specs = crate::gpu::precompile::keyed_learned_specs(*h, code, 0);
            made += specs.len();
            stored += crate::gpu::precompile::recipes(*h).len();
            for s in seen {
                let want = crate::gpu::precompile::Seen::told(&s.spec(0, *h));
                if specs.iter().any(|x| crate::gpu::precompile::Seen::told(x) == want) { kept += 1 } else { lost += 1; println!("LOST {h:016x}") }
            }
        }
        println!("BEFORE PLAY: {} used programs, {stored} versions stored of them, {made} to make; used versions among those {kept}, not {lost}, without code {nocode}", used.len());
        assert_eq!(lost, 0);
        assert!(made < stored, "{made} of {stored}");
        println!("BEFORE PLAY: beyond the used versions {}", made - kept);
    }

    /// What a store's recorded versions would hold the title for: of one without a record of use
    /// nothing, of one with it what that names (`PRISM_RECIPE_SOURCE`, a copy: a store with its code).
    /// Every program of the store is looked at as when the title hands it over.
    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore]
    fn only_versions_proven_used_hold_the_title() {
        crate::hle::kernel::time::init();
        crate::gpu::fe2::specs_as_hosted();
        crate::gpu::vk::init().unwrap();
        let root = std::path::PathBuf::from(std::env::var_os("PRISM_RECIPE_SOURCE").expect("explicit local source"));
        crate::gpu::precompile::set_store(root.join("shader-specs.txt"));
        crate::gpu::precompile::load();
        let n = crate::gpu::precompile::recipe_count();
        let used = (0..n).filter(|&i| crate::gpu::precompile::recipe_used(i)).count();
        let lines = std::fs::read_to_string(root.join("shader-used.txt")).map_or(0, |t| crate::gpu::precompile::used::told_graphics(&t).len());
        println!("PROVEN: {used} of {n} graphics recipes by a record of use, which names {lines}");
        assert!(used * 100 >= lines * 95, "the record's recipes are not found again among the store's");
        let (codes, _, _) = parse_codes(&read_file(&root.join("shader-specs.code"), MAX_CODE_FILE).unwrap());
        let codes: Vec<_> = codes.into_iter().collect();
        let inventory = crate::gpu::before_play::Inventory::new(Vec::new(), 0);
        let (next, t) = (std::sync::atomic::AtomicUsize::new(0), std::time::Instant::now());
        std::thread::scope(|s| {
            for _ in 0..4 {
                std::thread::Builder::new()
                    .stack_size(8 << 20)
                    .spawn_scoped(s, || {
                        while let Some((h, code)) = codes.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                            let Ok(insts) = crate::gpu::shaders::decode_named(code, *h) else { continue };
                            inventory.look_at(0, code.clone(), &insts, *h, crate::gpu::precompile::object_like(*h));
                        }
                    })
                    .unwrap();
            }
        });
        let (pause, later) = crate::gpu::buildfirst::split_inventory(inventory.take_missing());
        println!("HOLDS THE TITLE: {} programs: {} builds in the pause, {} in the background lane, {:.1} s", codes.len(), pause.len(), later.len(), t.elapsed().as_secs_f64());
        assert_eq!(pause.is_empty(), !root.join("shader-used.txt").exists());
        assert!(pause.len() + later.len() > 0);
    }

    fn compute_key(h: u64) -> u64 {
        crate::gpu::shaders::plan_mode(h)
    }

    /// Every version a session ran (`shader-used.txt`, or the K lines of an older store) is among
    /// those the list made of them builds, all rows of its program together. Local data:
    /// `PRISM_RECIPE_SOURCE`, a store.
    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore]
    fn the_list_of_a_session_builds_the_versions_it_ran() {
        crate::hle::kernel::time::init();
        crate::gpu::fe2::specs_as_hosted();
        crate::gpu::vk::init().unwrap();
        let root = std::path::PathBuf::from(std::env::var_os("PRISM_RECIPE_SOURCE").expect("explicit local source"));
        let (codes, _, _) = parse_codes(&read_file(&root.join("shader-specs.code"), MAX_CODE_FILE).unwrap());
        let used = root.join("shader-used.txt");
        let text = std::fs::read_to_string(if used.exists() { used } else { root.join("shader-specs.txt") }).unwrap();
        let modes = [(GpuLoads::Cpu, true), (GpuLoads::Data, true), (GpuLoads::Data, false), (GpuLoads::Vsharps, true), (GpuLoads::Vsharps, false)];
        let mut programs = BTreeMap::<u64, Vec<(Spec, Option<wire::Compute>)>>::new();
        let mut no_code = 0;
        // (`PRISM_RECIPE_PART`=i/n: the i-th of n parts, for running them side by side.)
        let (part, parts) = std::env::var("PRISM_RECIPE_PART").ok().map_or((0, 1), |v| {
            let (i, n) = v.split_once('/').expect("i/n");
            (i.parse::<u64>().unwrap(), n.parse::<u64>().unwrap())
        });
        for line in text.lines() {
            let line = line.strip_prefix("U ").and_then(|l| l.split_once(' ')).map_or(line, |(_, l)| l);
            let waits = line.starts_with("W ");
            let Some((h, _, ran)) = line.strip_prefix("K ").or_else(|| line.strip_prefix("W ")).and_then(exact_portable) else { continue };
            if waits {
                crate::gpu::shaders::know_waiters([h]);
            }
            if h % parts != part { continue }
            let Some(code) = codes.get(&h) else {
                no_code += 1;
                continue;
            };
            let row = compute_record(h, &ran, code, if waits { &modes[1..2] } else { &modes[..1] }, 0, waits).map(|r| {
                let r = wire::decode_line(&wire::encode_line(&r).unwrap()).unwrap();
                let wire::Recipe::Compute(c) = r.recipe else { unreachable!() };
                c
            });
            programs.entry(h).or_default().push((ran, row));
        }
        // (What the list says; the rest of a spec is this card's and this renderer's.)
        let said = |s: &Spec| (s.cs_rsrc2, s.cs_local_size, s.wave64, s.resources.clone(), s.partial, s.batched, s.learn, s.gpu_res);
        let (mut right, mut unsaid, mut wrong, mut built) = (0, 0, Vec::new(), 0);
        for (h, versions) in &programs {
            // (As `compute` takes them: of a program that waits, that form alone.)
            let waits = versions.iter().any(|v| v.1.as_ref().is_some_and(|c| c.waits));
            let versions: Vec<_> = versions.iter().filter(|v| v.1.as_ref().is_none_or(|c| c.waits == waits)).collect();
            let rows: Vec<_> = versions.iter().filter_map(|v| v.1.as_ref()).collect();
            let specs = compute_rows(&rows, &codes[h], *h, 0, 0, &[]);
            built += specs.len();
            for (ran, row) in versions {
                if row.is_none() {
                    unsaid += 1;
                } else if specs.iter().any(|s| said(s) == said(ran)) {
                    right += 1;
                } else {
                    let near = specs.iter().find(|s| s.resources == ran.resources).map(|s| (s.partial, s.batched, s.learn, s.gpu_res));
                    wrong.push(format!("{h:016x} ran partial {} batched {} learn {:?} paged {:x}; same resources built as {near:?}", ran.partial, ran.batched, ran.learn, ran.gpu_res));
                }
            }
        }
        println!("LIST AGAINST RAN: {} programs, {right} versions built as they ran, {} not, {unsaid} the list cannot say, {no_code} without their code; {built} builds", programs.len(), wrong.len());
        wrong.iter().take(40).for_each(|w| println!("LIST WRONG {w}"));
        assert!(right > 0 && wrong.is_empty(), "{} versions that ran are not among the list's builds", wrong.len());
    }

    /// The same for the pairs a session's draws used: what the list says of a stage is what ran.
    /// A vertex stage joined from two halves is said by both and their distance, and comes back only
    /// where both are at hand.
    #[test]
    fn a_joined_vertex_stage_goes_through_the_list() {
        use crate::gpu::shaders::{FusedCode, hash_words};
        // (s_setpc_b64 s[6:7]; s_endpgm)
        let (front, back) = (Arc::new(vec![0xbe80_2006u32]), Arc::new(vec![0xbf81_0000u32]));
        let source = FusedCode { front: hash_words(&front), back: hash_words(&back), offset: 256 };
        let mut spec = Spec::compute([1, 1, 1]);
        spec.stage = rdna::translate::Stage::Vertex;
        spec.user_base = 8;
        spec.fused_back = 256;
        let mut seen = StageSeen::of(&spec);
        seen.exact = Some(spec.to_words());
        seen.fused = Some(source);
        let codes: HashMap<u64, Arc<Vec<u32>>> = [(source.front, front.clone()), (source.back, back.clone())].into();
        let code = StageCode::recorded(source.hash(), &seen, &codes).unwrap();
        let row = stage_record(&seen, &code, true).expect("a joined stage can be said");
        let halves = [&front, &back].map(|w| wire::Fingerprint::of_words(w).unwrap());
        assert_eq!(row.fused, Some(wire::Fused { front: halves[0], back: halves[1], offset: 256 }));
        assert_eq!(programs_of(&row).collect::<Vec<_>>(), halves);

        let find = |fp: &wire::Fingerprint| halves.iter().position(|h| h == fp).map(|i| [(source.front, front.clone()), (source.back, back.clone())][i].clone());
        let found = stage_code(&row, find).unwrap();
        assert_eq!(found.hash, source.hash());
        assert!(stage_code(&row, |fp| find(fp).filter(|_| *fp == halves[0])).is_none(), "one half alone is no program");
        let made = stage_spec(&row, &found, true, 0, false).unwrap();
        assert_eq!(made.fused, Some(source));
        assert_eq!(made.exact.as_deref().and_then(Spec::from_words).unwrap().fused_back, 256);

        // Another distance is another program; a distance the format cannot say, and a joined pixel stage, are left out.
        let mut other = row.clone();
        other.fused.as_mut().unwrap().offset = 512;
        assert!(stage_spec(&other, &stage_code(&other, find).unwrap(), true, 0, false).is_none());
        for offset in [258, wire::MAX_FUSED_OFFSET as u64, (-256i64) as u64] {
            assert!(StageCode::joined(FusedCode { offset, ..source }, front.clone(), back.clone()).named().is_none());
        }
        assert!(stage_record(&seen, &code, false).is_none());
    }

    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore = "explicit local shader store and GPU lock required"]
    fn the_list_of_a_session_builds_the_draws_it_ran() {
        crate::hle::kernel::time::init();
        crate::gpu::fe2::specs_as_hosted();
        crate::gpu::vk::init().unwrap();
        let root = std::path::PathBuf::from(std::env::var_os("PRISM_RECIPE_SOURCE").expect("explicit local source"));
        let (codes, _, _) = parse_codes(&read_file(&root.join("shader-specs.code"), MAX_CODE_FILE).unwrap());
        let text = std::fs::read_to_string(root.join("shader-used.txt")).unwrap();
        let said = |s: &Spec| (s.user_sgprs, s.wave64, s.resources.clone(), s.gpu_res, s.ps_inputs.clone(), s.mrt, s.learn, s.pos_xform, s.ngg_mesh, s.fused_back);
        let (mut right, mut paged, mut wrong, mut unsaid) = (0, 0, Vec::new(), BTreeMap::<&str, usize>::new());
        for line in text.lines() {
            let line = line.strip_prefix("U ").and_then(|l| l.split_once(' ')).map_or(line, |(_, l)| l);
            let Some(ran) = line.strip_prefix("G ").and_then(parse_gfx) else { continue };
            let Some(record) = graphics_record(&ran, &codes, 0) else {
                *unsaid.entry(graphics_omission(&ran, &codes)).or_default() += 1;
                continue;
            };
            let wire::Recipe::Graphics { vertex, pixel, state } = wire::decode_line(&wire::encode_line(&record).unwrap()).unwrap().recipe else { unreachable!() };
            let exact = |s: &StageSeen| s.exact.as_deref().and_then(Spec::from_words);
            let mut same = true;
            for (row, seen, h, is_vs) in [(Some(&vertex), Some(&ran.vs_seen), ran.vs, true), (pixel.as_ref(), ran.ps_seen.as_ref(), ran.ps, false)] {
                let (Some(row), Some(was)) = (row, seen.and_then(exact)) else { continue };
                paged += (was.gpu_res != 0) as usize;
                let made: Vec<_> = stage_variants(row, &StageCode::recorded(h, seen.unwrap(), &codes).unwrap(), is_vs, state.blend[0]).iter().filter_map(exact).collect();
                if !made.iter().any(|m| said(m) == said(&was)) {
                    same = false;
                    let m = made.first();
                    wrong.push(format!("{h:016x} vertex {is_vs}: ran paged {:x} learn {:?} mesh {}; built {:?}, resources alike {}", was.gpu_res, was.learn, was.ngg_mesh, m.map(|m| (m.gpu_res, m.learn, m.ngg_mesh)), m.is_some_and(|m| m.resources == was.resources)));
                }
            }
            right += same as usize;
        }
        println!("DRAWS AGAINST RAN: {right} pairs built as they ran, {} stages not, {paged} stages read page by page; the list cannot say {unsaid:?}", wrong.len());
        wrong.iter().take(40).for_each(|w| println!("DRAW WRONG {w}"));
        assert!(right > 0 && wrong.is_empty(), "{} stages that ran are not among the list's builds", wrong.len());
    }

    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore = "explicit local shader store and GPU lock required"]
    fn supplied_graphics_recipes_match_current_preparation() {
        crate::hle::kernel::time::init();
        crate::gpu::fe2::specs_as_hosted();
        crate::gpu::vk::init().unwrap();
        let root = std::path::PathBuf::from(
            std::env::var_os("PRISM_RECIPE_SOURCE").expect("explicit local source"),
        );
        let text = read_file(&root.join("shader-specs.txt"), wire::MAX_FILE_BYTES as u64).unwrap();
        let bytes = read_file(&root.join("shader-specs.code"), MAX_CODE_FILE).unwrap();
        let (codes, _, bad) = parse_codes(&bytes);
        assert_eq!(bad, 0);
        // An independently exported list can be supplied to exercise metadata
        // made by an older translator against this program's current rules.
        let portable = std::env::var_os("PRISM_RECIPE_LIST").map(|path| {
            let (book, report) = wire::read(std::io::BufReader::new(
                std::fs::File::open(path).unwrap(),
            )).unwrap();
            assert_eq!(report.skipped, 0);
            assert!(!report.limited);
            book
        });
        let (mut represented, mut same, mut samples, mut different) = (0, 0, 0, 0);
        for (row, line) in std::str::from_utf8(&text).unwrap().lines().enumerate() {
            let Some(old) = line.strip_prefix("G ").and_then(parse_gfx) else {
                continue;
            };
            let Some(record) = graphics_record(&old, &codes, row as u32) else {
                continue;
            };
            let record = if let Some(book) = portable.as_ref() {
                // Compare complete declarative inputs, never a donor runtime key.
                let Some(saved) = book.records().into_iter()
                    .find(|r| r.recipe == record.recipe) else { continue };
                saved.clone()
            } else { record };
            let bytes = wire::encode_line(&record).expect("bounded graphics metadata");
            let wire::Recipe::Graphics {
                vertex,
                pixel,
                state,
            } = wire::decode_line(&bytes).unwrap().recipe
            else {
                panic!("graphics")
            };
            if vertex.primitive.is_some() && !crate::gpu::hal::caps().mesh_shader {
                continue;
            }
            represented += 1;
            assert_eq!(valid_state(&state).unwrap(), old.state);
            // Exact donor records contain donor capability bits. The ordinary
            // current constructors provide the reference after an update.
            let donor_vertex = old.vs_seen.exact.as_deref().and_then(Spec::from_words);
            let mut ordinary = old.clone();
            ordinary.vs_seen.exact = None;
            if let Some(ps) = ordinary.ps_seen.as_mut() {
                ps.exact = None;
            }
            let (mut expected_vs, mut expected_ps) =
                super::super::super::gfx_specs(&ordinary, 0, 0).unwrap();
            if let Some(vs) = donor_vertex.filter(|s| s.ngg_mesh) {
                expected_vs.ngg_mesh = true;
                expected_vs.cs_local_size = vs.cs_local_size;
                expected_vs.cs_rsrc2 = vs.cs_rsrc2;
                expected_vs.wave_sg64 = crate::gpu::hal::translation().wave64_compute;
                expected_vs.batched = false;
                expected_vs.addresses = false;
            }
            // The draw's ps_spec sets this from current device capabilities;
            // legacy preparation's pixel_spec helper predates that repair.
            if let Some(ps) = expected_ps.as_mut() {
                ps.pops_interlock = crate::gpu::hal::translation().pixel_interlock;
            }
            let actual_vs = stage_spec(
                &vertex,
                &StageCode::recorded(old.vs, &old.vs_seen, &codes).unwrap(),
                true,
                state.blend[0],
                false,
            )
            .and_then(|s| s.exact.and_then(|w| Spec::from_words(&w)));
            let actual_ps = match pixel.as_ref() {
                Some(p) => stage_variants(p, &StageCode::one(old.ps, codes[&old.ps].clone()), false, state.blend[0])
                    .into_iter()
                    .filter_map(|s| s.exact.and_then(|w| Spec::from_words(&w)))
                    .find(|s| Some(s) == expected_ps.as_ref()),
                None => None,
            };
            if actual_vs.as_ref() != Some(&expected_vs) || actual_ps != expected_ps {
                different += 1;
                if different <= 3 {
                    eprintln!("portable mismatch row {row}: vs expected {expected_vs:?} actual {actual_vs:?}; ps expected {expected_ps:?} actual {actual_ps:?}");
                }
                continue;
            }
            same += 1;
            // Sample throughout the whole input, on the identical source words.
            if represented % 32 == 1 {
                for (hash, spec) in [(old.vs, Some(expected_vs)), (old.ps, expected_ps)] {
                    let Some(spec) = spec else { continue };
                    // (A joined program has no words of its own.)
                    let Some(code) = codes.get(&hash) else { continue };
                    let insts = crate::gpu::shaders::decode_named(code, hash).unwrap();
                    let plan = rdna::analysis::analyze_opts(
                        &insts,
                        spec.user_sgprs,
                        spec.user_base,
                        crate::gpu::shaders::gpu_loads(hash),
                        crate::gpu::shaders::gpu_lengths(),
                    );
                    let actual =
                        crate::gpu::shaders::translate_code_for_spec(code, hash, spec.clone())
                            .unwrap();
                    let expected = rdna::translate::translate(&insts, &plan, &spec).unwrap();
                    assert_eq!(&*actual.spirv(), &expected.spirv);
                    samples += 1;
                }
            }
        }
        eprintln!(
            "portable fixture: represented={represented} equal_current_specs={same} different={different} identical_modules={samples}"
        );
        assert!(represented > 0);
        assert_eq!(different, 0);
        assert!(samples > 0);
    }
    /// Recipient-side acceptance, using only explicit local code stores. No native compile.
    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore = "explicit local metadata/code corpus and GPU lock required"]
    fn portable_list_recipient_acceptance() {
        crate::hle::kernel::time::init();
        crate::gpu::fe2::specs_as_hosted();
        crate::gpu::vk::init().unwrap();
        let list = std::env::var_os("PRISM_RECIPE_LIST").expect("explicit portable list");
        let (book, report) = wire::read_asset(&std::fs::read(list).unwrap()).unwrap();
        assert_eq!(report.skipped, 0);
        assert!(!report.limited);
        let sources = std::env::var_os("PRISM_RECIPE_SOURCES").expect("explicit local code stores");
        let mut codes = BTreeMap::new();
        for root in std::env::split_paths(&sources) {
            let (local, _, bad) = parse_codes(&read_file(&root.join("shader-specs.code"), MAX_CODE_FILE).unwrap());
            assert_eq!(bad, 0);
            for (h, words) in local {
                let fp = wire::Fingerprint::of_words(&words).unwrap();
                codes.entry(fp).or_insert((h, words));
            }
        }
        // Apply the same program-wide data-waiter choice as compute(). A stale
        // plain row is superseded once the list proves that this program waits.
        let waiters: BTreeSet<_> = book.records().into_iter().filter_map(|r| match &r.recipe {
            wire::Recipe::Compute(c) if c.waits => Some(c.code), _ => None,
        }).collect();
        let use_waiters = crate::gpu::shaders::known_waiters();
        if use_waiters {
            for fp in &waiters {
                if let Some((h, _)) = codes.get(fp) { take_waiter(*h); }
            }
        }
        let (mut accepted, mut missing, mut unsupported, mut superseded) = (0, 0, 0, 0);
        for row in book.records() {
            let ok = match &row.recipe {
                wire::Recipe::Compute(c) => {
                    if c.waits != (use_waiters && waiters.contains(&c.code)) {
                        superseded += 1;
                        continue;
                    }
                    let Some((h, words)) = codes.get(&c.code) else { missing += 1; continue };
                    compute_spec(c, words, *h, 0).is_some()
                }
                wire::Recipe::Graphics {vertex, pixel, state} => {
                    let find = |fp: &wire::Fingerprint| codes.get(fp).cloned();
                    let Some(vs) = stage_code(vertex, find) else { missing += 1; continue };
                    let ps = if let Some(p) = pixel {
                        let Some(code) = stage_code(p, find) else { missing += 1; continue };
                        Some((p, code))
                    } else { None };
                    valid_state(state).is_some()
                        && stage_spec(vertex, &vs, true, state.blend[0], false).is_some()
                        && ps.is_none_or(|(p, code)| !stage_variants(p, &code, false, state.blend[0]).is_empty())
                }
            };
            if ok { accepted += 1; } else { unsupported += 1; }
        }
        println!("RECIPIENT: total={} accepted={accepted} missing_code={missing} unsupported={unsupported} superseded={superseded}", book.len());
        assert_eq!(accepted + missing + unsupported + superseded, book.len());
        assert!(accepted > 0, "no portable recipe exercised on this recipient");
    }

    #[test]
    fn approved_assets_have_only_known_fields() {
        for (_, _, text) in SHIPPED {
            let (_, r) = wire::read_asset(text).unwrap();
            assert_eq!(r.skipped, 0);
            assert!(!r.limited);
        }
    }
    #[test]
    fn empty_plan_rejects_claimed_sites_and_bad_formats() {
        let code = rdna::decode_program(&[0xbf810000]).unwrap();
        let plan = rdna::analysis::analyze_opts(&code, 0, 0, false, false);
        assert_eq!(rebind(&plan, &[]), Some((Vec::new(), 0)));
        let bindings = [wire::Binding {
            sites: vec![wire::Site {
                pc: 0,
                sampler: false,
            }],
            resource: wire::Resource::Global,
        }];
        assert!(rebind(&plan, &bindings).is_none());
        let mut s = wire::GraphicsState {
            rectangle: false,
            colors: [0; 8],
            blend: [0; 8],
            masks: [0; 8],
            depth: 0,
            topology: 2,
            depth_clamp: 0,
            fill: 0,
            places: [0; 16],
        };
        assert!(valid_state(&s).is_some());
        // (A multisampled draw's samples lie where its recipe says.)
        #[cfg(gpu_vulkan)]
        {
            let set = std::array::from_fn(|i| if i % 4 == 0 { 0x444c_c4cc } else { 0 });
            let placed = valid_state(&wire::GraphicsState { fill: 0xA0, places: set, ..s.clone() }).unwrap();
            assert_eq!(placed.sample_locs.map(|p| (p.samples, p.register_words())), Some((4, set)));
            assert!(valid_state(&wire::GraphicsState { fill: 0xA0, ..s.clone() }).unwrap().sample_locs.is_none());
        }
        s.colors[0] = u32::MAX;
        assert!(valid_state(&s).is_none());
        s.colors[0] = crate::gpu::hal::Format::D32_SFLOAT.as_raw() as u32;
        assert!(valid_state(&s).is_none());
        s.colors[0] = 0;
        s.depth = crate::gpu::hal::Format::R8G8B8A8_UNORM.as_raw() as u32;
        assert!(valid_state(&s).is_none());
    }
}
