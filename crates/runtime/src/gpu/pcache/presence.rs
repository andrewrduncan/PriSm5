//! Finished native pipelines, indexed in the existing built-ahead journal. Payloads are
//! validated once, when written or discovered; repeat comparisons check file metadata.
//! Replay retains its full checksum, fingerprint and driver validation.
use super::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::time::UNIX_EPOCH;

const MAX_LOG: u64 = 64 << 20;
const MAX_FILE: u64 = 64 << 20;
const MAX_ROWS: usize = 262_144;

#[derive(Clone, Debug, Hash, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Name { binary: bool, name: String }

impl Name {
    fn valid(&self) -> bool {
        let n = &self.name;
        n.len() <= 256 && !n.is_empty()
            && n.bytes().all(|b| b.is_ascii_hexdigit() || matches!(b, b'c' | b'g' | b'x' | b'.' | b'-' | b'p' | b'b' | b'i' | b'n' | b's' | b'h' | b'a' | b'r' | b'e' | b'd' | b'l' | b'k'))
            && (self.key().is_some()
                || self.binary && n.ends_with(".shared") && n[..n.len()-7].split('-').all(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_hexdigit()))
                || !self.binary && n.strip_suffix(".blk").is_some_and(hex16))
    }
    fn key(&self) -> Option<(char, u64)> {
        let stem = self.name.strip_suffix(if self.binary { ".pb" } else { ".bin" })?;
        let kind = *stem.as_bytes().first()? as char;
        if !matches!(kind, 'c' | 'g') { return None; }
        let key = stem.get(1..17)?;
        if !hex16(key) { return None; }
        let rest = stem.get(17..)?;
        let (variant, contract) = rest.split_once(".x").map_or((rest, None), |(a,b)| (a, Some(b)));
        if !variant.is_empty() && !variant.strip_prefix('.').is_some_and(hex16) { return None; }
        if contract.is_some_and(|s| !hex16(s)) || !self.binary && !rest.is_empty() { return None; }
        Some((kind, u64::from_str_radix(key, 16).ok()?))
    }
}
fn hex16(s: &str) -> bool { s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit()) }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Stamp { bytes: u64, modified_ns: u64 }
fn stamp(path: &Path) -> Option<Stamp> {
    let m = std::fs::symlink_metadata(path).ok()?;
    if !m.is_file() || m.len() == 0 { return None; }
    Some(Stamp { bytes: m.len(), modified_ns: m.modified().ok()?.duration_since(UNIX_EPOCH).ok()?.as_nanos().try_into().ok()? })
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    scope: String, file: Name, stamp: Stamp, dependencies: Vec<Name>,
    #[serde(default, skip_serializing_if="Option::is_none")]
    bundle: Option<dsconfig::shader_waves::Location>,
}

#[derive(Clone)]
struct Config {
    cache: PathBuf,
    binaries: PathBuf,
    journal: PathBuf,
    head: String,
    scope: String,
    global: Option<Vec<u8>>,
    vendor: u32,
    device: u32,
    uuid: [u8; 16],
    migrate: bool,
    bundles: Option<Arc<dsconfig::shader_waves::Store>>,
}
impl Config {
    fn current() -> Option<Self> {
        if !crate::gpu::hal::ready() { return None; }
        let cache = DIR.get()?.clone();
        let binaries = BIN_DIR.get()?.clone();
        let journal = crate::gpu::before_play::record_path()?;
        crate::gpu::before_play::ensure_record();
        let head = crate::gpu::before_play::record_head();
        let text = crate::gpu::before_play::record_text().ok()?;
        if text.lines().next() != Some(head.as_str()) { return None; }
        let migrate = !text.lines().any(|l| l == "# native receipts only");
        let mut digest = dsconfig::sha::Sha256::new().ok()?;
        digest.update(head.as_bytes()).ok()?;
        let scope = dsconfig::sha::hex(&digest.finish().ok()?);
        let c = ctx();
        let p = unsafe { c.instance.get_physical_device_properties(c.pdev) };
        Some(Self { cache, binaries, journal, head, scope, global: c.pbin.as_ref().map(|p| p.global.clone()), vendor: p.vendor_id, device: p.device_id, uuid: p.pipeline_cache_uuid, migrate, bundles: current_bundles() })
    }
    fn path(&self, n: &Name) -> PathBuf { (if n.binary { &self.binaries } else { &self.cache }).join(&n.name) }
    fn name(&self, p: &Path) -> Option<Name> {
        let binary = if p.parent()? == self.binaries { true } else if p.parent()? == self.cache { false } else { return None };
        let n = Name { binary, name: p.file_name()?.to_str()?.to_owned() };
        n.valid().then_some(n)
    }
    fn member(&self, n: &Name) -> String { format!("{}/{}",if n.binary {"binaries"} else {"pipelines"},n.name) }
    fn bundled(&self, n: &Name) -> Option<dsconfig::shader_waves::Location> {
        self.bundles.as_ref()?.location(&self.scope,&self.member(n)).cloned()
    }
    fn source_stamp(&self, n: &Name, bundle: Option<&dsconfig::shader_waves::Location>, stats: &mut HashMap<PathBuf,Option<Stamp>>) -> Option<Stamp> {
        let path = if let Some(l)=bundle {
            if self.bundled(n).as_ref()!=Some(l) { return None; }
            self.bundles.as_ref()?.archive_path(l).ok()?
        } else { self.path(n) };
        *stats.entry(path.clone()).or_insert_with(||stamp(&path))
    }
    fn receipt_current(&self, r: &Receipt, stats: &mut HashMap<PathBuf,Option<Stamp>>) -> bool {
        r.scope==self.scope && self.source_stamp(&r.file,r.bundle.as_ref(),stats)==Some(r.stamp)
    }
    fn backing(&self, n: &Name) -> Option<(Stamp,Option<dsconfig::shader_waves::Location>)> {
        match std::fs::symlink_metadata(self.path(n)) {
            Ok(_) => Some((stamp(&self.path(n))?,None)),
            Err(e) if e.kind()==std::io::ErrorKind::NotFound => {
                let l=self.bundled(n)?;
                let st=self.source_stamp(n,Some(&l),&mut HashMap::new())?;
                Some((st,Some(l)))
            },
            Err(_)=>None,
        }
    }
    fn selected_backing(&self, n: &Name, known: Option<&Receipt>) -> Option<(Stamp,Option<dsconfig::shader_waves::Location>)> {
        if let Some(r)=known.filter(|r|self.receipt_current(r,&mut HashMap::new())) {
            return Some((r.stamp,r.bundle.clone()));
        }
        if let Some(l)=self.bundled(n) {
            if let Some(st)=self.source_stamp(n,Some(&l),&mut HashMap::new()){return Some((st,Some(l)));}
        }
        self.backing(n)
    }
    fn read_backing(&self, n: &Name, backing: &(Stamp,Option<dsconfig::shader_waves::Location>)) -> Option<Vec<u8>> {
        match &backing.1 {
            Some(l)=>self.bundles.as_ref()?.read_location(l).ok(),
            None=>read(&self.path(n)),
        }
    }
    fn read_selected(&self, n: &Name, known: Option<&Receipt>) -> Option<(Vec<u8>,(Stamp,Option<dsconfig::shader_waves::Location>))> {
        let source=self.selected_backing(n,known)?;
        Some((self.read_backing(n,&source)?,source))
    }
    fn read_name(&self, n: &Name) -> Option<Vec<u8>> {self.read_selected(n,None).map(|(bytes,_)|bytes)}
    fn shared_at(&self, n: &Name, source: &(Stamp,Option<dsconfig::shader_waves::Location>)) -> Option<Vec<u8>> {
        let mut bytes=self.read_backing(n,source)?;
        let end=bytes.len().checked_sub(8)?;
        if fnv64(&bytes[..end])!=u64::from_le_bytes(bytes[end..].try_into().ok()?) {return None;}
        bytes.truncate(end); Some(bytes)
    }
    #[cfg(test)]
    fn shared(&self, n: &Name) -> Option<Vec<u8>> {self.shared_at(n,&self.selected_backing(n,None)?)}

}

fn current_bundles() -> Option<Arc<dsconfig::shader_waves::Store>> {
    if std::env::var("DS_SHADER_WAVES").ok().as_deref()==Some("0") {return None;}
    let root=crate::gpu::precompile::store_dir()?;
    let (title,version)=dsconfig::game::param_from(crate::game::source()).ok()?;
    if let Some(store)=crate::gpu::wave_store::prefetched(&root,&title,&version){return Some(store);}
    match dsconfig::shader_waves::Store::open(&root,&title,&version) {
        Ok(mut store)=>{
            if store.waves().is_empty(){
                let scope=dsconfig::shader_waves::build_scope(&crate::gpu::before_play::record_head()).ok()?;
                if let Err(e)=store.inherit_available(&scope){crate::warn!("older shader versions unavailable ({e}); missing entries will rebuild");}
            }
            Some(Arc::new(store))
        },
        Err(e)=>{crate::warn!("shader wave index unavailable ({e}); using individual files");None},
    }
}

/// Used only after an ordinary native-file read reports NotFound. Replay still checks its
/// own driver, native creation fingerprint and checksum after the archive's content hash.
pub(super) fn bundle_read(path: &Path) -> Option<std::io::Result<Vec<u8>>> {
    let c=config()?;let n=c.name(path)?;let store=c.bundles.as_ref()?;
    let l=store.location(&c.scope,&c.member(&n))?;
    Some(store.read_location(l))
}
pub(super) fn bundle_prefix(path: &Path, count: usize) -> Option<std::io::Result<Vec<u8>>> {
    let c=config()?;let n=c.name(path)?;let store=c.bundles.as_ref()?;
    store.location(&c.scope,&c.member(&n))?;
    Some(store.read_prefix(&c.scope,&c.member(&n),count))
}

fn preferred_bundle(path: &Path) -> Option<(Config,dsconfig::shader_waves::Location)> {
    let c=config()?;let name=c.name(path)?;
    let r=INDEX.lock().as_ref()?.files.get(&name).cloned();
    let (_,bundle)=c.selected_backing(&name,r.as_ref())?;
    Some((c,bundle?))
}
pub(super) fn preferred_bundle_read(path: &Path) -> Option<std::io::Result<Vec<u8>>> {
    let(c,l)=preferred_bundle(path)?;Some(c.bundles.as_ref()?.read_location(&l))
}
pub(super) fn preferred_bundle_prefix(path: &Path, count: usize) -> Option<std::io::Result<Vec<u8>>> {
    let(c,_)=preferred_bundle(path)?;let n=c.name(path)?;
    Some(c.bundles.as_ref()?.read_prefix(&c.scope,&c.member(&n),count))
}

/// The complete native creation contract belongs in the same journal header as the
/// translator and driver. No device access before initialization (ordinary CPU tests).
pub(crate) fn presence_scope() -> String {
    if !crate::gpu::hal::ready() { return String::new(); }
    let c = ctx();
    let p = unsafe { c.instance.get_physical_device_properties(c.pdev) };
    let mode = match &c.pbin { Some(p) => format!("binaries {}", hex(&p.global)), None => "pipeline cache data".into() };
    format!("{:08x}:{:08x} driver {:08x}; {mode}",p.vendor_id,p.device_id,p.driver_version)
}

struct State { config: Config, files: HashMap<Name, Receipt>, retiring: bool }
static INDEX: Mutex<Option<State>> = Mutex::new(None);

fn load(config: &Config) -> HashMap<Name, Receipt> {
    use std::io::Read;
    let mut bytes = Vec::new();
    let Some(()) = std::fs::File::open(&config.journal).ok().and_then(|f| f.take(MAX_LOG + 1).read_to_end(&mut bytes).ok().map(|_| ())) else { return HashMap::new() };
    if bytes.len() as u64 > MAX_LOG { return HashMap::new(); }
    let Ok(text) = std::str::from_utf8(&bytes) else { return HashMap::new() };
    let mut lines = text.lines();
    if lines.next() != Some(config.head.as_str()) { return HashMap::new(); }
    let mut out = HashMap::new();
    for line in lines.take(MAX_ROWS * 4) {
        let Some(json) = line.strip_prefix("F1 ").and_then(|l| l.strip_suffix(" .")) else { continue };
        if json.len() > 16_384 { continue; }
        let Ok(r) = serde_json::from_str::<Receipt>(json) else { continue };
        if r.scope != config.scope || !r.file.valid() || r.dependencies.len() > 64
            || r.dependencies.iter().any(|n| !n.valid() || n.key().is_some()) { continue; }
        if out.len() >= MAX_ROWS && !out.contains_key(&r.file) { break; }
        out.insert(r.file.clone(), r);
    }
    out
}
fn config() -> Option<Config> {
    let mut state = INDEX.lock();
    if state.is_none() {
        let c = Config::current()?;
        let files = load(&c);
        *state = Some(State { config: c, files, retiring: false });
    }
    Some(state.as_ref()?.config.clone())
}
fn line(r: &Receipt) -> String { format!("F1 {} .\n", serde_json::to_string(r).expect("file receipt")) }
fn publish(c: &Config, r: Receipt) {
    {
        let mut state = INDEX.lock();
        let Some(s) = state.as_mut().filter(|s| s.config.scope == c.scope) else { return };
        if s.retiring || !s.config.receipt_current(&r,&mut HashMap::new()) { return; }
        if s.files.len() >= MAX_ROWS && !s.files.contains_key(&r.file) { return; }
        s.files.insert(r.file.clone(), r.clone());
    }
    let path = c.journal.clone();
    let row = line(&r);
    crate::gpu::aside::later(move || {
        let latest=INDEX.lock().as_ref().is_some_and(|s|s.files.get(&r.file)==Some(&r));
        if !latest {return;}
        let _ = crate::gpu::before_play::append_record(&path, &row, false);
    });
}
fn read(path: &Path) -> Option<Vec<u8>> {
    use std::io::Read;
    if stamp(path)?.bytes > MAX_FILE { return None; }
    let mut b = Vec::new();
    std::fs::File::open(path).ok()?.take(MAX_FILE + 1).read_to_end(&mut b).ok()?;
    (b.len() as u64 <= MAX_FILE).then_some(b)
}

fn validate(c: &Config, name: &Name, bytes: &[u8], known: impl Fn(&Name) -> Option<Receipt>) -> Option<Vec<Receipt>> {
    validate_from(c,name,bytes,c.backing(name)?,known)
}
fn validate_from(c: &Config, name: &Name, bytes: &[u8], source: (Stamp,Option<dsconfig::shader_waves::Location>), known: impl Fn(&Name) -> Option<Receipt>) -> Option<Vec<Receipt>> {
    let mut dependencies = Vec::new();
    let mut extra = Vec::new();
    if name.key().is_none() { return None; }
    if name.binary {
        let global = c.global.as_ref()?;
        let at = 12usize.checked_add(global.len())?;
        let fp = u64::from_le_bytes(bytes.get(at..at+8)?.try_into().ok()?);
        let parts = decode_pb(bytes, global, fp)?;
        for part in parts {
            match part {
                super::super::vk::pbin::Part::Own(_, data) if !data.is_empty() => {},
                super::super::vk::pbin::Part::Shared(key, hash) => {
                    let dep = Name { binary: true, name: shared_name(global, &key, hash) };
                    let (st,bundle) = c.selected_backing(&dep,known(&dep).as_ref())?;
                    if !known(&dep).is_some_and(|r| r.scope == c.scope && r.stamp == st && r.bundle == bundle) {
                        let d = c.shared_at(&dep,&(st,bundle.clone()))?;
                        if hash.is_some_and(|h| fnv64(&d) != h) { return None; }
                        extra.push(Receipt { scope: c.scope.clone(), file: dep.clone(), stamp: st, dependencies: Vec::new(), bundle: bundle.clone() });
                    }
                    dependencies.push(dep);
                },
                _ => return None,
            }
        }
    } else {
        if c.global.is_some() { return None; }
        let mut prefix = [0u8; 32];
        let total;
        if bytes.starts_with(MAGIC) {
            let o = u32::from_le_bytes(bytes.get(8..12)?.try_into().ok()?) as usize;
            let n = u32::from_le_bytes(bytes.get(12..16)?.try_into().ok()?) as usize;
            let h = u64::from_le_bytes(bytes.get(16..24)?.try_into().ok()?);
            let dep = Name { binary: false, name: format!("{h:016x}.blk") };
            let (st,bundle) = c.selected_backing(&dep,known(&dep).as_ref())?;
            let rest = bytes.get(HEADER..)?;
            if o > rest.len() || bundle.as_ref().map_or(st.bytes,|l|l.bytes) != n as u64 { return None; }
            let trusted = known(&dep).is_some_and(|r| r.scope == c.scope && r.stamp == st && r.bundle == bundle);
            let block = if !trusted || o < 32 {
                let b = c.read_backing(&dep,&(st,bundle.clone()))?;
                if b.len() != n || hash64(&b) != h { return None; }
                Some(b)
            } else { None };
            if o >= 32 { prefix.copy_from_slice(rest.get(..32)?); }
            else {
                let b = block.as_ref()?;
                let first: Vec<_> = rest.get(..o)?.iter().chain(b).chain(rest.get(o..)?).take(32).copied().collect();
                prefix.copy_from_slice(first.get(..32)?);
            }
            total = rest.len().checked_add(n)?;
            if !trusted { extra.push(Receipt { scope: c.scope.clone(), file: dep.clone(), stamp: st, dependencies: Vec::new(), bundle: bundle.clone() }); }
            dependencies.push(dep);
        } else { prefix.copy_from_slice(bytes.get(..32)?); total = bytes.len(); }
        let word = |at| Some(u32::from_le_bytes(prefix.get(at..at+4)?.try_into().ok()?));
        if total <= 32 || word(0)? < 32 || word(0)? as usize > total
            || word(4)? != 1 || word(8)? != c.vendor || word(12)? != c.device
            || prefix.get(16..32)? != c.uuid { return None; }
    }
    extra.push(Receipt{scope:c.scope.clone(),file:name.clone(),stamp:source.0,dependencies,bundle:source.1});
    Some(extra)
}

/// Called after atomic pipeline-file publication, regardless of its producer. Only small
/// receipts enter the asynchronous journal queue; shader payloads are never copied there.
pub(super) fn written(path: &Path, bytes: &[u8]) {
    let Some(c) = config() else { return };
    let Some(name) = c.name(path).filter(|n| n.key().is_some()) else { return };
    // Dependency receipts are infrequent; clone only those named by this pipeline in validate.
    if let Some(rows) = validate(&c, &name, bytes, |n| INDEX.lock().as_ref().and_then(|s| s.files.get(n).cloned())) {
        for r in rows { publish(&c, r); }
    }
}

/// Cache-use timestamps are changed by our own touch worker. Keep the already validated
/// receipt current without rereading its payload. Unknown files are validated by snapshot.
pub(super) fn touched(path: &Path) {
    let Some(c) = config() else { return };
    let Some(name) = c.name(path) else { return };
    let r = INDEX.lock().as_ref().and_then(|s| s.files.get(&name).cloned());
    if let (Some(mut r), Some(st)) = (r, stamp(path)) {
        if r.bundle.is_none() && st.bytes == r.stamp.bytes { r.stamp = st; publish(&c, r); }
    }
}

fn scan(c: &Config, known: &HashMap<Name, Receipt>) -> Option<(HashSet<(char,u64)>, Vec<Receipt>, usize)> {
    let dir = if c.global.is_some() { &c.binaries } else { &c.cache };
    let mut names=HashSet::new();
    match std::fs::read_dir(dir) {
        Ok(entries)=>for e in entries.take(MAX_ROWS*2) {
            if let Some(n)=c.name(&e.ok()?.path()).filter(|n|n.key().is_some()){names.insert(n);}
        },
        Err(e) if e.kind()==std::io::ErrorKind::NotFound=>{},
        Err(_)=>return None,
    }
    if let Some(store)=&c.bundles {
        for (member,_) in store.members(&c.scope) {
            let (dir,name)=member.split_once('/')?;
            let n=Name{binary:dir=="binaries",name:name.into()};
            if n.valid() && n.key().is_some() && n.binary==c.global.is_some(){names.insert(n);}
            if names.len()>MAX_ROWS {return None;}
        }
    }
    let mut present=HashSet::new();let mut learned=Vec::new();let mut opens=0;
    let mut stats=HashMap::<PathBuf,Option<Stamp>>::new();
    for name in names {
        let reusable=known.get(&name).is_some_and(|r| c.receipt_current(r,&mut stats)
            && r.dependencies.iter().all(|n|known.get(n).is_some_and(|r|c.receipt_current(r,&mut stats))));
        if reusable {present.insert(name.key()?);continue;}
        // The archive index carries an explicit current scope. Unscoped loose files retain
        // their existing migration policy; a bundle can recover an interrupted receipt.
        if !c.migrate && c.bundled(&name).is_none() {continue;}
        opens+=1;
        let Some((bytes,source))=c.read_selected(&name,known.get(&name))else{continue};
        if let Some(rows)=validate_from(c,&name,&bytes,source,|n|known.get(n).cloned()){
            present.insert(name.key()?);learned.extend(rows);
        }
    }
    Some((present,learned,opens))
}

pub(crate) fn snapshot() -> Option<HashSet<(char,u64)>> {
    let c = config()?;
    let known = INDEX.lock().as_ref()?.files.clone();
    let start = std::time::Instant::now();
    let (keys, learned, opens) = scan(&c, &known)?;
    for r in learned { publish(&c, r); }
    crate::info!("preparation presence: {} native keys, {} payloads validated, {:.3} ms", keys.len(), opens, start.elapsed().as_secs_f64()*1000.0);
    Some(keys)
}

pub(crate) fn prepared_rows(key: (char,u64)) -> Option<String> {
    let c = config()?;
    let (kind, translation) = key;
    let keys = if kind == 'c' { crate::gpu::before_play::compute_store_keys(translation).to_vec() }
        else if kind == 'g' { vec![translation] } else { return None };
    for key in keys {
        let base = if c.global.is_some() { c.binaries.join(format!("{kind}{key:016x}.pb")) } else { c.cache.join(format!("{kind}{key:016x}.bin")) };
        let path = if let Some(global) = &c.global { own_path(base, global) } else { base };
        let Some(name) = c.name(&path) else { continue };
        let remembered=INDEX.lock().as_ref().and_then(|s|s.files.get(&name).cloned());
        let Some((bytes,source)) = c.read_selected(&name,remembered.as_ref()) else { continue };
        if let Some(rows) = validate_from(&c, &name, &bytes, source, |n| INDEX.lock().as_ref().and_then(|s| s.files.get(n).cloned())) {
            let text = rows.iter().map(line).collect();
            for r in rows { publish(&c, r); }
            return Some(text);
        }
    }
    None
}

#[derive(Debug,Default)]
pub(crate) struct ArchivedWave { pub archive_bytes: u64, pub retired_bytes: u64, pub native_files: usize }

struct Retiring { journal: PathBuf }
impl Retiring {
    fn new(c: &Config) -> Self {
        if let Some(s)=INDEX.lock().as_mut().filter(|s|s.config.journal==c.journal){s.retiring=true;}
        Self{journal:c.journal.clone()}
    }
}
impl Drop for Retiring {
    fn drop(&mut self){if let Some(s)=INDEX.lock().as_mut().filter(|s|s.config.journal==self.journal){s.retiring=false;}}
}
fn archive_config(c: &Config, known: &HashMap<Name,Receipt>, programs: &[String], wanted: &[(char,u64)], retire: bool) -> std::io::Result<(Config,Vec<Receipt>,ArchivedWave)> {
    archive_config_kind(c,known,programs,wanted,retire,false)
}
fn archive_config_kind(c: &Config, known: &HashMap<Name,Receipt>, programs: &[String], wanted: &[(char,u64)], retire: bool, singles:bool) -> std::io::Result<(Config,Vec<Receipt>,ArchivedWave)> {
    let fail=|s|std::io::Error::other(s);
    let mut eligible=HashSet::new();
    let mut stats=HashMap::new();
    let mut by_key=HashMap::<(char,u64),Vec<&Receipt>>::new();
    for r in known.values(){if let Some(key)=r.file.key(){by_key.entry(key).or_default().push(r);}}
    for &(kind,key) in wanted {
        let candidates=if kind=='c' {crate::gpu::before_play::compute_store_keys(key).to_vec()} else if kind=='g' {vec![key]} else {return Err(fail("invalid native wave kind"));};
        let mut found=false;
        for r in candidates.iter().flat_map(|key|by_key.get(&(kind,*key)).into_iter().flatten()).copied() {
            if !c.receipt_current(r,&mut stats) {continue;}
            if !r.dependencies.iter().all(|n|known.get(n).is_some_and(|r|c.receipt_current(r,&mut stats))){continue;}
            found=true;eligible.insert(r.file.clone());eligible.extend(r.dependencies.iter().cloned());
        }
        if !found{return Err(fail("wave has an unfinished native build"));}
    }
    let mut store=c.bundles.as_ref().ok_or_else(||fail("wave store unavailable"))?.reopen()?;
    store.describe_scope(&c.scope,&c.head)?;
    let mut files=Vec::new();let mut refs=Vec::new();let mut selected=Vec::new();
    for n in eligible {
        let r=known.get(&n).ok_or_else(||fail("native dependency has no receipt"))?;
        if r.bundle.is_some(){refs.push(c.member(&n));} else {files.push((c.member(&n),c.path(&n)));}
        selected.push(r.clone());
    }
    // Off keeps the loose file even after an archive receipt is published. If On is
    // chosen later, remove that duplicate only after proving its bytes still match.
    let mut retirement=Vec::new();
    if retire {for r in &selected {
        let path=c.path(&r.file);
        if r.bundle.is_none(){retirement.push((path,r.stamp));}
        else if let Some(st)=stamp(&path){
            if read(&path).zip(c.read_name(&r.file)).is_some_and(|(loose,archived)|loose==archived){retirement.push((path,st));}
        }
    }}
    let bytes=if singles{store.pack_singles(&c.scope,&files,&refs)?}else{store.pack_with_refs(programs,&c.scope,&files,&refs)?};
    let mut next=c.clone();next.bundles=Some(Arc::new(store));
    // No native writer/touch can change a single between this validation and retirement.
    if !crate::gpu::aside::flush(std::time::Duration::from_secs(2)){return Err(fail("native journal still has pending writes"));}
    let _files=FILES.write();
    let _retiring=Retiring::new(c);
    let mut now=HashMap::new();
    if selected.iter().any(|r|!c.receipt_current(r,&mut now)){return Err(fail("native files changed while packing; originals retained"));}
    let head={
        use std::io::{BufRead,Read};
        let mut head=String::new();
        std::io::BufReader::new(std::fs::File::open(&c.journal)?.take(8192)).read_line(&mut head)?;
        if !head.ends_with('\n'){return Err(fail("incomplete native journal identity"));}
        head.trim_end_matches(['\r','\n']).to_owned()
    };
    if head!=c.head {return Err(fail("native journal identity changed while packing"));}
    let mut rows=Vec::new();
    for r in &selected {
        let l=next.bundled(&r.file).ok_or_else(||fail("packed native member missing"))?;
        let st=next.source_stamp(&r.file,Some(&l),&mut HashMap::new()).ok_or_else(||fail("packed native archive missing"))?;
        rows.push(Receipt{scope:c.scope.clone(),file:r.file.clone(),stamp:st,dependencies:r.dependencies.clone(),bundle:Some(l)});
    }
    if !rows.is_empty(){crate::gpu::before_play::append_record(&c.journal,&rows.iter().map(line).collect::<String>(),true)?;}
    if let Some(s)=INDEX.lock().as_mut().filter(|s|s.config.journal==c.journal && s.config.scope==c.scope) {
        s.config=next.clone();for r in &rows{s.files.insert(r.file.clone(),r.clone());}
    }
    let mut report=ArchivedWave{archive_bytes:bytes,retired_bytes:0,native_files:rows.len()};
    if retire {
        for (path,st) in retirement {
            if stamp(&path)==Some(st) && std::fs::remove_file(path).is_ok(){report.retired_bytes+=st.bytes;}
        }
        #[cfg(unix)]
        for dir in [&c.cache,&c.binaries]{if dir.exists(){std::fs::File::open(dir)?.sync_all()?;}}
    }
    Ok((next,rows,report))
}

/// A completed, quiescent wave only. Never called by a parallel renderer worker or during
/// the build pause. The caller supplies code fingerprints and wanted native receipt keys.
pub(crate) fn archive_finished_wave(programs: &[String], wanted: &[(char,u64)], retire: bool) -> std::io::Result<ArchivedWave> {
    if READ_ONLY.load(Ordering::Relaxed) || crate::gpu::buildfirst::held() || CREATING.load(Ordering::Relaxed)!=0 {
        return Err(std::io::Error::other("native store is not quiescent"));
    }
    let _=snapshot().ok_or_else(||std::io::Error::other("native store index unavailable"))?;
    let c=config().ok_or_else(||std::io::Error::other("native store unavailable"))?;
    let known=INDEX.lock().as_ref().ok_or_else(||std::io::Error::other("native store index unavailable"))?.files.clone();
    let (_,_,mut report)=archive_config(&c,&known,programs,wanted,retire)?;
    if retire && c.global.is_some() {
        match crate::gpu::trcache::notes::retire(wanted){
            Ok(bytes)=>report.retired_bytes+=bytes,
            Err(e)=>crate::warn!("intermediate translation files kept: {e}"),
        }
    }
    Ok(report)
}

/// The session's really used pipeline keys only: the native directory can be shared by
/// several titles. Late singles are marked separately from handed-over program sets.
pub(crate) fn archive_late_singles(used:&[(char,u64)],retire:bool)->std::io::Result<ArchivedWave>{
    if READ_ONLY.load(Ordering::Relaxed) || crate::gpu::buildfirst::held() || CREATING.load(Ordering::Relaxed)!=0{return Err(std::io::Error::other("native store is not quiescent"));}
    let ready=snapshot().ok_or_else(||std::io::Error::other("native store index unavailable"))?;
    let keys=used.iter().copied().filter(|k|ready.contains(k)).collect::<Vec<_>>();
    if keys.is_empty(){return Ok(ArchivedWave::default());}
    let c=config().ok_or_else(||std::io::Error::other("native store unavailable"))?;
    let known=INDEX.lock().as_ref().ok_or_else(||std::io::Error::other("native store index unavailable"))?.files.clone();
    let(_,_,mut report)=archive_config_kind(&c,&known,&[],&keys,retire,true)?;
    if retire && c.global.is_some(){match crate::gpu::trcache::notes::retire(&keys){Ok(n)=>report.retired_bytes+=n,Err(e)=>crate::warn!("intermediate translation files kept: {e}"),}}
    Ok(report)
}

/// Only the normal-exit caller after a successful start, with no compile or pause in flight.
pub(crate) fn cleanup_old_versions() -> std::io::Result<dsconfig::shader_waves::Cleanup> {
    if READ_ONLY.load(Ordering::Relaxed) || crate::gpu::buildfirst::held() || CREATING.load(Ordering::Relaxed)!=0 {
        return Err(std::io::Error::other("native store is not quiescent"));
    }
    let c=config().ok_or_else(||std::io::Error::other("native store unavailable"))?;
    let mut store=c.bundles.as_ref().ok_or_else(||std::io::Error::other("wave store unavailable"))?.reopen()?;
    if !store.waves().iter().any(|w|w.scope==c.scope && !w.members.is_empty()) {
        return Err(std::io::Error::other("no complete native wave in current scope"));
    }
    // Old receipts remain rebuildable index hints. Reload against the new archive locations.
    let _files=FILES.write();
    let report=store.remove_old_versions(&c.scope)?;
    if let Some(s)=INDEX.lock().as_mut(){s.config.bundles=Some(Arc::new(store));}
    Ok(report)
}
pub(crate) fn cleanup_wave_intermediates()->std::io::Result<u64>{
    if READ_ONLY.load(Ordering::Relaxed) || crate::gpu::buildfirst::held() || CREATING.load(Ordering::Relaxed)!=0{return Err(std::io::Error::other("native store is not quiescent"));}
    let Some(c)=config() else{return Ok(0)};
    c.bundles.as_ref().map_or(Ok(0),|s|s.clean_intermediate_archives())
}

#[cfg(test)]
mod tests {
    use super::*;
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    struct Fixture { root: PathBuf, c: Config }
    impl Drop for Fixture { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.root); } }
    fn fixture() -> Fixture {
        let base = std::env::var_os("CARGO_TARGET_DIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let root = base.join(format!("presence-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let c = Config { cache: root.join("pipelines"), binaries: root.join("pipelines/binaries"), journal: root.join("built-ahead.txt"), head: "# test translator and driver".into(), scope: "test-scope".into(), global: Some(vec![7;36]), vendor: 0x1002, device: 1, uuid: [9;16], migrate: true, bundles: None };
        std::fs::create_dir_all(&c.binaries).unwrap();
        std::fs::write(&c.journal, format!("{}\n",c.head)).unwrap();
        Fixture { root, c }
    }
    fn pipeline(c: &Config, key: u64) -> Name {
        let name = Name { binary:true, name:format!("g{key:016x}.pb") };
        let bytes = encode_pb_with(c.global.as_ref().unwrap(), key, &[(vec![1;8], vec![2;64])], |_,_| true).unwrap();
        std::fs::write(c.path(&name), bytes).unwrap();
        name
    }
    fn indexed(c: &Config) -> HashMap<Name,Receipt> {
        let (_, rows, _) = scan(c,&HashMap::new()).unwrap();
        rows.into_iter().map(|r| (r.file.clone(),r)).collect()
    }
    fn write_book(c: &Config, files: &HashMap<Name,Receipt>) {
        let mut text = format!("{}\n",c.head);
        for r in files.values() { text.push_str(&line(r)); }
        std::fs::write(&c.journal,text).unwrap();
    }
    #[test]
    fn a_draws_finished_pipeline_does_not_need_a_whole_program_receipt() {
        let f=fixture(); pipeline(&f.c,1); pipeline(&f.c,2);
        let legacy=crate::gpu::before_play::parse_record(&std::fs::read_to_string(&f.c.journal).unwrap(),&f.c.head);
        assert!(legacy.is_empty(),"the old whole-object view misses the draw's files");
        let (keys,rows,opens)=scan(&f.c,&HashMap::new()).unwrap();
        assert_eq!(keys,HashSet::from([('g',1),('g',2)]));
        assert_eq!((rows.len(),opens),(2,2));
    }
    #[test]
    fn indexed_comparison_does_not_open_payloads_and_deletion_is_missing() {
        let f=fixture();let a=pipeline(&f.c,1);pipeline(&f.c,2);
        let files=indexed(&f.c);write_book(&f.c,&files);
        let loaded=load(&f.c);
        let (keys,rows,opens)=scan(&f.c,&loaded).unwrap();
        assert_eq!((keys.len(),rows.len(),opens),(2,0,0));
        std::fs::remove_file(f.c.path(&a)).unwrap();
        let (keys,_,opens)=scan(&f.c,&loaded).unwrap();
        assert_eq!(keys,HashSet::from([('g',2)]));assert_eq!(opens,0);
        std::fs::remove_dir_all(&f.c.binaries).unwrap();
        assert!(scan(&f.c,&loaded).unwrap().0.is_empty());
    }
    #[test]
    fn renderer_variant_names_remain_present_without_rebuilding() {
        let f=fixture();
        for key in 1..=4 {
            let base=pipeline(&f.c,key);
            let path=if key%2==0 { f.c.binaries.join(variant_name('g',key,key)) } else { f.c.path(&base) };
            let path=if key>=3 { contract_path(&path,f.c.global.as_ref().unwrap()) } else { path };
            if path!=f.c.path(&base) { std::fs::rename(f.c.path(&base),&path).unwrap(); }
            let name=f.c.name(&path).expect("the renderer's own published filename");
            assert_eq!(name.key(),Some(('g',key)));
        }
        let (keys,rows,opens)=scan(&f.c,&HashMap::new()).unwrap();
        assert_eq!(keys,HashSet::from([('g',1),('g',2),('g',3),('g',4)]));
        assert_eq!((rows.len(),opens),(4,4));
        let known=rows.into_iter().map(|r|(r.file.clone(),r)).collect();
        let (keys,rows,opens)=scan(&f.c,&known).unwrap();
        assert_eq!((keys.len(),rows.len(),opens),(4,0,0));
    }
    #[test]
    fn a_finished_pipeline_in_a_bundle_remains_present_after_retiring_its_single() {
        let mut f=fixture();
        f.c.scope=dsconfig::shader_waves::build_scope(&f.c.head).unwrap();
        let a=pipeline(&f.c,1); let b=pipeline(&f.c,2);
        let bytes=std::fs::read(f.c.path(&a)).unwrap();
        let mut store=dsconfig::shader_waves::Store::open(&f.root,"TEST00001","1").unwrap();
        let fp=dsconfig::shader_waves::program_fingerprint(&[1,2,3]).unwrap();
        store.pack(&[fp],&f.c.scope,&[(format!("binaries/{}",a.name),f.c.path(&a)),(format!("binaries/{}",b.name),f.c.path(&b))]).unwrap();
        f.c.bundles=Some(Arc::new(store));
        std::fs::remove_file(f.c.path(&a)).unwrap(); std::fs::remove_file(f.c.path(&b)).unwrap();
        let (keys,rows,opens)=scan(&f.c,&HashMap::new()).unwrap();
        assert_eq!(keys,HashSet::from([('g',1),('g',2)]),"archived native pipelines must remain ready");
        assert_eq!((rows.len(),opens),(2,2));
        let known=rows.into_iter().map(|r|(r.file.clone(),r)).collect();
        let (keys,_,opens)=scan(&f.c,&known).unwrap();
        assert_eq!((keys.len(),opens),(2,0));
        assert_eq!(f.c.bundles.as_ref().unwrap().read(&f.c.scope,&format!("binaries/{}",a.name)).unwrap(),bytes);
    }
    #[test]
    fn switching_cleanup_from_off_to_on_retires_checked_duplicates_only(){
        let mut f=fixture();f.c.scope=dsconfig::shader_waves::build_scope(&f.c.head).unwrap();
        f.c.bundles=Some(Arc::new(dsconfig::shader_waves::Store::open(&f.root,"TEST00001","1").unwrap()));
        let n=pipeline(&f.c,1);let bytes=std::fs::read(f.c.path(&n)).unwrap();let known=indexed(&f.c);write_book(&f.c,&known);
        let programs=[dsconfig::shader_waves::program_fingerprint(&[1,2,3]).unwrap()];
        let(next,rows,r)=archive_config(&f.c,&known,&programs,&[('g',1)],false).unwrap();
        assert_eq!(r.retired_bytes,0);assert!(f.c.path(&n).exists());
        let known=rows.into_iter().map(|r|(r.file.clone(),r)).collect();
        let(next,rows,r)=archive_config(&next,&known,&programs,&[('g',1)],true).unwrap();
        assert_eq!(r.retired_bytes,bytes.len()as u64);assert!(!f.c.path(&n).exists());
        let known=rows.into_iter().map(|r|(r.file.clone(),r)).collect();
        assert_eq!(scan(&next,&known).unwrap().0,HashSet::from([('g',1)]));
    }
    #[test]
    fn late_singles_never_retire_another_titles_unused_native_key(){
        let mut f=fixture();f.c.scope=dsconfig::shader_waves::build_scope(&f.c.head).unwrap();
        f.c.bundles=Some(Arc::new(dsconfig::shader_waves::Store::open(&f.root,"TEST00001","1").unwrap()));
        let a=pipeline(&f.c,1);let other=pipeline(&f.c,2);let known=indexed(&f.c);write_book(&f.c,&known);
        let(next,_,report)=archive_config_kind(&f.c,&known,&[],&[('g',1)],true,true).unwrap();
        assert_eq!(report.native_files,1);assert!(!f.c.path(&a).exists());assert!(f.c.path(&other).exists());
        let wave=next.bundles.as_ref().unwrap().waves().last().unwrap();assert!(wave.late_singles);assert!(wave.programs.is_empty());
    }

    fn archive_fixture(f: &mut Fixture, names: &[Name]) {
        f.c.scope=dsconfig::shader_waves::build_scope(&f.c.head).unwrap();
        let mut store=dsconfig::shader_waves::Store::open(&f.root,"TEST00001","1").unwrap();
        let files=names.iter().map(|n|(f.c.member(n),f.c.path(n))).collect::<Vec<_>>();
        store.pack(&[dsconfig::shader_waves::program_fingerprint(&[7,8,9]).unwrap()],&f.c.scope,&files).unwrap();
        f.c.bundles=Some(Arc::new(store));
        for n in names {std::fs::remove_file(f.c.path(n)).unwrap();}
    }
    #[test]
    fn archived_shared_dependencies_and_receipts_survive_restart() {
        let mut f=fixture();let global=f.c.global.as_ref().unwrap();
        let data=vec![3u8;SHARED_MIN];let h=fnv64(&data);let key=vec![4u8;8];
        let dep=Name{binary:true,name:shared_name(global,&key,Some(h))};
        let mut shared=data.clone();shared.extend_from_slice(&h.to_le_bytes());
        std::fs::write(f.c.path(&dep),shared).unwrap();
        let a=Name{binary:true,name:"g0000000000000001.pb".into()};
        std::fs::write(f.c.path(&a),encode_pb_with(global,1,&[(key,data.clone())],|_,_|true).unwrap()).unwrap();
        archive_fixture(&mut f,&[a.clone(),dep.clone()]);
        let (keys,rows,opens)=scan(&f.c,&HashMap::new()).unwrap();
        assert_eq!((keys.len(),rows.len(),opens),(1,2,1));
        assert!(rows.iter().all(|r|r.bundle.is_some()));
        let known=rows.into_iter().map(|r|(r.file.clone(),r)).collect();write_book(&f.c,&known);
        let loaded=load(&f.c);assert_eq!(loaded.len(),2);
        assert_eq!(scan(&f.c,&loaded).unwrap().2,0);
        assert_eq!(f.c.shared(&dep).unwrap(),data);
        let l=f.c.bundled(&dep).unwrap();let path=f.c.bundles.as_ref().unwrap().archive_path(&l).unwrap();
        std::fs::write(path,b"broken").unwrap();
        assert!(scan(&f.c,&loaded).unwrap().0.is_empty());
    }
    #[test]
    fn a_scoped_bundle_beats_an_unscoped_single_from_another_driver() {
        let mut f=fixture();let a=pipeline(&f.c,1);let correct=std::fs::read(f.c.path(&a)).unwrap();
        archive_fixture(&mut f,&[a.clone()]);
        let other=encode_pb_with(&[8;36],1,&[(vec![1;8],vec![9;64])],|_,_|true).unwrap();
        std::fs::write(f.c.path(&a),other).unwrap();
        f.c.migrate=false;
        let(keys,rows,opens)=scan(&f.c,&HashMap::new()).unwrap();
        assert_eq!((keys.len(),rows.len(),opens),(1,1,1));assert!(rows[0].bundle.is_some());
        assert_eq!(f.c.read_name(&a).unwrap(),correct);
        let known=rows.into_iter().map(|r|(r.file.clone(),r)).collect();
        assert_eq!(scan(&f.c,&known).unwrap().2,0);
    }

    #[test]
    fn archive_publication_keeps_one_journal_and_retires_only_selected_native_files() {
        let mut f=fixture();f.c.scope=dsconfig::shader_waves::build_scope(&f.c.head).unwrap();
        f.c.bundles=Some(Arc::new(dsconfig::shader_waves::Store::open(&f.root,"TEST00001","1").unwrap()));
        let a=pipeline(&f.c,1);let b=pipeline(&f.c,2);
        let original=std::fs::read(f.c.path(&a)).unwrap();
        let known=indexed(&f.c);write_book(&f.c,&known);
        let kept="000000000000002a g0000000000000001 .\n";
        crate::gpu::before_play::append_record(&f.c.journal,kept,true).unwrap();
        let unknown=f.c.binaries.join("unknown.keep");std::fs::write(&unknown,b"keep").unwrap();
        let programs=[dsconfig::shader_waves::program_fingerprint(&[1,2,3]).unwrap()];
        let(next,rows,report)=archive_config(&f.c,&known,&programs,&[('g',1),('g',2)],true).unwrap();
        assert_eq!(report.native_files,2);assert!(report.archive_bytes>0 && report.retired_bytes>0);
        assert!(!f.c.path(&a).exists() && !f.c.path(&b).exists());
        assert_eq!(std::fs::read(unknown).unwrap(),b"keep");
        assert!(std::fs::read_to_string(&f.c.journal).unwrap().contains(kept));
        assert!(rows.iter().all(|r|r.bundle.is_some()));
        let loaded=load(&next);assert_eq!(scan(&next,&loaded).unwrap().2,0);
        assert_eq!(next.read_selected(&a,loaded.get(&a)).unwrap().0,original);
    }
    #[test]
    fn a_new_validated_single_supersedes_its_archived_receipt() {
        let mut f=fixture();f.c.scope=dsconfig::shader_waves::build_scope(&f.c.head).unwrap();
        f.c.bundles=Some(Arc::new(dsconfig::shader_waves::Store::open(&f.root,"TEST00001","1").unwrap()));
        let a=pipeline(&f.c,1);let known=indexed(&f.c);write_book(&f.c,&known);
        let programs=[dsconfig::shader_waves::program_fingerprint(&[1,2,3]).unwrap()];
        let(next,_,_)=archive_config(&f.c,&known,&programs,&[('g',1)],false).unwrap();
        let mut loaded=load(&next);assert!(loaded[&a].bundle.is_some());
        let newer=encode_pb_with(next.global.as_ref().unwrap(),1,&[(vec![1;8],vec![8;64])],|_,_|true).unwrap();
        std::fs::write(next.path(&a),&newer).unwrap();
        for r in validate(&next,&a,&newer,|n|loaded.get(n).cloned()).unwrap(){loaded.insert(r.file.clone(),r);}
        assert!(loaded[&a].bundle.is_none());
        assert_eq!(next.read_selected(&a,loaded.get(&a)).unwrap().0,newer);
        assert_eq!(scan(&next,&loaded).unwrap().2,0);
    }

    #[test]
    fn archived_split_cache_uses_block_payload_length_not_archive_length() {
        let mut f=fixture();f.c.global=None;
        let block=vec![17u8;4096];let h=hash64(&block);
        let dep=Name{binary:false,name:format!("{h:016x}.blk")};
        std::fs::write(f.c.path(&dep),&block).unwrap();
        let mut header=Vec::new();
        for word in [32u32,1,f.c.vendor,f.c.device]{header.extend_from_slice(&word.to_le_bytes());}
        header.extend_from_slice(&f.c.uuid);header.extend_from_slice(&[5;16]);
        let mut file=MAGIC.to_vec();file.extend_from_slice(&32u32.to_le_bytes());file.extend_from_slice(&(block.len() as u32).to_le_bytes());file.extend_from_slice(&h.to_le_bytes());file.extend_from_slice(&header);
        let a=Name{binary:false,name:"c0000000000000001.bin".into()};
        std::fs::write(f.c.path(&a),&file).unwrap();
        archive_fixture(&mut f,&[a.clone(),dep.clone()]);
        let(keys,rows,opens)=scan(&f.c,&HashMap::new()).unwrap();
        assert_eq!((keys,rows.len(),opens),(HashSet::from([('c',1)]),2,1));
        let known=rows.into_iter().map(|r|(r.file.clone(),r)).collect();
        assert_eq!(scan(&f.c,&known).unwrap().2,0);
        assert_eq!(f.c.read_name(&a).unwrap(),file);assert_eq!(f.c.read_name(&dep).unwrap(),block);
        let mut other=f.c.clone();other.scope=dsconfig::shader_waves::build_scope("another driver/translator").unwrap();
        assert!(scan(&other,&known).unwrap().0.is_empty());
    }

    #[test]
    fn an_interrupted_receipt_recovers_the_finished_variant_only() {
        let f=fixture();pipeline(&f.c,10);
        let files=indexed(&f.c);write_book(&f.c,&files);
        use std::io::Write;
        std::fs::OpenOptions::new().append(true).open(&f.c.journal).unwrap().write_all(b"F1 {\"scope\":").unwrap();
        let (keys,_,opens)=scan(&f.c,&load(&f.c)).unwrap();
        assert!(keys.contains(&('g',10)));assert!(!keys.contains(&('g',11)));assert_eq!(opens,0);
        // The native file was committed, but its journal row was lost to process death.
        pipeline(&f.c,12);
        let (keys,_,opens)=scan(&f.c,&load(&f.c)).unwrap();
        assert_eq!(keys,HashSet::from([('g',10),('g',12)]));assert_eq!(opens,1);
    }
    #[test]
    fn another_translator_driver_or_damaged_payload_is_not_ready() {
        let f=fixture();let a=pipeline(&f.c,1);let files=indexed(&f.c);write_book(&f.c,&files);
        let mut other=f.c.clone();other.scope="other-translator".into();other.head="# other translator".into();other.migrate=false;
        assert!(scan(&other,&load(&other)).unwrap().0.is_empty());
        let mut driver=f.c.clone();driver.global=Some(vec![8;36]);driver.scope="other-driver".into();
        assert!(scan(&driver,&HashMap::new()).unwrap().0.is_empty());
        std::fs::write(f.c.path(&a),b"broken").unwrap();
        assert!(scan(&f.c,&files).unwrap().0.is_empty());
    }
    #[test]
    fn a_missing_shared_binary_invalidates_its_pipeline() {
        let f=fixture();let global=f.c.global.as_ref().unwrap();let data=vec![3u8;SHARED_MIN];let hash=fnv64(&data);
        let key=vec![4u8;8];let dep=Name{binary:true,name:shared_name(global,&key,Some(hash))};
        let mut shared=data.clone();shared.extend_from_slice(&hash.to_le_bytes());std::fs::write(f.c.path(&dep),shared).unwrap();
        let bytes=encode_pb_with(global,1,&[(key,data)],|_,_|true).unwrap();
        std::fs::write(f.c.binaries.join("g0000000000000001.pb"),bytes).unwrap();
        let files=indexed(&f.c);assert_eq!(files.len(),2);
        assert!(scan(&f.c,&files).unwrap().0.contains(&('g',1)));
        std::fs::remove_file(f.c.path(&dep)).unwrap();
        assert!(scan(&f.c,&files).unwrap().0.is_empty());
    }
    #[test]
    fn names_cannot_escape_the_store_or_treat_temporary_data_as_finished() {
        for name in ["../g0000000000000001.pb","g0000000000000001.pb.tmp","g0000000000000001/evil.pb","unknown.pb"] {
            assert!(!Name{binary:true,name:name.into()}.valid());
        }
        assert!(Name{binary:true,name:"g0000000000000001.x0000000000000002.pb".into()}.valid());
    }
    #[test]
    #[ignore="20,000 synthetic cache files and real index timing; exclusive CPU turn"]
    fn twenty_thousand_finished_keys_compare_without_payload_opens() {
        let f=fixture();
        for k in 0..20_000 { pipeline(&f.c,k); }
        let files=indexed(&f.c);write_book(&f.c,&files);
        let began=std::time::Instant::now();
        let loaded=load(&f.c);
        let (keys,_,opens)=scan(&f.c,&loaded).unwrap();
        let missing=(0..20_000).filter(|k|!keys.contains(&('g',*k))).count();
        let elapsed=began.elapsed();
        eprintln!("PRESENCE_20000 wanted=20000 present={} builds={missing} payload_opens={opens} comparison_ms={:.3}",keys.len(),elapsed.as_secs_f64()*1000.0);
        assert_eq!((keys.len(),missing,opens),(20_000,0,0));
        assert!(elapsed<std::time::Duration::from_secs(1));
    }
    #[test]
    #[ignore="20,000 archived native receipts; exclusive CPU turn"]
    fn twenty_thousand_archived_keys_compare_without_payload_opens() {
        let mut f=fixture();f.c.scope=dsconfig::shader_waves::build_scope(&f.c.head).unwrap();
        f.c.bundles=Some(Arc::new(dsconfig::shader_waves::Store::open(&f.root,"TEST00001","1").unwrap()));
        for key in 0..20_000{pipeline(&f.c,key);}
        let known=indexed(&f.c);write_book(&f.c,&known);
        let wanted=(0..20_000).map(|key|('g',key)).collect::<Vec<_>>();
        let programs=[dsconfig::shader_waves::program_fingerprint(&[1,2,3]).unwrap()];
        let(next,_,report)=archive_config(&f.c,&known,&programs,&wanted,true).unwrap();
        assert_eq!(report.native_files,20_000);
        let began=std::time::Instant::now();
        let loaded=load(&next);let(keys,_,opens)=scan(&next,&loaded).unwrap();
        let wall=began.elapsed();
        eprintln!("ARCHIVE_PRESENCE_20000 keys={} payload_opens={opens} comparison_ms={:.3}",keys.len(),wall.as_secs_f64()*1000.0);
        assert_eq!((keys.len(),opens),(20_000,0));assert!(wall<std::time::Duration::from_secs(1));
    }
    #[cfg(target_os="linux")]
    #[test]
    #[ignore="two fresh processes: capture/archive then restore/dispatch; exclusive Vulkan turn"]
    fn archived_native_pipeline_restores_in_a_fresh_process() {
        let root=PathBuf::from(std::env::var_os("PRISM_WAVE_CARD_ROOT").expect("own proof root"));
        let phase=std::env::var("PRISM_WAVE_CARD_PHASE").expect("build/read phase");
        assert!(matches!(phase.as_str(),"build"|"read"|"fallback"));
        unsafe{for(k,v)in[("DS_GPU","1"),("DS_FE2","1"),("DS_TRACK","1"),("DS_GPU_CHECKPOINTS","1"),("DS_PB_WARM_MIB","0"),("DS_COMPUTE_FASTPIPE","0")]{std::env::set_var(k,v);}}
        std::fs::create_dir_all(root.join("app/sce_sys")).unwrap();
        std::fs::write(root.join("app/sce_sys/param.json"),r#"{"titleId":"TEST00001","contentVersion":"01.000.000"}"#).unwrap();
        crate::game::set(dsconfig::zar::Source::Dir(root.join("app")));
        crate::mem::reserve_guest_range().unwrap();assert!(crate::sections::on());
        crate::gpu::precompile::set_store(root.join("shader-specs.txt"));
        super::super::set_dir(root.join("pipelines"));crate::gpu::trcache::set_dir(root.join("translations"));
        crate::gpu::hal::init().unwrap();assert!(ctx().pbin.is_some(),"pipeline binary backend required");
        assert!(crate::gpu::tune::set("par",0));NO_CHEAP.store(true,Ordering::Relaxed);
        let before=binary_counts();let compiled=source_builds();
        let case=rdna::conformance::relative_mixed_case(false,250,3,2,0);
        let expected=case.expect.iter().flat_map(|w|w.to_le_bytes()).collect::<Vec<_>>();
        let output=crate::gpu::relative_register_tests::execute(&case);assert_eq!(output,expected);
        if phase=="build" {
            let backup=root.join("loose-binaries");std::fs::create_dir(&backup).unwrap();
            for e in std::fs::read_dir(root.join("pipelines/binaries")).unwrap().flatten(){if e.file_type().unwrap().is_file(){std::fs::copy(e.path(),backup.join(e.file_name())).unwrap();}}
            let keys=snapshot().unwrap().into_iter().filter(|(kind,_)|*kind=='c').collect::<Vec<_>>();assert_eq!(keys.len(),1);
            let programs=[dsconfig::shader_waves::program_fingerprint(&case.code).unwrap()];
            crate::gpu::trcache::flush();
            let report=if std::env::var("PRISM_WAVE_CARD_COLLECTOR").ok().as_deref()==Some("1"){
                let loose_bytes=std::fs::read_dir(root.join("pipelines/binaries")).unwrap().flatten().map(|e|e.metadata().unwrap().len()).sum::<u64>();
                crate::gpu::wave_store::observe(programs.to_vec(),keys.iter().map(|&key|(123,Some(key))).collect());
                crate::gpu::wave_store::seal();
                let began=std::time::Instant::now();
                while !crate::gpu::wave_store::idle() && began.elapsed()<std::time::Duration::from_secs(10){std::thread::sleep(std::time::Duration::from_millis(5));}
                assert!(crate::gpu::wave_store::idle(),"actual collector/worker must finish a ready handover");
                let store=dsconfig::shader_waves::Store::open(&root,"TEST00001","01.000.000").unwrap();
                assert_eq!(store.waves().len(),1);assert_eq!(store.waves()[0].signature,dsconfig::shader_waves::signature(&programs).unwrap());
                let archive_bytes=std::fs::read_dir(root.join("TEST00001/01.000.000")).unwrap().flatten().filter(|e|e.path().extension().is_some_and(|s|s=="zar")).map(|e|e.metadata().unwrap().len()).sum();
                eprintln!("AUTO_WAVE ready=1 completed=1 programs=1 archives=1");
                ArchivedWave{archive_bytes,retired_bytes:loose_bytes,native_files:keys.len()}
            }else{archive_finished_wave(&programs,&keys,true).unwrap()};
            assert!(report.retired_bytes>0 && report.archive_bytes>0);
            assert!(std::fs::read_dir(root.join("pipelines/binaries")).unwrap().flatten().all(|e|e.path().extension().is_none_or(|x|x!="pb")));
            if crate::gpu::wave_store::clean_intermediate(){
                let files=std::fs::read_dir(root.join("translations")).unwrap().flatten().flat_map(|d|std::fs::read_dir(d.path()).into_iter().flatten().flatten()).map(|e|e.path()).collect::<Vec<_>>();
                assert!(files.iter().any(|p|p.extension().is_some_and(|e|e=="notes")),"metadata is retained");
                assert!(files.iter().all(|p|p.extension().is_none_or(|e|e!="tr")),"compute SPIR-V is removed only after native archive publication");
            }
            std::fs::write(root.join("reference-output.bin"),&output).unwrap();
            eprintln!("ARCHIVE_CARD build native_files={} retired_bytes={} archive_bytes={} output_bytes={}",report.native_files,report.retired_bytes,report.archive_bytes,output.len());
        } else if phase=="fallback" {
            assert_eq!(output,std::fs::read(root.join("reference-output.bin")).unwrap());
            assert_eq!(crate::gpu::trcache::notes::counts(),(1,1));
            assert_eq!(source_builds()-compiled,1);
            eprintln!("ARCHIVE_NOTES fallback loaded=1 regenerated=1 source_builds=1 output_bytes={}",output.len());
        } else {
            assert_eq!(output,std::fs::read(root.join("reference-output.bin")).unwrap());
            if crate::gpu::wave_store::clean_intermediate(){assert_eq!(crate::gpu::trcache::notes::counts(),(1,0),"native notes restore without translation");}
            assert!(binary_counts().0>before.0,"driver must restore actual pipeline binaries, not a live pipe");
            assert_eq!(source_builds(),compiled,"archive restore must not fall back to source compilation");
            let _=snapshot().unwrap();
            assert!(crate::gpu::aside::flush(std::time::Duration::from_secs(2)));
            let c=config().unwrap();let loaded=load(&c);let(keys,_,opens)=scan(&c,&loaded).unwrap();assert_eq!(opens,0);
            eprintln!("ARCHIVE_CARD read from_bins={} source_builds={} ready={} payload_opens={opens} output_bytes={} notes={:?} binary_ms={:.6}",binary_counts().0-before.0,source_builds()-compiled,keys.len(),output.len(),crate::gpu::trcache::notes::counts(),PB[1].load(Ordering::Relaxed)as f64/1e6);
        }
    }
    #[cfg(target_os="linux")]
    #[test]
    #[ignore="one real synthetic dispatch and pipeline receipt, exclusive Vulkan turn"]
    fn a_real_dispatch_records_and_reconciles_its_persisted_pipeline() {
        unsafe {
            for (k,v) in [("DS_GPU","1"),("DS_FE2","1"),("DS_TRACK","1"),("DS_GPU_CHECKPOINTS","1")] {
                std::env::set_var(k,v);
            }
        }
        crate::mem::reserve_guest_range().unwrap();
        assert!(crate::sections::on());
        let f=fixture();
        crate::gpu::precompile::set_store(f.root.join("shader-specs.txt"));
        super::super::set_dir(f.c.cache.clone());
        crate::gpu::trcache::set_dir(f.root.join("translations"));
        crate::gpu::hal::init().unwrap();
        assert!(crate::gpu::tune::set("par",0));
        let case=rdna::conformance::relative_mixed_case(false,250,3,2,0);
        let expected:Vec<u8>=case.expect.iter().flat_map(|w|w.to_le_bytes()).collect();
        assert_eq!(crate::gpu::relative_register_tests::execute(&case),expected);
        let keys=crate::gpu::before_play::pipeline_snapshot().expect("native store index");
        let native=keys.iter().find(|(kind,_)|*kind=='c').copied().expect("actual captured compute pipeline");
        assert!(crate::gpu::before_play::note_prepared(42,native));
        assert_eq!(crate::gpu::before_play::present_many(&[42,43]),[true,false]);
        let c=config().unwrap();
        let files=load(&c);
        assert!(files.keys().any(|n|n.key()==Some(native)),"native receipt persisted in same journal");
        assert!(std::fs::read_to_string(&c.journal).unwrap().contains("000000000000002a c"));
        let name=files.keys().find(|n|n.key()==Some(native)).unwrap();
        std::fs::remove_file(c.path(name)).unwrap();
        assert!(!crate::gpu::before_play::prepared_many(&[native])[0]);
        eprintln!("PRESENCE_REAL output_bytes={} receipt=true missing_after_delete=true",expected.len());
    }
}
