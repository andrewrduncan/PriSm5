//! Finished native pipelines, indexed in the existing built-ahead journal. Payloads are
//! validated against a current creator or replay; repeat comparisons check file metadata.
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

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    scope: String, file: Name, stamp: Stamp, dependencies: Vec<Name>,
    // None in old receipts or unproven publication: payload integrity alone is not
    // proof that it belongs to the current translator's create-info.
    #[serde(default)] fingerprint: Option<u64>,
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
        let mut digest = dsconfig::sha::Sha256::new().ok()?;
        digest.update(head.as_bytes()).ok()?;
        let scope = dsconfig::sha::hex(&digest.finish().ok()?);
        let c = ctx();
        let p = unsafe { c.instance.get_physical_device_properties(c.pdev) };
        Some(Self { cache, binaries, journal, head, scope, global: c.pbin.as_ref().map(|p| p.global.clone()), vendor: p.vendor_id, device: p.device_id, uuid: p.pipeline_cache_uuid })
    }
    fn path(&self, n: &Name) -> PathBuf { (if n.binary { &self.binaries } else { &self.cache }).join(&n.name) }
    fn name(&self, p: &Path) -> Option<Name> {
        let binary = if p.parent()? == self.binaries { true } else if p.parent()? == self.cache { false } else { return None };
        let n = Name { binary, name: p.file_name()?.to_str()?.to_owned() };
        n.valid().then_some(n)
    }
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

struct State { config: Config, files: HashMap<Name, Receipt>, keys: HashMap<(char,u64),Vec<Name>> }
fn key_index(files:&HashMap<Name,Receipt>)->HashMap<(char,u64),Vec<Name>> {
    let mut out:HashMap<_,Vec<_>>=HashMap::new();
    for n in files.keys() { if let Some(k)=n.key(){out.entry(k).or_default().push(n.clone());} }
    out
}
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
        let keys=key_index(&files);
        *state = Some(State { config: c, files, keys });
    }
    Some(state.as_ref()?.config.clone())
}
fn line(r: &Receipt) -> String { format!("F1 {} .\n", serde_json::to_string(r).expect("file receipt")) }
fn publish(c: &Config, r: Receipt) {
    {
        let mut state = INDEX.lock();
        let Some(s) = state.as_mut().filter(|s| s.config.scope == c.scope) else { return };
        if s.files.len() >= MAX_ROWS && !s.files.contains_key(&r.file) { return; }
        if let Some(k)=r.file.key() {
            let names=s.keys.entry(k).or_default();
            if !names.contains(&r.file){names.push(r.file.clone());}
        }
        s.files.insert(r.file.clone(), r.clone());
    }
    let path = c.journal.clone();
    let row = line(&r);
    crate::gpu::aside::later(move || {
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

fn validate(c: &Config, name: &Name, bytes: &[u8], expected:Option<u64>, known: impl Fn(&Name) -> Option<Receipt>) -> Option<Vec<Receipt>> {
    let mut dependencies = Vec::new();
    let mut extra = Vec::new();
    if name.key().is_none() { return None; }
    if name.binary {
        let global = c.global.as_ref()?;
        let at = 12usize.checked_add(global.len())?;
        let fp = u64::from_le_bytes(bytes.get(at..at+8)?.try_into().ok()?);
        let parts = decode_pb(bytes, global, expected.unwrap_or(fp))?;
        for part in parts {
            match part {
                super::super::vk::pbin::Part::Own(_, data) if !data.is_empty() => {},
                super::super::vk::pbin::Part::Shared(key, hash) => {
                    let dep = Name { binary: true, name: shared_name(global, &key, hash) };
                    let path = c.path(&dep);
                    let st = stamp(&path)?;
                    if !known(&dep).is_some_and(|r| r.scope == c.scope && r.stamp == st) {
                        let d = load_shared_at(&path)?;
                        if hash.is_some_and(|h| fnv64(&d) != h) { return None; }
                        extra.push(Receipt { scope: c.scope.clone(), file: dep.clone(), stamp: st, dependencies: Vec::new(), fingerprint:None });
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
            let st = stamp(&c.path(&dep))?;
            let rest = bytes.get(HEADER..)?;
            if o > rest.len() || st.bytes != n as u64 { return None; }
            let trusted = known(&dep).is_some_and(|r| r.scope == c.scope && r.stamp == st);
            let block = if !trusted || o < 32 {
                let b = read(&c.path(&dep))?;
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
            if !trusted { extra.push(Receipt { scope: c.scope.clone(), file: dep.clone(), stamp: st, dependencies: Vec::new(), fingerprint:None }); }
            dependencies.push(dep);
        } else { prefix.copy_from_slice(bytes.get(..32)?); total = bytes.len(); }
        let word = |at| Some(u32::from_le_bytes(prefix.get(at..at+4)?.try_into().ok()?));
        if total <= 32 || word(0)? < 32 || word(0)? as usize > total
            || word(4)? != 1 || word(8)? != c.vendor || word(12)? != c.device
            || prefix.get(16..32)? != c.uuid { return None; }
    }
    extra.push(Receipt { scope: c.scope.clone(), file: name.clone(), stamp: stamp(&c.path(name))?, dependencies, fingerprint:expected });
    Some(extra)
}

/// Called after atomic pipeline-file publication, regardless of its producer. Only small
/// receipts enter the asynchronous journal queue; shader payloads are never copied there.
pub(super) fn written(path: &Path, bytes: &[u8]) {
    let Some(c) = config() else { return };
    let Some(name) = c.name(path).filter(|n| n.key().is_some()) else { return };
    // Dependency receipts are infrequent; clone only those named by this pipeline in validate.
    if let Some(rows) = validate(&c, &name, bytes, name.key().and_then(super::creation_for), |n| INDEX.lock().as_ref().and_then(|s| s.files.get(n).cloned())) {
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
        if st.bytes == r.stamp.bytes { r.stamp = st; publish(&c, r); }
    }
}

fn scan(c: &Config, known: &HashMap<Name, Receipt>) -> Option<(HashSet<(char,u64)>, Vec<Receipt>, usize)> {
    let dir = if c.global.is_some() { &c.binaries } else { &c.cache };
    let entries = match std::fs::read_dir(dir) {
        Ok(r) => r,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Some((HashSet::new(), Vec::new(), 0)),
        Err(_) => return None,
    };
    let mut present = HashSet::new();
    let learned = Vec::new();
    let opens = 0;
    let mut stats = HashMap::<Name, Option<Stamp>>::new();
    for e in entries.take(MAX_ROWS * 2) {
        let e = e.ok()?;
        let Some(name) = c.name(&e.path()).filter(|n| n.key().is_some()) else { continue };
        let Some(st) = stamp(&e.path()) else { continue };
        stats.insert(name.clone(), Some(st));
        let reusable = known.get(&name).is_some_and(|r| r.fingerprint.is_some() && r.scope == c.scope && r.stamp == st
            && r.dependencies.iter().all(|n| {
                let now = *stats.entry(n.clone()).or_insert_with(|| stamp(&c.path(n)));
                known.get(n).is_some_and(|r| r.scope == c.scope && Some(r.stamp) == now)
            }));
        if reusable { present.insert(name.key()?); continue; }
        // Discovery never proves which current program a native container holds.

    }
    Some((present, learned, opens))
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

/// A current producer or replay attests a particular file against actual create-info.
pub(super) fn replayed(path:&Path, fp:u64) {
    let Some(c)=config() else{return};
    let Some(name)=c.name(path) else{return};
    let Some(before)=stamp(path) else{return};
    let Some(bytes)=read(path) else{return};
    let Some(rows)=validate(&c,&name,&bytes,Some(fp),|n|INDEX.lock().as_ref().and_then(|s|s.files.get(n).cloned())) else{return};
    if stamp(path)!=Some(before){return;}
    for r in rows {publish(&c,r);}
}
fn current_receipts(c:&Config,key:(char,u64))->Vec<Receipt> {
    let state=INDEX.lock();
    let Some(s)=state.as_ref() else{return Vec::new()};
    s.keys.get(&key).into_iter().flatten().filter_map(|n|s.files.get(n)).filter(|r|
        r.scope==c.scope && r.fingerprint.is_some() && stamp(&c.path(&r.file))==Some(r.stamp)
        && r.dependencies.iter().all(|n|s.files.get(n).is_some_and(|d|d.scope==c.scope&&stamp(&c.path(n))==Some(d.stamp)))
    ).cloned().collect()
}
pub(super) fn known_prepared(key:(char,u64))->bool {
    config().is_some_and(|c|!current_receipts(&c,key).is_empty())
}
pub(crate) fn prepared_rows(key: (char,u64)) -> Option<String> {
    let c=config()?;
    let (kind,translation)=key;
    let keys=if kind=='c' {crate::gpu::before_play::compute_store_keys(translation).to_vec()}
        else if kind=='g' {vec![translation]} else{return None};
    // A successful canonical create/replay takes priority over any other variant
    // under that key. In particular, never attest its old, incompatible base file.
    for &key in &keys {
        let Some(fp)=super::creation_for((kind,key)) else{continue};
        if let Some(r)=current_receipts(&c,(kind,key)).into_iter().find(|r|r.fingerprint==Some(fp)) {
            return receipt_text(&c,&r);
        }
        if c.global.is_some() {
            let dir=&c.binaries;
            for name in [format!("{kind}{key:016x}.pb"),variant_name(kind,key,fp)] {
                let path=own_path(dir.join(name),c.global.as_ref()?);
                replayed(&path,fp);
            }
        } else {
            // Only a successful current creator can attest an opaque driver cache.
            replayed(&c.cache.join(format!("{kind}{key:016x}.bin")),fp);
        }
        let rows=current_receipts(&c,(kind,key));
        if let Some(r)=rows.into_iter().find(|r|r.fingerprint==Some(fp)) {
            return receipt_text(&c,&r);
        }
    }
    if super::checking_binaries(){return None;}
    for key in keys {
        if let Some(r)=current_receipts(&c,(kind,key)).first(){return receipt_text(&c,r);}
    }
    None
}
fn receipt_text(c:&Config,r:&Receipt)->Option<String> {
    let state=INDEX.lock();let s=state.as_ref()?;
    let mut text=String::new();
    for n in &r.dependencies {text.push_str(&line(s.files.get(n)?));}
    text.push_str(&line(r));
    // Metadata was checked by current_receipts immediately before collecting rows.
    (r.scope==c.scope).then_some(text)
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
        let c = Config { cache: root.join("pipelines"), binaries: root.join("pipelines/binaries"), journal: root.join("built-ahead.txt"), head: "# test translator and driver".into(), scope: "test-scope".into(), global: Some(vec![7;36]), vendor: 0x1002, device: 1, uuid: [9;16] };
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
        let mut out=HashMap::new();
        for e in std::fs::read_dir(&c.binaries).unwrap().flatten() {
            let Some(name)=c.name(&e.path()) else{continue};
            let Some((_,key))=name.key() else{continue};
            let bytes=std::fs::read(e.path()).unwrap();
            // In this fixture the current create-info fingerprint is its test key.
            if let Some(rows)=validate(c,&name,&bytes,Some(key),|n|out.get(n).cloned()) {
                out.extend(rows.into_iter().map(|r|(r.file.clone(),r)));
            }
        }
        out
    }
    fn write_book(c: &Config, files: &HashMap<Name,Receipt>) {
        let mut text = format!("{}\n",c.head);
        for r in files.values() { text.push_str(&line(r)); }
        std::fs::write(&c.journal,text).unwrap();
    }
    #[test]
    fn an_unchecked_native_file_cannot_certify_the_current_translation() {
        let f = fixture();
        pipeline(&f.c, 1);
        // The file is well framed and belongs to this driver. Its own fingerprint
        // still says nothing about the output of the translator running now.
        let (keys, _, _) = scan(&f.c, &HashMap::new()).unwrap();
        assert!(keys.is_empty(), "directory discovery must not attest current shader output");
    }

    #[test]
    fn an_opaque_cache_header_also_needs_a_current_producer() {
        let f=fixture();let mut c=f.c.clone();c.global=None;
        let name=Name{binary:false,name:"c0000000000000042.bin".into()};
        let mut bytes=Vec::new();
        for word in [32u32,1,c.vendor,c.device] {bytes.extend(word.to_le_bytes());}
        bytes.extend(c.uuid);
        bytes.push(7); // A cache header alone contains no finished program.
        std::fs::write(c.path(&name),&bytes).unwrap();
        assert!(scan(&c,&HashMap::new()).unwrap().0.is_empty());
        let rows=validate(&c,&name,&bytes,Some(42),|_|None).unwrap();
        let mut known:HashMap<_,_>=rows.into_iter().map(|r|(r.file.clone(),r)).collect();
        assert_eq!(scan(&c,&known).unwrap().0,HashSet::from([('c',0x42)]));
        known.get_mut(&name).unwrap().fingerprint=None;
        assert!(scan(&c,&known).unwrap().0.is_empty(),"a legacy header cannot attest current code");
    }

    #[test]
    fn a_valid_container_needs_the_current_creation_fingerprint_and_driver() {
        let f=fixture();let name=pipeline(&f.c,1);
        let bytes=std::fs::read(f.c.path(&name)).unwrap();
        assert!(validate(&f.c,&name,&bytes,Some(1),|_|None).is_some());
        assert!(validate(&f.c,&name,&bytes,Some(2),|_|None).is_none(),"another program under the same native filename");
        let mut driver=f.c.clone();driver.global=Some(vec![8;36]);
        assert!(validate(&driver,&name,&bytes,Some(1),|_|None).is_none(),"a driver change rejects even equal code");
    }

    #[test]
    fn a_draws_finished_pipeline_does_not_need_a_whole_program_receipt() {
        let f=fixture(); pipeline(&f.c,1); pipeline(&f.c,2);
        let legacy=crate::gpu::before_play::parse_record(&std::fs::read_to_string(&f.c.journal).unwrap(),&f.c.head);
        assert!(legacy.is_empty(),"the old whole-object view misses the draw's files");
        let (keys,rows,opens)=scan(&f.c,&indexed(&f.c)).unwrap();
        assert_eq!(keys,HashSet::from([('g',1),('g',2)]));
        assert_eq!((rows.len(),opens),(0,0));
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
        let (keys,rows,opens)=scan(&f.c,&indexed(&f.c)).unwrap();
        assert_eq!(keys,HashSet::from([('g',1),('g',2),('g',3),('g',4)]));
        assert_eq!((rows.len(),opens),(0,0));
        let known=indexed(&f.c);
        let (keys,rows,opens)=scan(&f.c,&known).unwrap();
        assert_eq!((keys.len(),rows.len(),opens),(4,0,0));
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
        assert_eq!(keys,HashSet::from([('g',10)]));assert_eq!(opens,0);
        let (keys,_,_)=scan(&f.c,&indexed(&f.c)).unwrap();
        assert_eq!(keys,HashSet::from([('g',10),('g',12)]),"fresh output attestation recovers the committed file without compiling");
    }
    #[test]
    fn another_translator_driver_or_damaged_payload_is_not_ready() {
        let f=fixture();let a=pipeline(&f.c,1);let files=indexed(&f.c);write_book(&f.c,&files);
        let mut other=f.c.clone();other.scope="other-translator".into();other.head="# other translator".into();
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
