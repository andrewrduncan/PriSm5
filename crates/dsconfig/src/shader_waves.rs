//! Local shader-wave payloads. This is a location index, never a completion ledger.
//! Native compatibility and completion remain the renderer's responsibility.
use crate::{sha, zar};
use serde::{Deserialize, Serialize};
use std::{collections::{BTreeMap, BTreeSet}, fs, io::{self, Read, Write}, path::{Path, PathBuf}, sync::{Arc, Mutex}, time::UNIX_EPOCH};

const MAX_INDEX: u64 = 16 << 20;
const MAX_PAYLOAD: u64 = 64 << 20;
const MAX_MEMBERS: usize = 262_144;
mod cleanup;
pub use cleanup::{Version, Cleanup};

fn invalid(message: &str) -> io::Error { io::Error::new(io::ErrorKind::InvalidData, message) }
fn component(s: &str) -> bool {
    !s.is_empty() && s.len() <= 64 && s != "." && s != ".."
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
}
fn digest(s: &str) -> bool { s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()) }
fn bounded_read(path: &Path, limit: u64) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    fs::File::open(path)?.take(limit+1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit { return Err(invalid("shader store input exceeds limit")); }
    Ok(bytes)
}
fn hash(bytes: &[u8]) -> io::Result<String> {
    let mut h = sha::Sha256::new()?;
    h.update(bytes)?;
    Ok(sha::hex(&h.finish()?))
}

/// Stable code identity, before translation. Addresses, arrival order and driver are absent.
pub fn program_fingerprint(words: &[u32]) -> io::Result<String> {
    let mut h = sha::Sha256::new()?;
    let mut bytes = [0u8; 4096];
    for chunk in words.chunks(1024) {
        for (word, out) in chunk.iter().zip(bytes.chunks_exact_mut(4)) { out.copy_from_slice(&word.to_le_bytes()); }
        h.update(&bytes[..chunk.len()*4])?;
    }
    Ok(sha::hex(&h.finish()?))
}

/// A wave is a set of code fingerprints, independent of arrival order and duplicates.
pub fn signature(programs: &[String]) -> io::Result<String> {
    let mut h = sha::Sha256::new()?;
    for fp in programs.iter().collect::<BTreeSet<_>>() {
        if !digest(fp) { return Err(invalid("invalid shader fingerprint")); }
        let mut bytes = [0u8; 32];
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&fp[i*2..i*2+2], 16).map_err(|_| invalid("invalid shader fingerprint"))?;
        }
        h.update(&bytes)?;
    }
    Ok(sha::hex(&h.finish()?))
}

/// The caller supplies its complete native creation contract (including card, driver and
/// translator). It is hashed for lookup, never interpreted as a path.
pub fn build_scope(contract: &str) -> io::Result<String> {
    if contract.is_empty() || contract.len() > 16_384 { return Err(invalid("invalid native contract")); }
    hash(contract.as_bytes())
}

fn member_name(s: &str) -> bool {
    let Some((dir, name)) = s.split_once('/') else { return false };
    if !matches!(dir, "pipelines" | "binaries") || name.is_empty() || name.len() > 256
        || !name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-')) { return false; }
    let hex16 = |s: &str| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit());
    if dir == "pipelines" {
        return name.strip_suffix(".blk").is_some_and(hex16)
            || name.strip_suffix(".bin").is_some_and(|s| s.len() == 17 && matches!(s.as_bytes()[0], b'c' | b'g') && hex16(&s[1..]));
    }
    if let Some(s) = name.strip_suffix(".shared") {
        return s.split('-').all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_hexdigit()));
    }
    let Some(s) = name.strip_suffix(".pb") else { return false };
    if s.len() < 17 || !matches!(s.as_bytes()[0], b'c' | b'g') || !hex16(&s[1..17]) { return false; }
    let rest = &s[17..];
    let (variant, contract) = rest.split_once(".x").map_or((rest, None), |(a,b)| (a, Some(b)));
    (variant.is_empty() || variant.strip_prefix('.').is_some_and(hex16)) && contract.is_none_or(hex16)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Location {
    pub version: String,
    pub archive: String,
    pub entry: String,
    pub bytes: u64,
    pub sha256: String,
}
impl Location {
    fn valid(&self) -> bool {
        component(&self.version) && archive_name(&self.archive) && digest(&self.sha256)
            && self.entry == format!("p-{}", self.sha256) && self.bytes > 0 && self.bytes <= MAX_PAYLOAD
    }
}
fn archive_name(s: &str) -> bool {
    let Some(s) = s.strip_prefix("wave-").and_then(|s| s.strip_suffix(".zar")) else { return false };
    let Some((n, fp)) = s.split_once('-') else { return false };
    n.parse::<u32>().is_ok_and(|n| n > 0) && digest(fp)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Wave {
    pub signature: String,
    pub programs: Vec<String>,
    pub scope: String,
    pub members: Vec<String>,
    #[serde(default)]
    pub late_singles:bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Index {
    format: u32,
    title: String,
    version: String,
    #[serde(default)]
    last_used_ns:u64,
    #[serde(default)]
    contracts:BTreeMap<String,String>,
    #[serde(default)]
    visits:Vec<usize>,
    waves: Vec<Wave>,
    // scope/member -> location. Same payload can serve several waves and versions.
    locations: BTreeMap<String, Location>,
}
impl Index {
    fn valid(&self, title: &str, version: &str) -> bool {
        self.format == 1 && self.title == title && self.version == version
            && self.visits.len()<=4096 && self.visits.iter().all(|&n|n<self.waves.len())
            && self.contracts.len()<=4096 && self.contracts.iter().all(|(scope,text)|text.len()<=16_384 && build_scope(text).ok().as_ref()==Some(scope))
            && self.waves.len() <= 4096 && self.locations.len() <= MAX_MEMBERS
            && self.locations.iter().all(|(k, l)| k.split_once('/').is_some_and(|(scope, name)| digest(scope) && member_name(name)) && l.valid())
            && self.waves.iter().all(|w| digest(&w.scope) && w.programs.len() <= MAX_MEMBERS
                && signature(&w.programs).ok().as_ref() == Some(&w.signature)
                && w.members.len() <= MAX_MEMBERS && w.members.iter().all(|n| member_name(n)
                    && self.locations.contains_key(&format!("{}/{n}", w.scope))))
    }
}

/// A bounded, versioned location index. Opening does not read native payloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArchiveStamp { pub bytes: u64, pub modified_ns: u64 }
struct CachedArchive { stamp: ArchiveStamp, archive: Arc<zar::Archive>, used: u64 }
#[derive(Default)]
struct Handles { clock: u64, archives: BTreeMap<PathBuf, CachedArchive> }

pub struct Store { root: PathBuf, index: Index, handles: Arc<Mutex<Handles>>, cleaning:bool }
struct Writer { _title:Option<fs::File>, _version:fs::File }
impl Store {
    pub fn open(root: &Path, title: &str, version: &str) -> io::Result<Self> {
        if !component(title) || !component(version) { return Err(invalid("invalid title/version")); }
        for dir in [root.join(title),root.join(title).join(version)] {
            match fs::symlink_metadata(dir){Ok(m) if !m.is_dir()=>return Err(invalid("shader version path is not a directory")),Err(e) if e.kind()!=io::ErrorKind::NotFound=>return Err(e),_=>{}}
        }
        let path = root.join(title).join(version).join("wave-index.json");
        let index = match fs::symlink_metadata(&path) {
            Ok(m) => {
                if !m.is_file() || m.len() > MAX_INDEX { return Err(invalid("oversized wave index")); }
                let i: Index = serde_json::from_slice(&bounded_read(&path, MAX_INDEX)?).map_err(|_| invalid("invalid wave index"))?;
                if !i.valid(title, version) { return Err(invalid("invalid wave index entries")); }
                i
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => Index { format: 1, title: title.into(), version: version.into(), last_used_ns:0, contracts:BTreeMap::new(), visits:Vec::new(), waves: Vec::new(), locations: BTreeMap::new() },
            Err(e) => return Err(e),
        };
        Ok(Self { root: root.into(), index, handles: Arc::new(Mutex::new(Handles::default())), cleaning:false })
    }
    fn writer(&mut self) -> io::Result<Writer> {
        fs::create_dir_all(self.dir())?;
        let title=if self.cleaning{None}else{
            let f=fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(self.root.join(&self.index.title).join(".wave-cleanup.lock"))?;
            f.lock_shared()?;Some(f)
        };
        let lease = fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(self.dir().join(".wave-store.lock"))?;
        lease.lock()?;
        self.index = Self::open(&self.root, &self.index.title, &self.index.version)?.index;
        Ok(Writer{_title:title,_version:lease})
    }
    fn dir(&self) -> PathBuf { self.root.join(&self.index.title).join(&self.index.version) }
    pub fn reopen(&self) -> io::Result<Self> { let mut next=Self::open(&self.root,&self.index.title,&self.index.version)?;next.handles=self.handles.clone();Ok(next) }
    pub fn waves(&self) -> &[Wave] { &self.index.waves }
    pub fn expected_wave(&self,ordinal:usize)->Option<&Wave>{
        if self.index.visits.is_empty(){self.index.waves.get(ordinal)}else{self.index.visits.get(ordinal).and_then(|&n|self.index.waves.get(n))}
    }
    pub fn is_for(&self,root:&Path,title:&str,version:&str)->bool{self.root==root && self.index.title==title && self.index.version==version}
    pub fn drop_hints(&self){if let Ok(mut h)=self.handles.lock(){h.archives.clear();}}
    /// A bounded prediction only. Replay still reads and verifies the full native payload.
    pub fn prefetch_wave(&self,ordinal:usize,budget:u64)->io::Result<u64>{
        if budget>16<<20{return Err(invalid("shader wave prefetch budget"));}
        let Some(wave)=self.expected_wave(ordinal) else{return Ok(0)};
        let mut charged=0;let mut visited=BTreeSet::new();let mut bytes=vec![0u8;zar::BLOCK];
        for name in &wave.members{
            if budget.saturating_sub(charged)<zar::BLOCK as u64{break;}
            let l=self.location(&wave.scope,name).ok_or_else(||invalid("prefetch member missing"))?;
            if !visited.insert((l.version.clone(),l.archive.clone(),l.entry.clone())){continue;}
            let a=self.archive(l)?;let n=a.lookup(&l.entry).ok_or_else(||invalid("prefetch entry missing"))?;
            a.read_at(n,0,&mut bytes[..(l.bytes as usize).min(zar::BLOCK)])?;
            charged+=zar::BLOCK as u64;
        }
        Ok(charged)
    }
    pub fn describe_scope(&mut self,scope:&str,contract:&str)->io::Result<()>{
        if build_scope(contract)?.as_str()!=scope{return Err(invalid("native scope description differs from its fingerprint"));}
        let _writer=self.writer()?;
        if self.index.contracts.get(scope).is_some_and(|s|s==contract){return Ok(());}
        let mut next=self.index.clone();next.contracts.insert(scope.into(),contract.into());self.publish(next)
    }
    pub fn location(&self, scope: &str, member: &str) -> Option<&Location> {
        self.index.locations.get(&format!("{scope}/{member}"))
    }
    pub fn read(&self, scope: &str, member: &str) -> io::Result<Vec<u8>> {
        let l = self.location(scope, member).ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))?;
        self.read_location(l)
    }
    pub fn members<'a>(&'a self, scope: &'a str) -> impl Iterator<Item=(&'a str, &'a Location)> {
        self.index.locations.iter().filter_map(move |(key, l)| {
            let (s, name) = key.split_once('/')?; (s == scope).then_some((name.as_ref(), l))
        })
    }
    pub fn archive_path(&self, l: &Location) -> io::Result<PathBuf> {
        if !l.valid() { return Err(invalid("invalid bundle location")); }
        Ok(self.root.join(&self.index.title).join(&l.version).join(&l.archive))
    }
    pub fn archive_stamp(&self, l: &Location) -> io::Result<ArchiveStamp> {
        let m = fs::symlink_metadata(self.archive_path(l)?)?;
        if !m.is_file() { return Err(invalid("bundle is not a regular file")); }
        Ok(ArchiveStamp { bytes: m.len(), modified_ns: m.modified()?.duration_since(UNIX_EPOCH)
            .map_err(io::Error::other)?.as_nanos().try_into().map_err(io::Error::other)? })
    }
    fn archive(&self, l: &Location) -> io::Result<Arc<zar::Archive>> {
        let path = self.archive_path(l)?;
        let stamp = self.archive_stamp(l)?;
        let mut handles = self.handles.lock().map_err(|_| invalid("bundle handles unavailable"))?;
        handles.clock = handles.clock.wrapping_add(1);
        let clock = handles.clock;
        if let Some(cached) = handles.archives.get_mut(&path).filter(|a| a.stamp == stamp) {
            cached.used = clock;
            return Ok(cached.archive.clone());
        }
        let archive = Arc::new(zar::Archive::open(&path)?);
        if handles.archives.len() >= 4 {
            if let Some(old) = handles.archives.iter().min_by_key(|(_,a)|a.used).map(|(p,_)|p.clone()) { handles.archives.remove(&old); }
        }
        handles.archives.insert(path, CachedArchive { stamp, archive: archive.clone(), used: clock });
        Ok(archive)
    }
    /// A preparation/header hint only. Full replay uses read_location and its checksum.
    pub fn read_prefix(&self, scope: &str, member: &str, count: usize) -> io::Result<Vec<u8>> {
        let l = self.location(scope, member).ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))?;
        if count > 4096 { return Err(invalid("bundle header limit")); }
        let a = self.archive(l)?;
        let n = a.lookup(&l.entry).ok_or_else(|| invalid("bundle member missing"))?;
        if !a.is_file(n) || a.file_size(n) != l.bytes { return Err(invalid("bundle member size")); }
        let mut bytes = vec![0u8; count.min(l.bytes as usize)];
        let size = a.read_at(n, 0, &mut bytes)?;
        if size != bytes.len() { return Err(invalid("short bundle header")); }
        Ok(bytes)
    }
    pub fn read_location(&self, l: &Location) -> io::Result<Vec<u8>> {
        let a = self.archive(l)?;
        let n = a.lookup(&l.entry).ok_or_else(|| invalid("bundle member missing"))?;
        if !a.is_file(n) || a.file_size(n) != l.bytes { return Err(invalid("bundle member size")); }
        let bytes = a.read_all(n)?;
        if hash(&bytes)? != l.sha256 { return Err(invalid("bundle member checksum")); }
        Ok(bytes)
    }

    /// Reference compatible, byte-checked older payloads. Nothing in the old version is removed.
    pub fn inherit(&mut self, older: &Store, scope: &str, members: &[String]) -> io::Result<usize> {
        if self.root != older.root || self.index.title != older.index.title || !digest(scope) {
            return Err(invalid("unrelated shader stores"));
        }
        let _lease = self.writer()?;
        let mut found = Vec::new();
        for member in members.iter().collect::<BTreeSet<_>>() {
            if !member_name(member) { return Err(invalid("invalid inherited native member")); }
            let k = format!("{scope}/{member}");
            if !self.index.locations.contains_key(&k) {
                if let Some(l) = older.location(scope, member) {
                    if older.read_location(l).is_ok() { found.push((k, l.clone())); }
                }
            }
        }
        if self.index.locations.len() + found.len() > MAX_MEMBERS { return Err(invalid("too many wave members")); }
        let mut next = self.index.clone();
        next.locations.extend(found.iter().cloned());
        self.publish(next)?;
        Ok(found.len())
    }

    /// Pack only the caller's finished compatible native files. The caller must quiesce writers
    /// and keep building/playing out of this operation. Singles are retained: removal belongs
    /// after the renderer has published archive-backed completion receipts too.
    pub fn pack(&mut self, programs: &[String], scope: &str, files: &[(String, PathBuf)]) -> io::Result<u64> {
        self.pack_with_refs(programs,scope,files,&[])
    }
    /// Existing scoped members are referenced without extracting and storing another copy.
    pub fn pack_with_refs(&mut self, programs: &[String], scope: &str, files: &[(String, PathBuf)], references: &[String]) -> io::Result<u64> {
        self.pack_inner(programs,scope,files,references,false,false)
    }
    pub fn pack_singles(&mut self,scope:&str,files:&[(String,PathBuf)],references:&[String])->io::Result<u64>{
        self.pack_inner(&[],scope,files,references,false,true)
    }
    fn pack_inner(&mut self, programs: &[String], scope: &str, files: &[(String, PathBuf)], references: &[String], local_only:bool,late_singles:bool) -> io::Result<u64> {
        if !digest(scope) || files.len().saturating_add(references.len()) > MAX_MEMBERS || programs.len() > MAX_MEMBERS { return Err(invalid("wave limits")); }
        let signature = signature(programs)?;
        let _lease = self.writer()?;
        let mut names = BTreeSet::new();
        let mut payloads = BTreeMap::new();
        let mut members = Vec::new();
        for name in references {
            if !member_name(name) || !names.insert(name.clone()) { return Err(invalid("invalid/duplicate native reference")); }
            let l=self.location(scope,name).ok_or_else(|| invalid("native reference missing"))?.clone();
            self.read_location(&l)?;
            members.push((name.clone(),l.sha256.clone(),l.bytes,Some(l)));
        }
        for (name, path) in files {
            if !member_name(name) || !names.insert(name.clone()) { return Err(invalid("invalid/duplicate native member")); }
            let md = fs::symlink_metadata(path)?;
            if !md.is_file() || md.len() == 0 || md.len() > MAX_PAYLOAD { return Err(invalid("invalid native payload")); }
            let bytes = bounded_read(path, MAX_PAYLOAD)?;
            if bytes.len() as u64 != md.len() { return Err(invalid("native payload changed")); }
            let fp = hash(&bytes)?;
            let old = self.location(scope, name).filter(|l| (!local_only || l.version==self.index.version) && l.sha256 == fp && self.read_location(l).is_ok()).cloned();
            if old.is_none() { payloads.entry(fp.clone()).or_insert((path.clone(), md.len())); }
            members.push((name.clone(), fp, md.len(), old));
        }
        if self.index.locations.len() + members.iter().filter(|(n,_,_,_)| self.location(scope,n).is_none()).count() > MAX_MEMBERS {
            return Err(invalid("wave index full"));
        }
        fs::create_dir_all(self.dir())?;
        let mut ordinal = self.index.locations.values().filter_map(|l| l.archive.strip_prefix("wave-")?.split_once('-')?.0.parse::<u32>().ok()).max().unwrap_or(0).checked_add(1).ok_or_else(|| invalid("wave ordinal overflow"))?;
        let archive = loop {
            let name = format!("wave-{ordinal}-{signature}.zar");
            if !self.dir().join(&name).exists() && !self.dir().join(format!(".wave-stage-{}-{ordinal}",std::process::id())).exists() { break name; }
            ordinal = ordinal.checked_add(1).ok_or_else(|| invalid("wave ordinal overflow"))?;
        };
        let mut next = self.index.clone();
        for (name, fp, bytes, old) in members {
            next.locations.insert(format!("{scope}/{name}"), old.unwrap_or_else(|| Location {
                version: self.index.version.clone(), archive: archive.clone(), entry: format!("p-{fp}"), bytes, sha256: fp,
            }));
        }
        let wave = Wave { signature, scope: scope.into(), programs: programs.iter().cloned().collect::<BTreeSet<_>>().into_iter().collect(), members: names.into_iter().collect(), late_singles };
        let wave_id=if let Some(n)=next.waves.iter().position(|w|w.signature==wave.signature && w.scope==wave.scope && w.members==wave.members && w.late_singles==wave.late_singles){n}
            else{if next.waves.len()>=4096{return Err(invalid("wave index full"));}next.waves.push(wave);next.waves.len()-1};
        if !local_only {
            if next.visits.len()>=4096{next.visits.remove(0);}
            next.visits.push(wave_id);
        }
        // Refuse a full metadata index before materializing an orphan archive.
        if serde_json::to_vec(&next).map_err(io::Error::other)?.len() as u64 > MAX_INDEX-64 || !next.valid(&self.index.title,&self.index.version){return Err(invalid("wave index limits"));}
        let mut bytes_written = 0;
        if !payloads.is_empty() {
            let stage = self.dir().join(format!(".wave-stage-{}-{ordinal}", std::process::id()));
            fs::create_dir(&stage)?;
            let pending = self.dir().join(format!(".{archive}.pending"));
            let result = (|| {
                for (fp, (path, len)) in &payloads {
                    let bytes = bounded_read(path, MAX_PAYLOAD)?;
                    if bytes.len() as u64 != *len || hash(&bytes)? != *fp { return Err(invalid("native payload changed during packing")); }
                    fs::write(stage.join(format!("p-{fp}")), bytes)?;
                }
                let w = zar::write_folder(&stage, &pending, 6, 1, &|_,_| true)?;
                let (stored, actual) = zar::check_hash(&pending)?;
                if stored != actual { return Err(invalid("bundle archive checksum")); }
                let a = zar::Archive::open(&pending)?;
                for (fp, (_, len)) in &payloads {
                    let n = a.lookup(&format!("p-{fp}")).ok_or_else(|| invalid("bundle member missing"))?;
                    if a.file_size(n) != *len || hash(&a.read_all(n)?)? != *fp { return Err(invalid("bundle readback mismatch")); }
                }
                drop(a);
                fs::OpenOptions::new().read(true).write(true).open(&pending)?.sync_all()?;
                fs::rename(&pending, self.dir().join(&archive))?;
                sync_dir(&self.dir())?;
                Ok(w.bytes_out)
            })();
            // This directory was created exclusively above and contains only our selected copies.
            let _ = fs::remove_dir_all(&stage);
            if result.is_err() { let _ = fs::remove_file(&pending); }
            bytes_written = result?;
        }
        self.publish(next)?;
        Ok(bytes_written)
    }

    fn publish(&mut self, mut next: Index) -> io::Result<()> {
        next.last_used_ns=std::time::SystemTime::now().duration_since(UNIX_EPOCH).map_err(io::Error::other)?.as_nanos().try_into().map_err(io::Error::other)?;
        let bytes = serde_json::to_vec(&next).map_err(io::Error::other)?;
        if bytes.len() as u64 > MAX_INDEX || !next.valid(&self.index.title, &self.index.version) { return Err(invalid("wave index limits")); }
        fs::create_dir_all(self.dir())?;
        let pending = self.dir().join(format!(".wave-index-{}.pending", std::process::id()));
        let mut f = fs::File::create(&pending)?;
        f.write_all(&bytes)?; f.sync_all()?; drop(f);
        fs::rename(&pending, self.dir().join("wave-index.json"))?;
        sync_dir(&self.dir())?;
        self.index = next;
        Ok(())
    }
}
fn sync_dir(path: &Path) -> io::Result<()> {
    #[cfg(unix)] { fs::File::open(path)?.sync_all()?; }
    #[cfg(not(unix))] let _ = path;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    pub(super) struct Fixture(pub(super) PathBuf);
    impl Fixture {
        pub(super) fn new() -> Self {
            let path = std::env::temp_dir().join(format!("shader-waves-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
            fs::create_dir(&path).unwrap(); Self(path)
        }
        fn store(&self, version: &str) -> Store { Store::open(&self.0, "TEST00001", version).unwrap() }
        fn payload(&self, name: &str, bytes: &[u8]) -> PathBuf {
            let p = self.0.join(name); fs::write(&p, bytes).unwrap(); p
        }
    }
    #[test]
    fn repeat_waves_reuse_definitions_and_keep_the_observed_order(){
        let f=Fixture::new();let scope=build_scope("driver").unwrap();
        let a=program_fingerprint(&[1]).unwrap();let b=program_fingerprint(&[2]).unwrap();
        let path=f.0.join("payload");fs::write(&path,b"shared native member").unwrap();
        let files=[("binaries/c0000000000000001.pb".into(),path)];
        let mut store=Store::open(&f.0,"TEST","1").unwrap();
        store.pack(&[a.clone()],&scope,&files).unwrap();store.pack(&[a.clone(),b],&scope,&files).unwrap();store.pack(&[a.clone()],&scope,&files).unwrap();
        let store=store.reopen().unwrap();assert_eq!(store.waves().len(),2);assert_eq!(store.index.visits,vec![0,1,0]);
        assert_eq!(store.expected_wave(2).unwrap().signature,signature(&[a]).unwrap());assert!(store.expected_wave(3).is_none());
        assert_eq!(fs::read_dir(store.dir()).unwrap().flatten().filter(|e|e.path().extension().is_some_and(|x|x=="zar")).count(),1);
    }
    #[test]
    fn a_full_definition_index_refuses_before_writing_an_orphan_archive(){
        let f=Fixture::new();let scope=build_scope("driver").unwrap();let a=program_fingerprint(&[1]).unwrap();
        let path=f.0.join("a");fs::write(&path,b"old").unwrap();
        let mut store=Store::open(&f.0,"TEST","1").unwrap();store.pack(&[a],&scope,&[("binaries/c0000000000000001.pb".into(),path)]).unwrap();
        let mut legacy=store.index.clone();legacy.waves=vec![legacy.waves[0].clone();4096];store.publish(legacy).unwrap();
        let path=f.0.join("b");fs::write(&path,b"new").unwrap();let fp=program_fingerprint(&[2]).unwrap();
        assert!(store.pack(&[fp],&scope,&[("binaries/c0000000000000002.pb".into(),path.clone())]).is_err());
        assert_eq!(fs::read(path).unwrap(),b"new");
        assert_eq!(fs::read_dir(store.dir()).unwrap().flatten().filter(|e|e.path().extension().is_some_and(|x|x=="zar")).count(),1);
    }
    impl Drop for Fixture { fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); } }
    fn scope() -> String { build_scope("test card; driver 1; translator 1; native contract 1").unwrap() }
    fn programs() -> Vec<String> { vec![program_fingerprint(&[1,2,3]).unwrap(), program_fingerprint(&[4,5]).unwrap()] }
    fn name() -> String { "binaries/c0123456789abcdef.pb".into() }

    #[test]
    fn signatures_use_code_and_sets_not_addresses_counts_or_arrival() {
        let a = programs();
        assert_eq!(signature(&a).unwrap(), signature(&[a[1].clone(),a[0].clone(),a[0].clone()]).unwrap());
        assert_ne!(signature(&a).unwrap(), signature(&[a[0].clone(),program_fingerprint(&[4,6]).unwrap()]).unwrap());
        assert_eq!(program_fingerprint(&[0x04030201]).unwrap(), hash(&[1,2,3,4]).unwrap());
        assert!(signature(&["not a fingerprint".into()]).is_err());
    }

    #[test]
    fn native_names_include_dot_separated_collision_variants() {
        for name in [
            "binaries/c0123456789abcdef.0123456789abcdef.pb",
            "binaries/g0123456789abcdef.0123456789abcdef.xfedcba9876543210.pb",
            "binaries/c0123456789abcdef.xfedcba9876543210.pb",
        ] { assert!(member_name(name), "{name}"); }
        assert!(!member_name("binaries/c0123456789abcdef.bad.pb"));
    }

    #[test]
    fn checked_archive_reloads_equal_bytes_and_keeps_originals() {
        let f = Fixture::new(); let mut s = f.store("1.0");
        let bytes = vec![73; 180_003]; let file = f.payload("native", &bytes);
        assert!(s.pack(&programs(), &scope(), &[(name(),file.clone())]).unwrap() > 0);
        assert_eq!(fs::read(&file).unwrap(), bytes);
        let s = f.store("1.0");
        assert_eq!(s.read(&scope(), &name()).unwrap(), bytes);
        assert_eq!(s.waves().len(), 1);
        let l = s.location(&scope(), &name()).unwrap();
        let p = f.0.join("TEST00001/1.0").join(&l.archive);
        let (a,b) = zar::check_hash(&p).unwrap(); assert_eq!(a,b);
    }

    #[test]
    fn repeats_and_overlapping_sets_keep_payload_once() {
        let f = Fixture::new(); let mut s = f.store("1");
        let file = f.payload("native", &[7; 1000]); let files = [(name(),file)];
        s.pack(&programs(), &scope(), &files).unwrap();
        let location = s.location(&scope(), &name()).unwrap().archive.clone();
        assert_eq!(s.pack(&programs(), &scope(), &files).unwrap(), 0);
        assert_eq!(s.waves().len(),1);
        assert_eq!(s.pack(&[programs()[0].clone()], &scope(), &files).unwrap(), 0);
        assert_eq!(s.waves().len(),2);
        assert_eq!(s.location(&scope(), &name()).unwrap().archive,location);
        assert_eq!(fs::read_dir(s.dir()).unwrap().flatten().filter(|e|e.path().extension().is_some_and(|x|x=="zar")).count(),1);
    }

    #[test]
    fn changed_game_version_references_unchanged_native_payload() {
        let f = Fixture::new(); let mut old = f.store("1");
        old.pack(&programs(), &scope(), &[(name(),f.payload("native", &[3;400]))]).unwrap();
        let mut next = f.store("2");
        assert_eq!(next.inherit(&old, &scope(), &[name()]).unwrap(),1);
        assert_eq!(next.location(&scope(), &name()).unwrap().version,"1");
        assert_eq!(f.store("2").read(&scope(), &name()).unwrap(), vec![3;400]);
        let other = build_scope("test card; driver 2; translator 1").unwrap();
        assert_eq!(next.inherit(&old,&other,&[name()]).unwrap(),0);
        assert!(next.read(&other,&name()).is_err());
    }

    #[test]
    fn missing_and_corrupt_bundles_are_absent_not_wrong_data() {
        let f = Fixture::new(); let mut s = f.store("1");
        let file = f.payload("native", &[9;1000]);
        s.pack(&programs(), &scope(), &[(name(),file.clone())]).unwrap();
        let l = s.location(&scope(), &name()).unwrap(); let bundle = s.dir().join(&l.archive);
        fs::write(&bundle,b"broken").unwrap();
        assert!(f.store("1").read(&scope(),&name()).is_err());
        assert_eq!(fs::read(&file).unwrap(),vec![9;1000]);
        fs::remove_file(&bundle).unwrap();
        assert!(s.read(&scope(),&name()).is_err());
    }

    #[test]
    fn unpublished_archive_and_cut_index_do_not_destroy_source() {
        let f = Fixture::new(); let mut s = f.store("1");
        let file = f.payload("native", &[2;1000]);
        s.pack(&programs(), &scope(), &[(name(),file.clone())]).unwrap();
        // Crash after archive publication but before index publication: native singles remain.
        fs::remove_file(s.dir().join("wave-index.json")).unwrap();
        let mut retry = f.store("1");
        retry.pack(&programs(), &scope(), &[(name(),file.clone())]).unwrap();
        assert_eq!(retry.read(&scope(),&name()).unwrap(), vec![2;1000]);
        assert_eq!(fs::read_dir(s.dir()).unwrap().flatten().filter(|e|e.path().extension().is_some_and(|x|x=="zar")).count(),2);
        fs::write(s.dir().join("wave-index.json"),b"{\"format\":").unwrap();
        assert!(Store::open(&f.0,"TEST00001","1").is_err());
        assert_eq!(fs::read(file).unwrap(),vec![2;1000]);
    }

    #[test]
    fn known_members_only_and_bounds_before_packing() {
        let f = Fixture::new(); let mut s = f.store("1"); let file=f.payload("save",b"leave me");
        for name in ["../save", "binaries/../../save", "binaries/save.dat", "pipelines/crash.log", "binaries/c0123456789abcdef.pb/other"] {
            assert!(s.pack(&programs(),&scope(),&[(name.into(),file.clone())]).is_err());
        }
        assert!(Store::open(&f.0,"..","1").is_err());
        assert!(Store::open(&f.0,"TEST00001","../2").is_err());
        assert_eq!(fs::read(file).unwrap(),b"leave me");
    }

    #[test]
    fn separate_writers_reload_index_before_publishing() {
        let f = Fixture::new(); let mut a=f.store("1"); let mut b=f.store("1");
        a.pack(&programs(),&scope(),&[(name(),f.payload("first",b"first"))]).unwrap();
        let name2="binaries/gfedcba9876543210.pb".to_string();
        b.pack(&[programs()[0].clone()],&scope(),&[(name2.clone(),f.payload("second",b"second"))]).unwrap();
        let s=f.store("1");
        assert_eq!(s.read(&scope(),&name()).unwrap(),b"first");
        assert_eq!(s.read(&scope(),&name2).unwrap(),b"second");
        assert_eq!(s.waves().len(),2);
    }
}

