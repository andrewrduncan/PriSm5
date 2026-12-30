//! Version cleanup operates on checked indices and their named archives only.
use super::*;

#[derive(Clone,Debug)]
pub struct Version {
    pub version:String,
    pub bytes:u64,
    pub modified_ns:u64,
    pub scopes:Vec<String>,
    pub waves:usize,
}
#[derive(Default,Debug)]
pub struct Cleanup {pub removed_bytes:u64,pub copied_bytes:u64,pub removed_versions:usize}

impl Store {
    /// Only versions with an index owned by this store. An unreadable index stops removal.
    fn versions(&self)->io::Result<Vec<Store>> {
        let mut stores=Vec::new();
        let dirs=match fs::read_dir(self.root.join(&self.index.title)){Ok(d)=>d,Err(e) if e.kind()==io::ErrorKind::NotFound=>return Ok(stores),Err(e)=>return Err(e)};
        for e in dirs {
            let e=e?;let kind=e.file_type()?;
            if !kind.is_dir(){continue;}
            let Some(version)=e.file_name().to_str().filter(|s|component(s)).map(str::to_owned) else{continue};
            if !e.path().join("wave-index.json").exists(){continue;}
            stores.push(Self::open(&self.root,&self.index.title,&version)?);
            if stores.len()>4096{return Err(invalid("too many shader versions"));}
        }
        Ok(stores)
    }
    pub fn inventory(&self)->io::Result<Vec<Version>> {
        let mut out=Vec::new();
        for s in self.versions()? {
            let archives=s.index.locations.values().map(move |l|s.archive_path(l)).collect::<io::Result<BTreeSet<_>>>()?;
            let mut bytes=0u64;let mut modified_ns=0u64;
            for p in archives {
                let m=fs::symlink_metadata(p)?;
                if !m.is_file(){return Err(invalid("shader archive is not a regular file"));}
                bytes=bytes.saturating_add(m.len());
                modified_ns=modified_ns.max(m.modified()?.duration_since(UNIX_EPOCH).map_err(io::Error::other)?.as_nanos().try_into().map_err(io::Error::other)?);
            }
            out.push(Version{version:s.index.version.clone(),bytes,modified_ns,scopes:s.index.locations.keys().filter_map(|k|k.split_once('/').map(|(scope,_)|scope.to_owned())).collect::<BTreeSet<_>>().into_iter().collect(),waves:s.index.waves.len()});
        }
        out.sort_by(|a,b|a.version.cmp(&b.version));Ok(out)
    }

    /// A matching native contract/member can reuse older game versions without rebuilding.
    /// Payload checks remain mandatory at actual replay.
    pub fn inherit_available(&mut self,scope:&str)->io::Result<usize>{
        let mut n=0;
        for older in self.versions()? {
            if older.index.version==self.index.version{continue;}
            let members=older.members(scope).map(|(name,_)|name.to_owned()).collect::<Vec<_>>();
            n+=self.inherit(&older,scope,&members)?;
        }
        Ok(n)
    }

    /// Caller guarantees no other process is preparing this title. Every live reference is
    /// copied, checked and published before any old index/archive is removed. Unknown files stay.
    /// `scope` is the exact current card/driver/translator contract, not a title's shader count.
    pub fn remove_old_versions(&mut self,scope:&str)->io::Result<Cleanup>{
        self.remove_old_versions_inner(scope,false)
    }
    fn remove_old_versions_inner(&mut self,scope:&str,interrupt_before_delete:bool)->io::Result<Cleanup>{
        if !digest(scope){return Err(invalid("invalid cleanup scope"));}
        fs::create_dir_all(self.dir())?;
        let lease=fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(self.root.join(&self.index.title).join(".wave-cleanup.lock"))?;
        lease.lock()?;
        let stores=self.versions()?;
        let previous=stores.iter().flat_map(|s|s.index.locations.values().map(move |l|s.archive_path(l))).collect::<io::Result<BTreeSet<_>>>()?;
        self.index=self.reopen()?.index;
        let keep_waves=self.index.waves.iter().filter(|w|w.scope==scope).cloned().collect::<Vec<_>>();
        let stage=self.dir().join(format!(".wave-cleanup-{}",std::process::id()));
        fs::create_dir(&stage)?;
        let migrated=(||{
            let mut copied=0;
            for wave in &keep_waves {
                let mut files=Vec::new();let mut refs=Vec::new();
                for name in &wave.members {
                    let l=self.location(scope,name).ok_or_else(||invalid("cleanup reference missing"))?.clone();
                    if l.version==self.index.version{self.read_location(&l)?;refs.push(name.clone());continue;}
                    let bytes=self.read_location(&l)?;
                    let path=stage.join(format!("p-{}",l.sha256));
                    if !path.exists(){fs::write(&path,&bytes)?;}
                    files.push((name.clone(),path));
                }
                copied+=self.pack_inner(&wave.programs,scope,&files,&refs,true)?;
            }
            // All current locations are now independent of every version being removed.
            let _writer=self.writer()?;
            let mut next=self.index.clone();
            let live=keep_waves.iter().flat_map(|w|w.members.iter().map(|n|format!("{scope}/{n}"))).collect::<BTreeSet<_>>();
            next.locations.retain(|k,_|live.contains(k));
            next.waves=keep_waves;
            for l in next.locations.values(){if l.version!=next.version{return Err(invalid("unmigrated cleanup reference"));}self.read_location(l)?;}
            self.publish(next)?;
            Ok(copied)
        })();
        // Exclusively-created staging directory, never a user's path.
        let _=fs::remove_dir_all(&stage);
        let copied_bytes=migrated?;
        if interrupt_before_delete{return Err(io::Error::other("simulated interruption after publication"));}
        let live=self.index.locations.values().map(|l|self.archive_path(l)).collect::<io::Result<BTreeSet<_>>>()?;
        let mut report=Cleanup{copied_bytes,..Cleanup::default()};
        // Old indices go first: no surviving index can refer to a payload deleted below.
        for s in &stores {
            if s.index.version!=self.index.version {
                fs::remove_file(s.dir().join("wave-index.json"))?;
                sync_dir(&s.dir())?;report.removed_versions+=1;
            }
        }
        for p in previous.difference(&live){
            match fs::symlink_metadata(p){
                Ok(m) if m.is_file()=>{fs::remove_file(p)?;report.removed_bytes+=m.len();if let Some(dir)=p.parent(){sync_dir(dir)?;}},
                Err(e) if e.kind()==io::ErrorKind::NotFound=>{},
                Ok(_)=>return Err(invalid("cleanup archive changed type")),
                Err(e)=>return Err(e),
            }
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::tests::Fixture;
    #[test]
    fn version_cleanup_migrates_live_references_and_preserves_unknown_files(){
        let f=Fixture::new();let scope=build_scope("driver translator").unwrap();
        let fp=program_fingerprint(&[1,2]).unwrap();let name="binaries/c0000000000000001.pb".to_owned();
        let payload=f.0.join("payload");fs::write(&payload,b"exact native bytes").unwrap();
        let mut old=Store::open(&f.0,"TEST","1").unwrap();old.pack(&[fp.clone()],&scope,&[(name.clone(),payload)]).unwrap();
        fs::write(old.dir().join("user-notes.txt"),b"keep").unwrap();
        let mut new=Store::open(&f.0,"TEST","2").unwrap();assert_eq!(new.inherit_available(&scope).unwrap(),1);
        new.pack_with_refs(&[fp],&scope,&[],&[name.clone()]).unwrap();
        assert_eq!(new.inventory().unwrap().len(),2);
        assert!(new.remove_old_versions_inner(&scope,true).is_err());
        assert_eq!(Store::open(&f.0,"TEST","1").unwrap().read(&scope,&name).unwrap(),b"exact native bytes");
        assert_eq!(new.reopen().unwrap().read(&scope,&name).unwrap(),b"exact native bytes");
        let r=new.remove_old_versions(&scope).unwrap();assert_eq!(r.removed_versions,1);
        assert_eq!(new.reopen().unwrap().read(&scope,&name).unwrap(),b"exact native bytes");
        assert_eq!(fs::read(old.dir().join("user-notes.txt")).unwrap(),b"keep");
    }
    #[test]
    fn corrupt_live_payload_aborts_before_removing_old_version(){
        let f=Fixture::new();let scope=build_scope("contract").unwrap();let fp=program_fingerprint(&[1]).unwrap();
        let path=f.0.join("payload");fs::write(&path,b"bytes").unwrap();let name="pipelines/c0000000000000001.bin".to_owned();
        let mut old=Store::open(&f.0,"TEST","1").unwrap();old.pack(&[fp.clone()],&scope,&[(name.clone(),path)]).unwrap();
        let mut new=Store::open(&f.0,"TEST","2").unwrap();new.inherit(&old,&scope,&[name.clone()]).unwrap();new.pack_with_refs(&[fp],&scope,&[],&[name.clone()]).unwrap();
        let l=old.location(&scope,&name).unwrap();fs::write(old.archive_path(l).unwrap(),b"broken").unwrap();
        assert!(new.remove_old_versions(&scope).is_err());assert!(old.dir().join("wave-index.json").is_file());
    }
}
