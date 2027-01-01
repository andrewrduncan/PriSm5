//! Durable attempt guard for preparation only. Actual replay keeps its own key lookup.
use std::{collections::{HashMap,HashSet},io,sync::Mutex};

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
/// `Unfinished`: begun, and the process ended for another reason (`before_play::end_entries`).
pub(crate) enum Attempt { Begun, Done, Failed, Unfinished }
pub(crate) trait Journal: Send+Sync {
    fn states(&self)->io::Result<HashMap<u64,Attempt>>;
    /// `forced`: on the drive before this returns. Not forced, the row outlives this process, not a
    /// loss of power.
    fn note(&self,id:u64,state:Attempt,forced:bool)->io::Result<()>;
}
#[derive(Debug)]
pub(crate) enum Error { Quarantined, Busy, Journal(io::Error), Panicked }
/// `done`: finished once by this translator and driver, in this session or an earlier one.
struct State { blocked:HashSet<u64>, active:HashSet<u64>, done:HashSet<u64> }
pub(crate) struct Guard<J> { journal:J,state:Mutex<State>, finished:std::sync::Condvar }
impl<J:Journal> Guard<J> {
    pub(crate) fn new(journal:J)->io::Result<Self> {
        let (done,blocked):(Vec<_>,Vec<_>)=journal.states()?.into_iter().filter(|(_,s)|*s!=Attempt::Unfinished).partition(|(_,s)|*s==Attempt::Done);
        let ids=|v:Vec<(u64,Attempt)>|v.into_iter().map(|(id,_)|id).collect();
        Ok(Self {journal,state:Mutex::new(State{blocked:ids(blocked),active:HashSet::new(),done:ids(done)}),finished:std::sync::Condvar::new()})
    }
    pub(crate) fn blocked(&self)->Vec<u64> {
        let mut ids:Vec<_>=self.state.lock().unwrap().blocked.iter().copied().collect();ids.sort_unstable();ids
    }
    pub(crate) fn allows(&self,id:u64)->bool {
        let s=self.state.lock().unwrap();!s.blocked.contains(&id)
    }
    pub(crate) fn run<T>(&self,id:u64,work:impl FnOnce()->T,success:impl FnOnce(&T)->bool)->Result<T,Error> {
        let forced={
            let mut s=self.state.lock().unwrap();
            // Another preparation worker owns this entry, not a past crash.
            // Keep it in the missing count and wait for that attempt to finish.
            while s.active.contains(&id){s=self.finished.wait(s).unwrap();}
            if s.blocked.contains(&id){return Err(Error::Quarantined);}
            s.active.insert(id);
            // A forced row writes ~100 KiB on btrfs, and a warm start of GTA VI wrote 30,000 of them, 3 GiB,
            // one after the other. What finished before is in the store: its rows need only outlive a
            // crash of this process.
            force_all()||!s.done.contains(&id)
        };
        // A failed write must not hand anything to the translator or driver.
        if let Err(e)=self.journal.note(id,Attempt::Begun,forced) {
            self.state.lock().unwrap().active.remove(&id);self.finished.notify_all();
            // (The process is ending: the next start makes it.)
            return Err(if e.kind()==io::ErrorKind::Interrupted {Error::Busy} else {Error::Journal(e)});
        }
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
        let okay=result.as_ref().is_ok_and(success);
        let state=if okay{Attempt::Done}else{Attempt::Failed};
        let persisted=self.journal.note(id,state,forced||!okay);
        {
            let mut s=self.state.lock().unwrap();s.active.remove(&id);
            if !okay||persisted.is_err(){s.blocked.insert(id);s.done.remove(&id);}else{s.done.insert(id);}
        }
        self.finished.notify_all();
        persisted.map_err(Error::Journal)?;
        result.map_err(|_|Error::Panicked)
    }
}

/// `DS_JOURNAL_FORCE=all`: every row is forced to the drive, as before 30 December.
pub(crate) fn force_all()->bool {
    static ALL:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
    *ALL.get_or_init(||std::env::var("DS_JOURNAL_FORCE").ok().as_deref()==Some("all"))
}

/// A deliberate live-only/unsupported skip is not evidence of a bad entry.
/// Native presence remains the only completion test for the next work list.
pub(crate) fn completed(outcome:&crate::gpu::compbench::PreparationOutcome)->bool {
    *outcome!=crate::gpu::compbench::PreparationOutcome::Failed
}

struct RuntimeJournal;
impl Journal for RuntimeJournal {
    fn states(&self)->io::Result<HashMap<u64,Attempt>> {
        use crate::gpu::before_play::EntryState;
        Ok(crate::gpu::before_play::entry_states()?.into_iter().map(|(id,s)|(id,match s {
            EntryState::Begun=>Attempt::Begun,EntryState::Done=>Attempt::Done,EntryState::Failed=>Attempt::Failed,EntryState::Unfinished=>Attempt::Unfinished
        })).collect())
    }
    fn note(&self,id:u64,s:Attempt,forced:bool)->io::Result<()> {
        use crate::gpu::before_play::EntryState;
        crate::gpu::before_play::note_entry(id,match s {
            Attempt::Begun=>EntryState::Begun,Attempt::Done=>EntryState::Done,Attempt::Failed=>EntryState::Failed,Attempt::Unfinished=>EntryState::Unfinished
        },forced)
    }
}
thread_local! {static SPECULATIVE:std::cell::Cell<bool>=const {std::cell::Cell::new(false)};}
fn with_speculation<T>(on:bool,work:impl FnOnce()->T)->T {
    struct Restore(bool);
    impl Drop for Restore {fn drop(&mut self){SPECULATIVE.with(|s|s.set(self.0));}}
    let _restore=Restore(SPECULATIVE.with(|s|s.replace(on)));
    work()
}
pub(crate) fn speculating<T>(work:impl FnOnce()->T)->T {with_speculation(true,work)}
pub(crate) fn is_speculating()->bool {SPECULATIVE.with(|s|s.get())}

static ACTIVE:parking_lot::Mutex<Option<std::sync::Arc<Guard<RuntimeJournal>>>>=parking_lot::Mutex::new(None);
fn active()->io::Result<std::sync::Arc<Guard<RuntimeJournal>>> {
    let mut g=ACTIVE.lock();
    if let Some(g)=g.as_ref(){return Ok(g.clone());}
    let next=std::sync::Arc::new(Guard::new(RuntimeJournal)?);
    for id in next.blocked(){crate::warn!("shader preparation: entry {id:016x} was unfinished or failed for this driver/translator; skipped");}
    *g=Some(next.clone());Ok(next)
}
pub(crate) fn runtime_allows(id:u64)->bool {
    // An unavailable journal is retried at admission, where failure is fatal to
    // preparation of this entry, never to the game's ordinary replay path.
    active().map_or(true,|g|g.allows(id))
}
pub(crate) fn run_runtime<T>(id:u64,work:impl FnOnce()->T,success:impl FnOnce(&T)->bool)->Result<T,Error> {
    let g=active().map_err(Error::Journal)?;
    let result=g.run(id,||crate::gpu::admission::preparing_guard(||with_speculation(false,||crate::gpu::admission::track_deferral(work))),
        |(value,deferred)| *deferred || success(value)).map(|(value,_)|value);
    if let Err(e)=&result {
        match e {
            Error::Journal(e)=>crate::warn!("shader preparation: entry {id:016x} has no durable attempt record ({:?}); not compiled",e.kind()),
            Error::Quarantined=>crate::warn!("shader preparation: quarantined entry {id:016x} skipped"),
            Error::Panicked=>crate::warn!("shader preparation: entry {id:016x} panicked and is quarantined"),
            Error::Busy=>{},
        }
    }
    result
}

/// Every speculative shader build, regardless of where its settings came
/// from, has the same durable guard. Ordinary dispatch does not call this.
pub(crate) fn build<T>(translation_key:u64,work:impl FnOnce()->Result<T,String>)->Result<T,String> {
    let id=super::reconcile::compute_id(translation_key);
    run_runtime(id,work,|r|r.is_ok()).unwrap_or_else(|e|Err(format!("preparation guard: {e:?}")))
}

/// The full native graphics key includes both stages and fixed-function state.
pub(crate) fn graphics<T>(key:u64,work:impl FnOnce()->Result<T,String>)->Result<T,String> {
    use std::hash::{Hash,Hasher};
    let mut h=std::collections::hash_map::DefaultHasher::new();
    [0x67524543,key as u32,(key>>32)as u32].as_slice().hash(&mut h);
    run_runtime(h.finish(),work,|r|r.is_ok()).unwrap_or_else(|e|Err(format!("preparation guard: {e:?}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{io::Write,path::PathBuf};
    #[derive(Clone)]
    struct FileJournal {path:PathBuf,scope:String}
    impl Journal for FileJournal {
        fn states(&self)->io::Result<HashMap<u64,Attempt>> {
            let text=match std::fs::read_to_string(&self.path){Ok(t)=>t,Err(e)if e.kind()==io::ErrorKind::NotFound=>return Ok(HashMap::new()),Err(e)=>return Err(e)};
            let mut lines=text.lines();
            if lines.next()!=Some(self.scope.as_str()){return Ok(HashMap::new());}
            Ok(lines.filter_map(|l|{
                let l=l.strip_suffix(" .")?;let mut w=l.split_whitespace();
                let id=u64::from_str_radix(w.next()?,16).ok()?;
                let state=match w.next()?{"b"=>Attempt::Begun,"d"=>Attempt::Done,"f"=>Attempt::Failed,_=>return None};
                Some((id,state))
            }).collect())
        }
        fn note(&self,id:u64,state:Attempt,_forced:bool)->io::Result<()> {
            let had=std::fs::read_to_string(&self.path).unwrap_or_default();
            if had.lines().next()!=Some(self.scope.as_str()) {
                let mut f=std::fs::File::create(&self.path)?;writeln!(f,"{}",self.scope)?;f.sync_all()?;
            }
            let mut f=std::fs::OpenOptions::new().append(true).open(&self.path)?;
            let s=match state{Attempt::Begun=>"b",Attempt::Done=>"d",Attempt::Failed=>"f",Attempt::Unfinished=>"u"};
            writeln!(f,"{id:016x} {s} .")?;f.sync_data()
        }
    }
    struct Temp(PathBuf);
    impl Temp {
        fn new()->Self {
            static N:std::sync::atomic::AtomicUsize=std::sync::atomic::AtomicUsize::new(0);
            let p=std::env::temp_dir().join(format!("p5-entry-guard-{}-{}",std::process::id(),N.fetch_add(1,std::sync::atomic::Ordering::Relaxed)));
            std::fs::create_dir_all(&p).unwrap();Self(p)
        }
        fn journal(&self)->FileJournal {FileJournal{path:self.0.join("built-ahead.txt"),scope:"translator-a driver-a".into()}}
    }
    impl Drop for Temp {fn drop(&mut self){let _=std::fs::remove_dir_all(&self.0);}}
    #[test]
    fn speculative_scope_restores_nested_and_panicked_work() {
        assert!(!is_speculating());
        speculating(|| {
            assert!(is_speculating());
            with_speculation(false,||assert!(!is_speculating()));
            assert!(is_speculating());
        });
        assert!(!is_speculating());
        let _=std::panic::catch_unwind(||speculating(||panic!("scope test")));
        assert!(!is_speculating(),"ordinary dispatch must never inherit speculative policy");
    }
    #[test]
    #[ignore="child of unlisted_compute_death_is_not_retried; no game or GPU"]
    fn unlisted_compute_child() {
        let path=PathBuf::from(std::env::var_os("PRISM_UNLISTED_STORE").expect("child store"));
        crate::gpu::precompile::set_store(path.join("shader-specs.txt"));
        assert!(!crate::gpu::precompile::shared::loading::has_list());
        let key=std::env::var("PRISM_UNLISTED_KEY").ok().map(|v|u64::from_str_radix(&v,16).unwrap()).unwrap_or(0x1234);
        if std::env::var("PRISM_UNLISTED_PHASE").as_deref()==Ok("crash") {
            let _:Result<(),String>=build(key,||std::process::exit(86));
            panic!("first unlisted build must enter the work");
        }
        let journal=path.join("built-ahead.txt");
        let before=std::fs::read(&journal).unwrap();
        let retry:Result<(),String>=build(key,||std::process::exit(89));
        assert!(retry.as_ref().is_err_and(|e|e.contains("Quarantined")));
        assert_eq!(std::fs::read(&journal).unwrap(),before);
        assert_eq!(build(key ^ 1,||Ok(true)),Ok(true),"another version must remain buildable");
    }
    #[test]
    fn unlisted_compute_death_is_not_retried() {
        let t=Temp::new();
        for (phase,expected) in [("crash",86),("retry",0)] {
            let output=std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--ignored","--exact","gpu::precompile::shared::guard::tests::unlisted_compute_child","--test-threads=1"])
                .env("PRISM_UNLISTED_STORE",&t.0).env("PRISM_UNLISTED_PHASE",phase)
                .output().unwrap();
            assert_eq!(output.status.code(),Some(expected),"{phase}: {}",String::from_utf8_lossy(&output.stderr));
        }
        let key=std::env::var("PRISM_UNLISTED_KEY").ok().map(|v|u64::from_str_radix(&v,16).unwrap()).unwrap_or(0x1234);
        eprintln!("unlisted child: translation {key:016x}, guarded entry {:016x}, first death86, retry skipped, neighbor admitted",super::super::reconcile::compute_id(key));
    }
    /// One session of `an_orderly_end_leaves_its_entries_to_the_next_start`: `begins` an entry on a
    /// worker and ends meanwhile (by the player's quit, a SIGTERM or a kill), or asks for it.
    #[cfg(unix)]
    #[test]
    #[ignore="child of an_orderly_end_leaves_its_entries_to_the_next_start; no game or GPU"]
    fn session_child() {
        let path=PathBuf::from(std::env::var_os("PRISM_UNLISTED_STORE").expect("child store"));
        let how=std::env::var("PRISM_SESSION_ENDS").unwrap();
        crate::platform::signals::install(-1).unwrap();
        crate::gpu::precompile::set_store(path.join("shader-specs.txt"));
        if how=="asks" {
            let ran=std::cell::Cell::new(false);
            let r=build(0x77,||{ran.set(true);Ok(())});
            assert_eq!(r.is_ok(),ran.get());
            std::process::exit(if ran.get() {10} else {11});
        }
        if how=="quit then worker crash" {
            let (ready, entered) = std::sync::mpsc::channel();
            let (crash, crash_now) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let _stack = crate::platform::signals::SignalStack::new().unwrap();
                let _: Result<(), String> = build(0x77, || {
                    ready.send(()).unwrap();
                    crash_now.recv().unwrap();
                    unsafe { libc::raise(libc::SIGSEGV) };
                    std::thread::sleep(std::time::Duration::from_secs(30));
                    Ok(())
                });
            });
            entered.recv().unwrap();
            crate::platform::signals::end_compiles_asked();
            crash.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_secs(30));
            panic!("the crash did not end the child");
        }
        if how=="quit then worker fault" {
            let (ready, entered) = std::sync::mpsc::channel();
            let (crash, crash_now) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let _: Result<(), String> = build(0x77, || {
                    ready.send(()).unwrap();
                    crash_now.recv().unwrap();
                    // The runtime panic hook ends compiles on this same worker, then exits101.
                    crate::platform::signals::end_compiles(0);
                    unsafe { libc::_exit(101) }
                });
            });
            entered.recv().unwrap();
            // SIGTERM/window quit can leave workers running until shutdown completes.
            crate::platform::signals::end_compiles(0);
            crash.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_secs(30));
            panic!("worker did not end the child");
        }
        if how=="by itself" {
            // (A panic in a translation ends the process through the same call.)
            let _:Result<(),String>=build(0x77,||{crate::platform::signals::end_compiles(0);unsafe{libc::_exit(101)}});
        }
        let (tx,rx)=std::sync::mpsc::channel();
        let worker=std::thread::spawn(move||{
            // (Finished before the other begins: an end does not touch it.)
            build(0x78,||Ok(())).unwrap();
            build(0x77,||->Result<(),String>{
                tx.send(()).unwrap();std::thread::sleep(std::time::Duration::from_secs(60));Ok(())
            })
        });
        rx.recv().unwrap();
        match how.as_str() {
            "worker term"=>{
                use std::os::unix::thread::JoinHandleExt;
                // External sender, signal delivered on the innocent compiling thread.
                assert_eq!(unsafe{libc::pthread_kill(worker.as_pthread_t(),libc::SIGTERM)},0);
                std::thread::sleep(std::time::Duration::from_secs(30));
            }
            "quit after compact"=>{
                let p=path.join("built-ahead.txt");
                let mut f=std::fs::OpenOptions::new().append(true).open(&p).unwrap();
                f.write_all(&vec![b'#';(33<<20)+1]).unwrap();f.write_all(b"\n").unwrap();drop(f);
                // (A large journal stays the same file while the worker's entry is live.)
                crate::gpu::before_play::note_entry(0xDEAD,crate::gpu::before_play::EntryState::Done,true).unwrap();
                assert!(std::fs::metadata(p).unwrap().len()>32<<20);
                // (And no other entry is admitted to it meanwhile.)
                assert!(build(0x79,||->Result<(),String>{unreachable!()}).is_err());
                crate::platform::signals::end_compiles(0);unsafe{libc::_exit(0)}
            }
            "quit"=>{crate::platform::signals::end_compiles(0);unsafe{libc::_exit(0)}}
            "term"=>unsafe{libc::raise(libc::SIGTERM);}
            "kill"=>unsafe{libc::raise(libc::SIGKILL);}
            _=>unreachable!(),
        }
        panic!("still here after {how}");
    }
    #[cfg(unix)]
    #[test]
    fn an_orderly_end_leaves_its_entries_to_the_next_start() {
        let session=|t:&Temp,how:&str|std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--ignored","--exact","gpu::precompile::shared::guard::tests::session_child","--test-threads=1"])
            .env("PRISM_UNLISTED_STORE",&t.0).env("PRISM_SESSION_ENDS",how).output().unwrap().status.code();
        let mut wrong=Vec::new();
        for (sessions,made) in [
            (&["quit"][..],true),
            (&["term"],true),
            (&["quit","term"],true),
            (&["kill"],false),
            (&["by itself"],false),
            (&["quit","kill"],false),
            (&["quit","by itself"],false),
            (&["quit then worker crash"],false),
            // One that never comes to its end is given up: nothing says it ever would.
            (&["quit","quit","quit"],false),
        ] {
            let t=Temp::new();
            for s in sessions {session(&t,s);}
            let got=session(&t,"asks");
            if got!=Some(if made{10}else{11}) {wrong.push(format!("after {sessions:?}: made {made} expected, the child ended with {got:?}"));}
            if made&&session(&t,"asks")!=Some(10) {wrong.push(format!("after {sessions:?}: not made a second time"));}
        }
        // A store of a version before this one: nothing there tells a quit from a crash, so its
        // unfinished entries are tried once more, and once only.
        for (sessions,made) in [(&[][..],true),(&["kill"][..],false)] {
            let t=Temp::new();
            session(&t,"kill");
            let p=t.0.join("built-ahead.txt");
            let old=std::fs::read_to_string(&p).unwrap().lines().map(|l|if l.starts_with("E1 ")&&!l.ends_with(" D .") {format!("{} B .\n",l.rsplitn(3,' ').nth(2).unwrap())}else{format!("{l}\n")}).collect::<String>();
            assert_eq!(old.matches(" B .\n").count(),2,"{old}");
            std::fs::write(&p,old).unwrap();
            for s in sessions {session(&t,s);}
            let got=session(&t,"asks");
            if got!=Some(if made{10}else{11}) {wrong.push(format!("old store, then {sessions:?}: made {made} expected, the child ended with {got:?}"));}
        }
        assert!(wrong.is_empty(),"{}",wrong.join("\n"));
    }
    #[cfg(unix)]
    #[test]
    fn review_orderly_end_followed_by_worker_fault_stays_blocked() {
        let t=Temp::new();
        let session=|how:&str|std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--ignored","--exact","gpu::precompile::shared::guard::tests::session_child","--test-threads=1"])
            .env("PRISM_UNLISTED_STORE",&t.0).env("PRISM_SESSION_ENDS",how).output().unwrap().status.code();
        assert_eq!(session("quit then worker fault"),Some(101));
        let journal=std::fs::read_to_string(t.0.join("built-ahead.txt")).unwrap();
        eprintln!("review journal after quit then worker fault:\n{journal}");
        assert_eq!(session("asks"),Some(11),"worker really failed after quit; it must remain quarantined");
    }
    #[cfg(unix)]
    #[test]
    fn review_orderly_end_after_compaction_is_retryable() {
        let t=Temp::new();
        let session=|how:&str|std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--ignored","--exact","gpu::precompile::shared::guard::tests::session_child","--test-threads=1"])
            .env("PRISM_UNLISTED_STORE",&t.0).env("PRISM_SESSION_ENDS",how).output().unwrap().status.code();
        assert_eq!(session("quit after compact"),Some(0));
        let journal=std::fs::read_to_string(t.0.join("built-ahead.txt")).unwrap();
        eprintln!("review journal after compact then quit:\n{journal}");
        assert_eq!(session("asks"),Some(10),"orderly quit after compaction must not quarantine the live worker");
        // (And that start, with nothing under way yet, wrote the large one anew.)
        assert!(std::fs::metadata(t.0.join("built-ahead.txt")).unwrap().len()<16<<20);
    }
    #[cfg(unix)]
    #[test]
    fn review_orderly_end_signal_on_worker_is_retryable() {
        let t=Temp::new();
        let session=|how:&str|std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--ignored","--exact","gpu::precompile::shared::guard::tests::session_child","--test-threads=1"])
            .env("PRISM_UNLISTED_STORE",&t.0).env("PRISM_SESSION_ENDS",how).output().unwrap();
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(session("worker term").status.signal(),Some(libc::SIGTERM));
        let journal=std::fs::read_to_string(t.0.join("built-ahead.txt")).unwrap();
        eprintln!("review journal after SIGTERM on worker:\n{journal}");
        assert_eq!(session("asks").status.code(),Some(10),"external SIGTERM is not the worker's fault");
    }
    #[test]
    fn child_dies_inside_guarded_entry() {
        let Some(path)=std::env::var_os("PRISM_GUARD_CHILD") else{return};
        let j=FileJournal{path:path.into(),scope:"translator-a driver-a".into()};
        let g=Guard::new(j).unwrap();
        let _=g.run(0x1234,||std::process::exit(86),|_:&()|true);
        panic!("child work must terminate the process");
    }
    #[test]
    fn process_death_is_skipped_on_the_next_start() {
        let t=Temp::new();let j=t.journal();
        let status=std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--exact").arg("gpu::precompile::shared::guard::tests::child_dies_inside_guarded_entry")
            .env("PRISM_GUARD_CHILD",&j.path)
            .stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status().unwrap();
        assert_eq!(status.code(),Some(86));
        assert_eq!(j.states().unwrap().get(&0x1234),Some(&Attempt::Begun));
        let next=Guard::new(j).unwrap();
        assert_eq!(next.blocked(),[0x1234]);
        assert!(matches!(next.run(0x1234,||panic!("must not re-enter bad work"),|_:&()|true),Err(Error::Quarantined)));
    }
    #[test]
    fn completion_and_failure_are_scoped_and_unstarted_work_resumes() {
        let t=Temp::new();let j=t.journal();let first=Guard::new(j.clone()).unwrap();
        assert!(first.run(1,||true,|x|*x).unwrap());
        assert!(!first.run(2,||false,|x|*x).unwrap());
        let next=Guard::new(j.clone()).unwrap();
        assert!(next.allows(1)); // native presence, not guard state, decides completed work.
        assert!(!next.allows(2));assert!(next.allows(3));
        let other=Guard::new(FileJournal{scope:"translator-b driver-a".into(),..j}).unwrap();
        assert!(other.allows(2));
    }
    #[test]
    fn concurrent_attempt_waits_for_the_owner_and_observes_its_failure() {
        let t=Temp::new();let guard=std::sync::Arc::new(Guard::new(t.journal()).unwrap());
        let (started,entered)=std::sync::mpsc::channel();
        let (release,wait)=std::sync::mpsc::channel();
        let a=guard.clone();let owner=std::thread::spawn(move||a.run(9,||{started.send(()).unwrap();wait.recv().unwrap();false},|x|*x));
        entered.recv().unwrap();assert!(guard.allows(9),"active is missing, not quarantined");
        let (result,ready)=std::sync::mpsc::channel();
        let b=guard.clone();let follower=std::thread::spawn(move||{
            let r=b.run(9,||panic!("failed owner must not be repeated"),|_:&()|true);result.send(matches!(r,Err(Error::Quarantined))).unwrap();
        });
        assert!(ready.recv_timeout(std::time::Duration::from_millis(20)).is_err(),"must wait, not skip active work");
        release.send(()).unwrap();assert!(!owner.join().unwrap().unwrap());
        assert!(ready.recv().unwrap());follower.join().unwrap();
    }
    #[test]
    fn native_memory_deferral_is_retryable_and_not_a_failed_shader() {
        let t=Temp::new(); let j=t.journal(); let g=Guard::new(j.clone()).unwrap();
        let result=g.run(71, || crate::gpu::admission::track_deferral(||
            crate::gpu::admission::preparing(true, || crate::gpu::admission::enter_checked(
                crate::gpu::admission::SAFE_WORDS+1, 1, 0, false).map(|_| ()))),
            |(r,deferred)| *deferred || r.is_ok());
        assert!(result.unwrap().0.is_err());
        assert!(g.allows(71));
        assert!(Guard::new(j).unwrap().allows(71), "no quarantine after a normal resource skip");
    }
    #[test]
    fn deliberate_skip_stays_missing_without_quarantining_the_entry() {
        use crate::gpu::compbench::PreparationOutcome as Outcome;
        let t=Temp::new();let j=t.journal();let first=Guard::new(j.clone()).unwrap();
        assert_eq!(first.run(7,||Outcome::Skipped,completed).unwrap(),Outcome::Skipped);
        let next=Guard::new(j.clone()).unwrap();
        assert!(next.allows(7),"no translation or failed compile occurred");
        assert_eq!(next.run(7,||Outcome::Failed,completed).unwrap(),Outcome::Failed);
        assert!(!Guard::new(j).unwrap().allows(7),"real failures remain blocked");
    }
    /// Forced: both rows of a first attempt, and every failure. Not: a repeat of what finished.
    #[test]
    fn only_what_never_finished_is_forced_to_the_drive() {
        #[derive(Clone,Default)]
        struct Rows(std::sync::Arc<Mutex<Vec<(u64,Attempt,bool)>>>);
        impl Journal for Rows {
            fn states(&self)->io::Result<HashMap<u64,Attempt>>{Ok(self.0.lock().unwrap().iter().map(|r|(r.0,r.1)).collect())}
            fn note(&self,id:u64,s:Attempt,forced:bool)->io::Result<()>{self.0.lock().unwrap().push((id,s,forced));Ok(())}
        }
        let j=Rows::default(); let g=Guard::new(j.clone()).unwrap();
        g.run(1,||(),|_|true).unwrap(); g.run(1,||(),|_|true).unwrap();
        // The next session: 1 is known, 2 is not; then 1 fails.
        let g=Guard::new(j.clone()).unwrap();
        g.run(1,||(),|_|true).unwrap(); g.run(2,||(),|_|true).unwrap(); g.run(1,||(),|_|false).unwrap();
        assert!(!g.allows(1)&&!Guard::new(j.clone()).unwrap().allows(1),"a failure blocks, whatever was before");
        use Attempt::*;
        assert_eq!(*j.0.lock().unwrap(),[(1,Begun,true),(1,Done,true),(1,Begun,false),(1,Done,false),
            (1,Begun,false),(1,Done,false),(2,Begun,true),(2,Done,true),(1,Begun,false),(1,Failed,true)]);
    }
    /// The process dies in the work of an entry that finished before: its unforced row is there.
    #[test]
    fn a_begun_row_that_is_not_forced_still_blocks_the_next_session() {
        let t=Temp::new(); let j=t.journal();
        Guard::new(j.clone()).unwrap().run(5,||(),|_|true).unwrap();
        j.note(5,Attempt::Begun,false).unwrap();
        assert!(!Guard::new(j).unwrap().allows(5));
    }
    #[test]
    fn failed_begun_write_never_calls_the_work() {
        struct NoWrite;
        impl Journal for NoWrite {
            fn states(&self)->io::Result<HashMap<u64,Attempt>>{Ok(HashMap::new())}
            fn note(&self,_:u64,_:Attempt,_:bool)->io::Result<()>{Err(io::Error::new(io::ErrorKind::PermissionDenied,"test"))}
        }
        let g=Guard::new(NoWrite).unwrap();
        assert!(matches!(g.run(1,||panic!("no durable begun"),|_:&()|true),Err(Error::Journal(_))));
    }
}
