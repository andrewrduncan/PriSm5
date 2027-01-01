//! One journal for logical completion, indexed native files and entry attempts. Entry
//! beginnings are durable before code translation; a cut record is never a state transition.
use super::*;
use std::io::{self, BufRead, Read, Write};
use std::path::Path;

const LIMIT: u64 = 64 << 20;
const COMPACT: u64 = 16 << 20;
static WRITER: Mutex<()> = Mutex::new(());
#[cfg(test)]
thread_local! { static BARRIERS:std::cell::Cell<usize>=const {std::cell::Cell::new(0)}; }

pub(super) fn read(path: &Path) -> io::Result<String> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?.take(LIMIT + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > LIMIT { return Err(io::Error::other("build journal exceeds its size limit")); }
    String::from_utf8(bytes).map_err(|_| io::Error::other("build journal is not UTF-8"))
}

fn compact_key(line: &str) -> Option<String> {
    let body = line.strip_suffix(" .")?;
    if let Some(j) = body.strip_prefix("F1 ") {
        let v: serde_json::Value = serde_json::from_str(j).ok()?;
        return Some(format!("F:{}:{}:{}", v.get("scope")?.as_str()?, v.pointer("/file/binary")?.as_bool()?, v.pointer("/file/name")?.as_str()?));
    }
    let words: Vec<_> = body.split_whitespace().collect();
    if words.len() >= 5 && attempt_tag(words[0]) && words[1].len() == 64
        && words[1].bytes().all(|b| b.is_ascii_hexdigit()) && attempt_fields(&words[2..]) {
        return Some(format!("A:{}:{}:{}:{}",words[1],words[2],words[3],words[4]));
    }
    if words.first() == Some(&"E1") && words.len() == 4
        && words[1].len() == 64 && words[1].bytes().all(|b| b.is_ascii_hexdigit())
        && words[2].len() == 16 && u64::from_str_radix(words[2],16).is_ok()
        && matches!(words[3], "B" | "S" | "D" | "F" | "U1" | "U2" | "U3") {
        return Some(format!("E:{}:{}", words[1], words[2]));
    }
    let id = *words.first()?;
    (id.len() == 16 && u64::from_str_radix(id, 16).is_ok()).then(|| format!("P:{id}"))
}

fn compact(path: &Path) -> io::Result<()> {
    let text = read(path)?;
    let mut lines = text.lines();
    let head = lines.next().ok_or_else(|| io::Error::other("build journal has no identity"))?;
    let mut latest = std::collections::BTreeMap::new();
    let mut other = std::collections::BTreeSet::new();
    for line in lines {
        if line.len() > 16_384 { continue; }
        if let Some(key) = compact_key(line) { latest.insert(key, line); }
        else if line.starts_with('#') { other.insert(line); }
        // Unknown or cut rows grant no completion and are not kept by compaction.
    }
    let mut bytes = format!("{head}\n");
    for line in other.into_iter().chain(latest.into_values()) { bytes.push_str(line); bytes.push('\n'); }
    let tmp = path.with_extension(format!("{}-journal.tmp", std::process::id()));
    let mut file = std::fs::File::create(&tmp)?;
    file.write_all(bytes.as_bytes())?;
    file.sync_all()?;
    std::fs::rename(&tmp, path)?;
    super::unfinished::rewritten(path);
    #[cfg(unix)]
    if let Some(parent) = path.parent() { std::fs::File::open(parent)?.sync_all()?; }
    Ok(())
}

/// A journal grown large is written anew, under the writers' lock and while no entry is under way:
/// an end (`unfinished`, in a signal handler, without a lock) writes into the file it finds open,
/// and would say it to the replaced one.
fn compact_if_idle(path: &Path) -> io::Result<()> {
    let len = std::fs::metadata(path).map_or(0, |m| m.len());
    if len > COMPACT && !super::unfinished::any() { compact(path)?; }
    Ok(())
}

/// `f`, the registration of an entry, under the writers' lock: no journal is replaced meanwhile.
/// Past half its limit (a journal at its limit is not read any more) none is admitted until those
/// under way have ended and it is written anew.
pub(super) fn registering<R>(path: &Path, f: impl FnOnce() -> R) -> io::Result<R> {
    let _writer = WRITER.lock();
    compact_if_idle(path)?;
    if std::fs::metadata(path).is_ok_and(|m| m.len() > LIMIT / 2) && super::unfinished::any() {
        return Err(io::Error::other("build journal waits to be written anew"));
    }
    Ok(f())
}

pub(in crate::gpu) fn append(path: &Path, rows: &str, durable: bool) -> io::Result<()> {
    if !rows.ends_with(" .\n") || rows.len() as u64 > LIMIT { return Err(io::Error::other("invalid build journal row")); }
    let _writer = WRITER.lock();
    compact_if_idle(path)?;
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    file.write_all(rows.as_bytes())?;
    if durable {
        file.sync_data()?;
        #[cfg(test)]
        BARRIERS.with(|n|n.set(n.get()+1));
        // The first attempt can create this journal. Its directory entry must reach
        // disk too before the translator is allowed to see the entry.
        #[cfg(unix)]
        if let Some(parent) = path.parent() { std::fs::File::open(parent)?.sync_all()?; }
    }
    Ok(())
}

// Rows reach the kernel immediately, so killing this process cannot leave a buffered
// Done for work which never finished. Only the costly durability barriers are grouped.
thread_local! {
    static SUCCESS: std::cell::RefCell<Option<HashMap<std::path::PathBuf,(usize,std::time::Instant)>>> = const { std::cell::RefCell::new(None) };
}
pub(crate) struct SuccessBatch;
impl SuccessBatch {
    pub(crate) fn new() -> Self {
        SUCCESS.with(|s| { assert!(s.borrow().is_none(), "nested journal batch"); *s.borrow_mut()=Some(HashMap::new()); });
        Self
    }
    pub(crate) fn finish(self) -> io::Result<()> { flush_success() }
}
impl Drop for SuccessBatch {
    fn drop(&mut self) {
        if let Err(e)=flush_success() { crate::warn!("shader journal: final batch sync failed: {e}"); }
    }
}
fn sync_path(path:&Path)->io::Result<()> {
    let _writer=WRITER.lock();
    std::fs::OpenOptions::new().append(true).open(path)?.sync_data()?;
    #[cfg(test)]
    BARRIERS.with(|n|n.set(n.get()+1));
    #[cfg(unix)]
    if let Some(parent)=path.parent() {std::fs::File::open(parent)?.sync_all()?;}
    Ok(())
}
fn flush_success()->io::Result<()> {
    let pending=SUCCESS.with(|s|s.borrow_mut().take());
    let mut result=Ok(());
    for path in pending.into_iter().flat_map(|p|p.into_keys()) {
        if let Err(e)=sync_path(&path) {result=Err(e);}
    }
    result
}
/// Used only for finished receipts and Done. Begin and failure bypass this lane.
pub(in crate::gpu) fn append_success(path:&Path,rows:&str)->io::Result<()> {
    let batching=SUCCESS.with(|s|s.borrow().is_some());
    if !batching || super::super::precompile::shared::guard::force_all() {return append(path,rows,true);}
    append(path,rows,false)?;
    let due=SUCCESS.with(|s| {
        let mut s=s.borrow_mut();
        let (count,start)=s.as_mut().unwrap().entry(path.to_owned()).or_insert((0,std::time::Instant::now()));
        *count+=1;
        *count>=256 || start.elapsed()>=std::time::Duration::from_secs(2)
    });
    if due {
        sync_path(path)?;
        SUCCESS.with(|s| {s.borrow_mut().as_mut().unwrap().remove(path);});
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EntryState {
    /// The process ended by a crash or a kill in the entry's work, or it is under way.
    Begun,
    Done,
    Failed,
    /// Not finished, and not for its own doing: the process ended orderly (`unfinished`).
    Unfinished,
}
/// The orderly ends met by each entry that has not finished since, as read by `entry_states`.
static ENDS: Mutex<Option<HashMap<u64, u32>>> = Mutex::new(None);

fn scope(head: &str) -> io::Result<String> {
    let mut hash = dsconfig::sha::Sha256::new()?;
    hash.update(head.as_bytes())?;
    Ok(dsconfig::sha::hex(&hash.finish()?))
}

fn header(path: &Path) -> io::Result<String> {
    let mut s = String::new();
    io::BufReader::new(std::fs::File::open(path)?.take(8192)).read_line(&mut s)?;
    if !s.ends_with('\n') { return Err(io::Error::other("build journal header is incomplete")); }
    Ok(s.trim_end_matches(['\r','\n']).to_owned())
}

/// `forced`: on the drive before this returns.
pub(crate) fn note_entry(id: u64, state: EntryState, forced: bool) -> io::Result<()> {
    super::ensure_record();
    let path = super::record_path().ok_or_else(|| io::Error::other("build journal unavailable"))?;
    let head = super::record_head();
    if header(&path)? != head { return Err(io::Error::other("build journal identity unavailable")); }
    // (A beginning was 'B' before 2027-01-01, whatever ended it: `states`.)
    let token = match state {
        EntryState::Begun => 'S', EntryState::Done => 'D', EntryState::Failed => 'F',
        EntryState::Unfinished => return Err(io::Error::other("only an ending process leaves entries unfinished")),
    };
    let scope = scope(&head)?;
    let row = format!("E1 {scope} {id:016x} {token} .\n");
    if state == EntryState::Begun {
        let ends = ENDS.lock().as_ref().and_then(|e| e.get(&id).copied()).unwrap_or(0);
        let begun = registering(&path, || super::unfinished::begins(&path, &scope, id, ends))?;
        let noted = append(&path, &row, forced);
        if noted.is_err() || begun.too_late() {
            super::unfinished::over(id);
            noted?;
            return Err(io::ErrorKind::Interrupted.into());
        }
        return Ok(());
    }
    let noted = if state==EntryState::Done && SUCCESS.with(|s|s.borrow().is_some()) {append_success(&path,&row)}
        else {append(&path, &row, forced)};
    super::unfinished::over(id);
    if state == EntryState::Done && let Some(e) = ENDS.lock().as_mut() { e.remove(&id); }
    noted
}

/// What stands last of each entry. A 'B', of a version that left one behind in a crash and in a quit
/// alike, gives it one more try: that one begins with 'S'.
fn states(text: &str, head: &str) -> io::Result<HashMap<u64, EntryState>> {
    Ok(states_ends(text, head)?.into_iter().map(|(id, (s, _))| (id, s)).collect())
}

/// With the orderly ends each met in a row; at `unfinished::MOST` it counts as begun for good.
fn states_ends(text: &str, head: &str) -> io::Result<HashMap<u64, (EntryState, u32)>> {
    let mut lines = text.lines();
    if lines.next() != Some(head) { return Ok(HashMap::new()); }
    let wanted = scope(head)?;
    let mut out = HashMap::new();
    for line in lines {
        let Some(body) = line.strip_prefix("E1 ").and_then(|l| l.strip_suffix(" .")) else { continue };
        let mut w = body.split_whitespace();
        if w.next() != Some(wanted.as_str()) { continue; }
        let Some(id) = w.next().filter(|s| s.len() == 16).and_then(|s| u64::from_str_radix(s, 16).ok()) else { continue };
        let state = match w.next() {
            Some("B") => (EntryState::Unfinished, 0),
            Some("S") => (EntryState::Begun, 0),
            Some("D") => (EntryState::Done, 0),
            Some("F") => (EntryState::Failed, 0),
            Some(u @ ("U1" | "U2" | "U3")) => {
                let n = u32::from(u.as_bytes()[1] - b'0');
                (if n < super::unfinished::MOST { EntryState::Unfinished } else { EntryState::Begun }, n)
            }
            _ => continue,
        };
        if w.next().is_none() { out.insert(id, state); }
    }
    Ok(out)
}

pub(crate) fn entry_states() -> io::Result<HashMap<u64, EntryState>> {
    super::ensure_record();
    let path = super::record_path().ok_or_else(|| io::Error::other("build journal unavailable"))?;
    let all = states_ends(&read(&path)?, &super::record_head())?;
    *ENDS.lock() = Some(all.iter().filter(|(_, v)| v.1 > 0).map(|(&id, v)| (id, v.1)).collect());
    Ok(all.into_iter().map(|(id, (s, _))| (id, s)).collect())
}

fn attempt_tag(s:&str)->bool { matches!(s,"@begin"|"@done"|"@failed"|"@cancel") }
fn attempt_fields(words:&[&str])->bool {
    words.len()>=3 && words[0].len()==16 && u64::from_str_radix(words[0],16).is_ok()
        && words[1].parse::<u32>().is_ok()
        && !words[2].is_empty() && words[2].len()<=64
        && words[2].bytes().all(|b|b.is_ascii_alphanumeric()||matches!(b,b'-'|b'_'|b'.'))
}

/// Loader-owned guard policy and process/session identity. Caller rows are
/// `@begin|@done|@failed|@cancel <entry16hex> <pid> <session> [details]`.
/// Scope and the complete-row terminator are supplied here, in the SAME journal.
pub(crate) fn attempt_append(record:&str)->io::Result<()> {
    if record.len()>4096 || record.bytes().any(|b|!b.is_ascii()||b.is_ascii_control()) {
        return Err(io::Error::other("invalid entry attempt record"));
    }
    let words:Vec<_>=record.split_whitespace().collect();
    if words.is_empty() || !attempt_tag(words[0]) || !attempt_fields(&words[1..]) {
        return Err(io::Error::other("invalid entry attempt fields"));
    }
    super::ensure_record();
    let path=super::record_path().ok_or_else(||io::Error::other("build journal unavailable"))?;
    let head=super::record_head();
    if header(&path)?!=head {return Err(io::Error::other("build journal identity unavailable"));}
    let row=format!("{} {} {} .\n",words[0],scope(&head)?,words[1..].join(" "));
    append(&path,&row,true)
}

fn attempts(text:&str,head:&str)->io::Result<Vec<String>> {
    let mut lines=text.lines();
    if lines.next()!=Some(head) {return Ok(Vec::new());}
    let wanted=scope(head)?;
    Ok(lines.filter_map(|line| {
        if line.len()>8192 {return None;}
        let body=line.strip_suffix(" .")?;
        let words:Vec<_>=body.split_whitespace().collect();
        if words.len()<5 || !attempt_tag(words[0]) || words[1]!=wanted || !attempt_fields(&words[2..]) {return None;}
        Some(format!("{} {}",words[0],words[2..].join(" ")))
    }).collect())
}

pub(crate) fn attempt_rows()->io::Result<Vec<String>> {
    super::ensure_record();
    let path=super::record_path().ok_or_else(||io::Error::other("build journal unavailable"))?;
    attempts(&read(&path)?,&super::record_head())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    struct Temp(PathBuf);
    impl Drop for Temp { fn drop(&mut self) { let _=std::fs::remove_dir_all(&self.0); } }
    fn temp() -> Temp {
        let base=std::env::var_os("CARGO_TARGET_DIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let p=base.join(format!("entry-journal-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
        std::fs::create_dir_all(&p).unwrap();Temp(p)
    }
    fn row(head:&str,id:u64,tag:char)->String {format!("E1 {} {id:016x} {tag} .\n",scope(head).unwrap())}
    #[test]
    fn begun_done_failed_and_cut_rows_are_scoped() {
        let head="# translator-a driver-a";
        let text=format!("{head}\n{}{}{}{}{}E1 cut",row(head,1,'S'),row(head,2,'S'),row(head,2,'D'),row(head,3,'F'),row(head,4,'B'));
        assert_eq!(states(&text,head).unwrap(),HashMap::from([(1,EntryState::Begun),(2,EntryState::Done),(3,EntryState::Failed),(4,EntryState::Unfinished)]));
        assert!(states(&text,"# translator-b driver-a").unwrap().is_empty());
        assert!(states(&text,"# translator-a driver-b").unwrap().is_empty());
    }
    #[test]
    fn compaction_keeps_the_last_real_transition_and_unknown_rows_grant_nothing() {
        let t=temp();let p=t.0.join("built-ahead.txt");let head="# head";
        let mut text=format!("{head}\n# native receipts only\n{}{}{}",row(head,1,'S'),row(head,2,'S'),row(head,2,'D'));
        text.push_str(&format!("E1 {} {:016x} U2 .\n",scope(head).unwrap(),3));
        text.push_str(&row(head,1,'X'));text.push_str("E1 cut\n");
        std::fs::write(&p,text).unwrap();compact(&p).unwrap();
        let text=read(&p).unwrap();
        assert!(text.contains("# native receipts only"));
        assert_eq!(states_ends(&text,head).unwrap(),HashMap::from([(1,(EntryState::Begun,0)),(2,(EntryState::Done,0)),(3,(EntryState::Unfinished,2))]));
    }
    #[test]
    fn an_unwritable_begin_is_an_error_before_the_caller_can_translate() {
        let t=temp();
        assert!(append(&t.0,&row("# head",1,'S'),true).is_err());
    }
    #[test]
    #[ignore="child of durable_begin_survives_process_death; no game or GPU"]
    fn process_dies_after_durable_begin() {
        let p=PathBuf::from(std::env::var_os("PRISM_ENTRY_CRASH_JOURNAL").expect("child journal"));
        let record=std::env::var("PRISM_ENTRY_CRASH_RECORD").unwrap_or_else(|_|row("# child scope",42,'S'));
        append(&p,&record,true).unwrap();
        std::process::exit(87);
    }
    #[test]
    fn durable_begin_survives_process_death() {
        let t=temp();let p=t.0.join("built-ahead.txt");let head="# child scope";
        std::fs::write(&p,format!("{head}\n")).unwrap();
        let status=std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--ignored","--exact","gpu::before_play::journal::tests::process_dies_after_durable_begin","--test-threads=1"])
            .env("PRISM_ENTRY_CRASH_JOURNAL",&p).status().unwrap();
        assert_eq!(status.code(),Some(87));
        assert_eq!(states(&read(&p).unwrap(),head).unwrap(),HashMap::from([(42,EntryState::Begun)]));
        append(&p,&row(head,42,'D'),true).unwrap();
        assert_eq!(states(&read(&p).unwrap(),head).unwrap(),HashMap::from([(42,EntryState::Done)]));
    }
    #[test]
    fn renewal_keeps_first_beginnings_durable_without_three_barriers_per_entry() {
        let t=temp();let p=t.0.join("built-ahead.txt");let head="# renewal scope";
        std::fs::write(&p,format!("{head}\n")).unwrap();
        let batch=SuccessBatch::new();BARRIERS.with(|n|n.set(0));
        for id in 0..3181 {
            let before=BARRIERS.with(|n|n.get());
            append(&p,&row(head,id,'S'),true).unwrap();
            assert_eq!(BARRIERS.with(|n|n.get()),before+1,"first Begin must be durable before work");
            // The count's bound alone: a slow drive must not reach the time bound here
            // (`successful_rows_flush_at_the_bound_and_at_the_end` has that one).
            SUCCESS.with(|s|if let Some(e)=s.borrow_mut().as_mut().unwrap().get_mut(&p) {e.1=std::time::Instant::now()});
            append_success(&p,"# verified native receipt .\n").unwrap();
            append_success(&p,&row(head,id,'D')).unwrap();
        }
        batch.finish().unwrap();
        assert_eq!(BARRIERS.with(|n|n.get()),3181+25);
        assert!(states(&read(&p).unwrap(),head).unwrap().values().all(|s|*s==EntryState::Done));
    }
    #[test]
    fn successful_rows_flush_at_the_bound_and_at_the_end() {
        let t=temp();let p=t.0.join("built-ahead.txt");let head="# batch scope";
        std::fs::write(&p,format!("{head}\n")).unwrap();
        let batch=SuccessBatch::new();
        for id in 0..255 {append_success(&p,&row(head,id,'D')).unwrap();}
        assert_eq!(SUCCESS.with(|s|s.borrow().as_ref().unwrap()[&p].0),255);
        append_success(&p,&row(head,255,'D')).unwrap();
        assert!(SUCCESS.with(|s|s.borrow().as_ref().unwrap().is_empty()));
        append_success(&p,&row(head,256,'D')).unwrap();
        // Exercise the time bound without making the test sleep.
        SUCCESS.with(|s|s.borrow_mut().as_mut().unwrap().get_mut(&p).unwrap().1=std::time::Instant::now()-std::time::Duration::from_secs(3));
        append_success(&p,&row(head,257,'D')).unwrap();
        assert!(SUCCESS.with(|s|s.borrow().as_ref().unwrap().is_empty()));
        append_success(&p,&row(head,258,'D')).unwrap();
        batch.finish().unwrap();
        assert!(SUCCESS.with(|s|s.borrow().is_none()));
        assert_eq!(states(&read(&p).unwrap(),head).unwrap().len(),259);
    }
    #[test]
    #[ignore="child of killing_a_batch_keeps_only_completed_rows; no game or GPU"]
    fn batch_kill_child() {
        let p=std::path::PathBuf::from(std::env::var_os("PRISM_BATCH_KILL_PATH").unwrap());
        let head="# kill scope";
        let _batch=SuccessBatch::new();
        append(&p,&row(head,1,'S'),true).unwrap();
        append_success(&p,&row(head,1,'D')).unwrap();
        append(&p,&row(head,2,'S'),true).unwrap();
        // A receipt alone is not a Done for entry 2; entry 3 never started.
        append_success(&p,"# receipt before interrupted work .\n").unwrap();
        std::fs::write(p.with_extension("ready"),b"ready").unwrap();
        loop {std::thread::park();}
    }
    #[test]
    fn killing_a_batch_keeps_only_completed_rows() {
        let t=temp();let p=t.0.join("built-ahead.txt");let head="# kill scope";
        std::fs::write(&p,format!("{head}\n")).unwrap();
        let mut child=std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--ignored","--exact","gpu::before_play::journal::tests::batch_kill_child","--test-threads=1"])
            .env("PRISM_BATCH_KILL_PATH",&p).spawn().unwrap();
        let end=std::time::Instant::now()+std::time::Duration::from_secs(10);
        while !p.with_extension("ready").exists() && std::time::Instant::now()<end {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let ready=p.with_extension("ready").exists();
        child.kill().unwrap();assert!(!child.wait().unwrap().success());assert!(ready,"child did not reach kill point");
        assert_eq!(states(&read(&p).unwrap(),head).unwrap(),HashMap::from([(1,EntryState::Done),(2,EntryState::Begun)]));
        // A cut completion cannot turn interrupted work into Done.
        let mut file=std::fs::OpenOptions::new().append(true).open(&p).unwrap();
        write!(file,"E1 {} 0000000000000002 D",scope(head).unwrap()).unwrap();drop(file);
        assert_eq!(states(&read(&p).unwrap(),head).unwrap()[&2],EntryState::Begun);
    }
    #[test]
    fn loader_attempts_keep_process_sessions_cancel_and_scope() {
        let t=temp();let p=t.0.join("built-ahead.txt");let head="# child scope";
        let s=scope(head).unwrap();
        let records=[
            format!("@begin {s} 000000000000002a 123 session-a .\n"),
            format!("@begin {s} 000000000000002a 456 session-b .\n"),
            format!("@cancel {s} 000000000000002a 123 session-a .\n"),
        ];
        std::fs::write(&p,format!("{head}\n{}",records.concat())).unwrap();
        compact(&p).unwrap();
        let rows=attempts(&read(&p).unwrap(),head).unwrap();
        assert_eq!(rows.len(),2);
        assert!(rows.iter().any(|r|r.starts_with("@cancel ")&&r.ends_with("123 session-a")));
        assert!(rows.iter().any(|r|r.starts_with("@begin ")&&r.ends_with("456 session-b")));
        assert!(attempts(&read(&p).unwrap(),"# other driver").unwrap().is_empty());
        assert!(!attempt_fields(&["bad-id","123","session-a"]));
        assert!(!attempt_fields(&["000000000000002a","bad-pid","session-a"]));
    }
    #[test]
    fn loader_begun_survives_a_real_child_exit_in_the_same_journal() {
        let t=temp();let p=t.0.join("built-ahead.txt");let head="# child scope";
        std::fs::write(&p,format!("{head}\n")).unwrap();
        let record=format!("@begin {} 000000000000002a 123 session-a .\n",scope(head).unwrap());
        let status=std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--ignored","--exact","gpu::before_play::journal::tests::process_dies_after_durable_begin","--test-threads=1"])
            .env("PRISM_ENTRY_CRASH_JOURNAL",&p).env("PRISM_ENTRY_CRASH_RECORD",record).status().unwrap();
        assert_eq!(status.code(),Some(87));
        assert_eq!(attempts(&read(&p).unwrap(),head).unwrap(),vec!["@begin 000000000000002a 123 session-a"]);
    }
}
