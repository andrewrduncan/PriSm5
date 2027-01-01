//! Counter-only admission for an exact mapping-run memo. NEVER supplies an answer.
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

type Answer = Option<(u64, u64, usize)>;
const SLOTS: usize = 256;
#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    request: [u64; 3],
    generations: (u64, u64),
    // same_backing is still evaluated on EVERY call, before taking the original map guard.
    // Including its result also excludes a view change across that original lock boundary.
    clipped: (u64, u64),
}
impl Key {
    fn slot(self) -> usize {
        use std::hash::Hasher;
        let mut h = crate::gpu::fx::FxHasher::default();
        for word in self.request { h.write_u64(word); }
        let h = h.finish();
        (h ^ (h >> 32)) as usize & (SLOTS - 1)
    }
}
#[derive(Clone, Copy)]
struct Entry { key: Key, answer: Answer }
struct Memo { entries: [Option<Entry>; SLOTS] }
impl Memo {
    const fn new() -> Self { Self { entries: [None; SLOTS] } }
    fn get(&self, key: Key) -> Option<Answer> {
        self.entries[key.slot()].filter(|e| e.key == key).map(|e| e.answer)
    }
    fn put(&mut self, key: Key, answer: Answer) {
        self.entries[key.slot()] = Some(Entry { key, answer });
    }
}
thread_local! { static MEMO: RefCell<Memo> = const { RefCell::new(Memo::new()) }; }
// questions, would-hit, same request/new generation, different answer, clipped bounds changed,
// unstable backing snapshot. A hit includes a remembered None and compares all three values.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub(super) fn observe(addr: u64, asked: (u64, u64), clipped: (u64, u64), generations: (u64, u64), stable: bool, answer: Answer, mode: u64) {
    let key = Key { request: [addr, asked.0, asked.1], generations, clipped };
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    let mut hit = false;
    if stable {
        MEMO.with(|m| {
            let mut m = m.borrow_mut();
            if let Some(prior) = m.entries[key.slot()].filter(|e| e.key.request == key.request) {
                if prior.key.generations != key.generations {
                    COUNTS[2].fetch_add(1, Ordering::Relaxed);
                } else if prior.key.clipped != key.clipped {
                    COUNTS[4].fetch_add(1, Ordering::Relaxed);
                }
            }
            if let Some(previous) = m.get(key) {
                hit = true;
                COUNTS[1].fetch_add(1, Ordering::Relaxed);
                if previous != answer {
                    let old = COUNTS[3].fetch_add(1, Ordering::Relaxed);
                    if old < 8 { crate::warn!("map_run_memo census difference: {addr:#x}, {asked:x?}: {previous:x?} != {answer:x?}"); }
                }
            }
            m.put(key, answer);
        });
    } else {
        COUNTS[5].fetch_add(1, Ordering::Relaxed);
    }
    if mode >= 2 { record(key, stable, answer, hit); }
}

const TRACE_LIMIT: u64 = 200_000;
static TRACE_ROWS: AtomicU64 = AtomicU64::new(0);
static TRACE_ERRORS: AtomicU64 = AtomicU64::new(0);
fn record(key: Key, stable: bool, answer: Answer, hit: bool) {
    use std::io::Write;
    static FILE: std::sync::OnceLock<Option<parking_lot::Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    let file = FILE.get_or_init(|| {
        let dir = crate::run_dir()?;
        match std::fs::OpenOptions::new().write(true).create_new(true).open(dir.join("map-run-questions.jsonl")) {
            Ok(f) => Some(parking_lot::Mutex::new(f)),
            Err(e) => { TRACE_ERRORS.fetch_add(1, Ordering::Relaxed); crate::warn!("map_run_memo trace not opened: {e}"); None }
        }
    });
    let Some(file) = file else { return };
    let Ok(row) = TRACE_ROWS.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| (n < TRACE_LIMIT).then_some(n + 1)) else { return };
    let thread = std::thread::current();
    let value = serde_json::json!({"version":1,"row":row,"thread":format!("{:?}",thread.id()),"name":thread.name(),"request":key.request,"generations":key.generations,"clipped":key.clipped,"stable":stable,"answer":answer,"would_hit":hit});
    // The caller has already released its mapping guard. No file lock or I/O under MEM.
    let mut file = file.lock();
    if serde_json::to_writer(&mut *file, &value).is_err() || file.write_all(b"\n").is_err() {
        if TRACE_ERRORS.fetch_add(1, Ordering::Relaxed) == 0 { crate::warn!("map_run_memo trace write failed"); }
    }
}

pub(super) fn line() -> String {
    let c = COUNTS.each_ref().map(|v| v.load(Ordering::Relaxed));
    if c[0] == 0 { return String::new(); }
    format!("    mapping-run memo CENSUS ONLY (tune map_run_memo): {} questions, {} would-be hits ({:.2} %), {} same key/new generation, {} differences, {} clipped changes, {} unstable; {SLOTS} entries per thread; {} trace rows, {} trace errors; original walk ALWAYS returned\n", c[0], c[1], c[1] as f64 * 100.0 / c[0] as f64, c[2], c[3], c[4], c[5], TRACE_ROWS.load(Ordering::Relaxed), TRACE_ERRORS.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_run_memo_keys_keep_clipping_generations_and_negative_answers_distinct() {
        let base = Key { request: [0x1234, 0x1000, 0x5000], generations: (10, 20), clipped: (0x1000, 0x4000) };
        let mut m = Memo::new();
        m.put(base, None);
        assert_eq!(m.get(base), Some(None), "an unmapped answer is a real would-be hit");
        for changed in [
            Key { request: [0x1235, 0x1000, 0x5000], ..base },
            Key { request: [0x1234, 0x1100, 0x5000], ..base },
            Key { request: [0x1234, 0x1000, 0x6000], ..base },
            Key { generations: (11, 20), ..base },
            Key { generations: (10, 21), ..base },
            Key { clipped: (0x1000, 0x3000), ..base },
        ] { assert_eq!(m.get(changed), None); }
        m.put(base, Some((0x1000, 0x4000, 3)));
        assert_eq!(m.get(base), Some(Some((0x1000, 0x4000, 3))));
        let collision = (0..10_000).map(|i| Key { request: [0x9000 + i, 0x8000, 0xa000], ..base }).find(|k| k.slot() == base.slot()).unwrap();
        assert_eq!(m.get(collision), None);
        m.put(collision, Some((0x8000, 0xa000, 2)));
        assert_eq!(m.get(base), None);
        assert_eq!(m.get(collision), Some(Some((0x8000, 0xa000, 2))));
        let mut wrong_pieces = m.get(collision).unwrap().unwrap(); wrong_pieces.2 += 1;
        assert_ne!(m.get(collision), Some(Some(wrong_pieces)), "mapping count belongs to the answer");
    }

    #[test]
    fn map_run_memo_census_does_not_supply_answers_after_mapping_mutations() {
        use crate::mem::{MEM,Vma,VmaKind,bump_gen};
        const BASE:u64=0x7f2a_7000_0000;
        const PAGE:u64=0x1_0000;
        let old_mode=crate::gpu::tune::map_run_memo();
        struct Cleanup(u64);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                crate::gpu::tune::set("map_run_memo",self.0);
                let mut st=MEM.lock();
                for i in 0..32 {st.vmas.remove(&(BASE+i*PAGE));}
                bump_gen(BASE,BASE+32*PAGE);
            }
        }
        let _cleanup=Cleanup(old_mode);
        crate::gpu::tune::set("map_run_memo",1);
        let piece=|i|Vma {start:BASE+i*PAGE,size:PAGE,kind:VmaKind::Flexible,prot:3,phys:0,mtype:0,name:"map-run-census-test".into(),slots:0,off:0,born:0};
        {let mut st=MEM.lock();for i in 0..32 {assert!(st.vmas.insert(BASE+i*PAGE,piece(i)).is_none());}bump_gen(BASE,BASE+32*PAGE);}
        for broken in 0..4 {
            {let mut st=MEM.lock();st.vmas.remove(&(BASE+8*PAGE));match broken {
                0=>{},
                1=>{let mut v=piece(8);v.kind=VmaKind::Reserved;st.vmas.insert(v.start,v);},
                2=>{let mut v=piece(8);v.prot=0;st.vmas.insert(v.start,v);},
                _=>{let v=piece(8);st.vmas.insert(v.start,v);}
            }bump_gen(BASE+8*PAGE,BASE+9*PAGE);}
            for offset in [0,PAGE,8*PAGE,9*PAGE,31*PAGE,32*PAGE] {
                let addr=BASE+offset;
                let clip=crate::mem::same_backing(addr,BASE,BASE+32*PAGE);
                let want={let st=crate::mem::mapping_read();super::super::mapping_run_walk(&st,addr,clip.0,clip.1)};
                for _ in 0..3 {assert_eq!(super::super::mapping_run(addr,BASE,BASE+32*PAGE),want);}
            }
        }
    }
}
