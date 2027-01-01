//! Plan the difference once, before either preparation caller admits builds.
//! The store owns version/driver checks and its single completion record.
use std::collections::HashSet;
use std::hash::Hash;

pub(crate) struct Entry<K, S, V> {
    /// Identity covers the program code and all settings, never list position.
    pub key: K,
    pub shader: S,
    pub value: V,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Present {
    Ready,
    /// A failure remembered in the store's current translator/driver scope.
    Failed,
    Missing,
}

pub(crate) struct Difference<V> {
    pub missing: Vec<V>,
    pub ready: usize,
    pub failed: usize,
    pub duplicates: usize,
}

/// The player's own versions first, the list's added to them; equal complete entries occur once.
/// This does not remove a player's recipe or delete any finished build.
pub(crate) fn observed_first<K: Eq + Hash + Clone, S, V>(
    shared: Vec<Entry<K, S, V>>,
    observed: Vec<Entry<K, S, V>>,
) -> Vec<Entry<K, S, V>> {
    let mut seen = HashSet::new();
    observed.into_iter().chain(shared).filter(|e| seen.insert(e.key.clone())).collect()
}

/// `lookup` is a snapshot/index lookup, not a filesystem probe or a build. The
/// same pure planner serves the app and the in-game pause. Its missing length
/// is the displayed work count; zero means no pause or progress box.
pub(crate) fn difference<K: Eq + Hash, S, V>(
    wanted: Vec<Entry<K, S, V>>,
    mut lookup: impl FnMut(&K) -> Present,
) -> Difference<V> {
    let mut out = Difference { missing: Vec::new(), ready: 0, failed: 0, duplicates: 0 };
    let mut seen = HashSet::new();
    for e in wanted {
        if seen.contains(&e.key) {
            out.duplicates += 1;
            continue;
        }
        // Retrieve the complete identity rather than a position or a count.
        let present=lookup(&e.key);
        seen.insert(e.key);
        match present {
            Present::Ready => out.ready += 1,
            Present::Failed => out.failed += 1,
            Present::Missing => out.missing.push(e.value),
        }
    }
    out
}

/// One normalized build, with a current native key where it is known before
/// translation. Rectangle graphics retain their existing logical receipt.
pub(crate) struct Work<V> {pub id:u64,pub pipeline:Option<(char,u64)>,pub value:V}
pub(crate) fn compute_id(translation_key:u64)->u64 {
    crate::gpu::shaders::hash_words(&[0x63524543,translation_key as u32,(translation_key>>32)as u32])
}
pub(crate) fn missing<V>(wanted:Vec<Work<V>>)->Vec<V> { plan(wanted).missing }
fn states<V>(wanted:&[Work<V>])->std::collections::HashMap<u64,Present> {
    if wanted.is_empty(){return std::collections::HashMap::new();}
    let ids:Vec<_>=wanted.iter().map(|w|w.id).collect();
    let native=crate::gpu::before_play::pipeline_snapshot();
    let logical=crate::gpu::before_play::present_many_in(&ids,native.as_ref());
    let check_keys:Vec<_>=wanted.iter().filter_map(|w|w.pipeline).collect();
    let fallback=if native.is_none(){Some(crate::gpu::before_play::prepared_in(&check_keys,None))}else{None};
    let mut next_fallback=0;
    let mut ready=std::collections::HashMap::new();
    for (i,w) in wanted.iter().enumerate() {
        let native_ready=if let Some((kind,key))=w.pipeline {
            if let Some(index)=native.as_ref() {
                if kind=='c' {crate::gpu::before_play::compute_store_keys(key).iter().any(|&k|index.contains(&('c',k)))}else{index.contains(&(kind,key))}
            }else{
                let found=fallback.as_ref().and_then(|a|a.get(next_fallback)).copied().unwrap_or(false);next_fallback+=1;found
            }
        }else{false};
        let state=if native_ready||logical.get(i).copied().unwrap_or(false){Present::Ready}
            else if !super::guard::runtime_allows(w.id){Present::Failed}else{Present::Missing};
        ready.insert(w.id,state);
    }
    ready
}
pub(crate) fn plan<V>(wanted:Vec<Work<V>>)->Difference<V> {
    if wanted.is_empty(){return finish(wanted,std::collections::HashMap::new());}
    let start=std::time::Instant::now();let cpu=crate::gpu::buildtrace::cpu_ns();
    let ready=states(&wanted);
    let plan=finish(wanted,ready);
    log_difference(&plan,start,cpu);
    plan
}
fn finish<V>(wanted:Vec<Work<V>>,ready:std::collections::HashMap<u64,Present>)->Difference<V> {
    let entries=wanted.into_iter().map(|w|Entry{key:w.id,shader:(),value:w.value}).collect();
    difference(entries,|id|ready.get(id).copied().unwrap_or(Present::Missing))
}
fn log_difference<V>(plan:&Difference<V>,start:std::time::Instant,cpu:Option<u64>) {
    let cpu=cpu.zip(crate::gpu::buildtrace::cpu_ns()).map(|(a,b)|b.saturating_sub(a).to_string()).unwrap_or_else(||"unknown".into());
    crate::info!("shader reconcile: {} missing, {} present, {} quarantined, {} duplicate entries; comparison {:.3} ms; cpu_ns={cpu}",plan.missing.len(),plan.ready,plan.failed,plan.duplicates,start.elapsed().as_secs_f64()*1000.0);
}
/// In-game inventory can run before the pause or outlive Continue. Only the
/// standalone preparer owns the whole machine; live checks use few low-priority threads.
fn revalidation_workers(cpus:usize,free:Option<u64>,pending:usize,standalone:bool)->usize {
    let budget=free.map_or(1,|bytes|(bytes.saturating_sub(4<<30)/(1536<<20)) as usize);
    // A serial binary check is cheaper than falling back to rebuilding every
    // pipeline on a small machine. Live work may instead wait for the pause.
    let budget=if standalone{budget.max(1)}else{budget};
    cpus.min(if standalone{64}else{2}).min(budget).min(pending)
}

fn check_parallel<V:Sync>(pending:&[&Work<V>],workers:usize,standalone:bool,check:impl Fn(&Work<V>)->bool+Sync)->Vec<u64> {
    let next=std::sync::atomic::AtomicUsize::new(0);
    let done=parking_lot::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for n in 0..workers {
            let name=format!("gpu-revalidate-{n}");
            if let Err(e)=std::thread::Builder::new().name(name.clone()).stack_size(8<<20).spawn_scoped(scope,|| {
                if !standalone && !crate::gpu::buildfirst::low_priority(){
                    crate::warn!("shader revalidation: low priority unavailable; left for preparation");return;
                }
                let batch=crate::gpu::before_play::SuccessBatch::new();
                let mut adopted=Vec::new();
                loop {
                    let i=next.fetch_add(1,std::sync::atomic::Ordering::Relaxed);
                    let Some(w)=pending.get(i) else{break};
                    if check(w){adopted.push(w.id);}
                }
                match batch.finish() {
                    Ok(())=>done.lock().extend(adopted),
                    Err(e)=>crate::warn!("shader revalidation: journal sync failed ({e}); left for preparation"),
                }
            }) {crate::warn!("shader revalidation: no worker ({e}); left for preparation");}
        }
    });
    done.into_inner()
}

/// `plan_checked`, or with `direct` by the stores' records alone: a held title's builders look for
/// each finished pipeline themselves, with the same contract, and must not wait for a check of the
/// whole set (`tune pause_direct`). Such a plan counts pipelines as missing that are then only adopted.
pub(crate) fn plan_for<V:Sync>(direct:bool,wanted:Vec<Work<V>>,check:impl Fn(&Work<V>)->bool+Sync)->Difference<V> {
    if direct {plan(wanted)} else {plan_checked(wanted,check)}
}

/// Current code/settings are supplied by the caller; no old receipt or filename can
/// replace checking their actual native creation contract.
pub(crate) fn plan_checked<V:Sync>(wanted:Vec<Work<V>>,check:impl Fn(&Work<V>)->bool+Sync)->Difference<V> {
    if wanted.is_empty(){return finish(wanted,std::collections::HashMap::new());}
    let start=std::time::Instant::now();let cpu=crate::gpu::buildtrace::cpu_ns();
    let mut ready=states(&wanted);
    #[cfg(gpu_vulkan)]
    if crate::gpu::pcache::binary_candidates() && std::env::var("DS_TRANSLATION_REUSE").as_deref()!=Ok("0") {
        let mut seen=HashSet::new();
        let pending:Vec<_>=wanted.iter().filter(|w|ready.get(&w.id)==Some(&Present::Missing)&&seen.insert(w.id)).collect();
        let cpus=std::thread::available_parallelism().map_or(1,|n|n.get());
        let memory=crate::gpu::compile::available_memory();
        let standalone=crate::gpu::compile::is_preparing_only();
        let workers=revalidation_workers(cpus,memory,pending.len(),standalone);
        let began=std::time::Instant::now();
        let done=check_parallel(&pending,workers,standalone,|w| {
            // A crash retains its begun note. A returned cache miss is a
            // completed check, not a bad shader.
            super::guard::run_runtime(w.id,||check(w),|_|true).unwrap_or(false)
        });
        crate::info!("shader revalidation: {} current contracts requested on {workers} workers, {} finished pipelines adopted, {:.3}s; source compilation forbidden",pending.len(),done.len(),began.elapsed().as_secs_f64());
        for id in done {ready.insert(id,Present::Ready);}
    }
    #[cfg(not(gpu_vulkan))]
    let _=check;
    let plan=finish(wanted,ready);
    log_difference(&plan,start,cpu);
    plan
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsconfig::shader_recipes::Fingerprint;
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    struct Id { code: Fingerprint, settings: Fingerprint }
    fn id(code:u32,settings:u32)->Id {
        Id { code: Fingerprint::of_words(&[code]).unwrap(), settings: Fingerprint::of_words(&[settings]).unwrap() }
    }
    fn entry(code:u32,settings:u32)->Entry<Id,Fingerprint,Id> {
        let key=id(code,settings);
        Entry { key,shader:key.code,value:key }
    }
    fn wanted()->Vec<Entry<Id,Fingerprint,Id>> {
        (0..3800).map(|n|entry(n,0))
            .chain((3800..4000).map(|n|entry(n,1)))
            .chain((4000..5200).map(|n|entry(n,0))).collect()
    }
    #[test]
    fn a_live_inventory_never_gets_the_standalone_thread_budget() {
        assert_eq!(revalidation_workers(64,Some(128<<30),100,true),64);
        assert_eq!(revalidation_workers(64,Some(128<<30),100,false),2);
        assert_eq!(revalidation_workers(64,Some(5<<30),100,false),0);
        assert_eq!(revalidation_workers(64,Some(8<<30),1,true),1);
        assert_eq!(revalidation_workers(64,Some(128<<30),0,false),0);
    }
    #[test]
    fn standalone_preparation_keeps_one_worker_at_four_and_five_gib() {
        for free in [4<<30,5<<30] {
            assert_eq!(revalidation_workers(64,Some(free),3181,true),1);
            assert_eq!(revalidation_workers(64,Some(free),3181,false),0);
            assert_eq!(revalidation_workers(64,Some(free),0,true),0);
        }
    }
    #[cfg(target_os="linux")]
    #[test]
    fn live_checks_are_actually_low_priority_and_bounded() {
        use std::sync::atomic::{AtomicUsize,Ordering};
        let jobs:Vec<_>=(0..64).map(|id|Work{id,pipeline:None,value:()}).collect();
        let pending:Vec<_>=jobs.iter().collect();
        let (active,peak)=(AtomicUsize::new(0),AtomicUsize::new(0));
        let done=check_parallel(&pending,revalidation_workers(64,Some(128<<30),64,false),false,|_| {
            assert!(unsafe{libc::getpriority(libc::PRIO_PROCESS,0)}>=10);
            let now=active.fetch_add(1,Ordering::SeqCst)+1;peak.fetch_max(now,Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(1));
            active.fetch_sub(1,Ordering::SeqCst);true
        });
        assert_eq!(done.len(),64);assert_eq!(peak.load(Ordering::SeqCst),2);
    }

    #[test]
    fn one_reconcile_uses_one_presence_snapshot() {
        let before = crate::gpu::before_play::SNAPSHOT_CALLS.with(|c| c.get());
        let result = plan(vec![Work { id: 0x7c73_7d05_9a01, pipeline: None, value: 17 }]);
        assert_eq!(result.missing, [17]);
        assert_eq!(crate::gpu::before_play::SNAPSHOT_CALLS.with(|c| c.get()) - before, 1,
            "logical receipts and direct keys must share one comparison snapshot");
    }

    #[test]
    fn a_held_titles_plan_checks_nothing_and_keeps_every_missing_build_once() {
        let ids=[0x7c73_7d05_9b01u64,0x7c73_7d05_9b02,0x7c73_7d05_9b01];
        let work=||ids.iter().enumerate().map(|(value,&id)|Work{id,pipeline:None,value}).collect::<Vec<_>>();
        let checks=std::sync::atomic::AtomicUsize::new(0);
        let check=|_:&Work<usize>|{checks.fetch_add(1,std::sync::atomic::Ordering::Relaxed);true};
        let direct=plan_for(true,work(),check);
        assert_eq!(checks.load(std::sync::atomic::Ordering::Relaxed),0);
        assert_eq!((direct.missing,direct.duplicates),(vec![0,1],1));
        // (No device here, so no binaries to look at: the checked plan names the same builds.)
        assert_eq!(plan_for(false,work(),check).missing,vec![0,1]);
    }

    #[test]
    fn changed_list_builds_exactly_the_difference_from_the_existing_index() {
        let mut index:HashSet<Id>=(0..4000).map(|n|id(n,0)).collect();
        let plan=difference(wanted(),|k|if index.contains(k){Present::Ready}else{Present::Missing});
        assert_eq!((plan.ready,plan.missing.len()),(3800,1400));
        assert_eq!(index.len(),4000,"the 200 old-only builds are retained");
        let owned:Vec<_>=plan.missing.iter().take(300).map(|&k|Entry{key:k,shader:k.code,value:k}).collect();
        index.extend(owned.iter().map(|e|e.key));
        let merged=observed_first(wanted(),owned);
        let plan=difference(merged,|k|if index.contains(k){Present::Ready}else{Present::Missing});
        assert_eq!((plan.ready,plan.missing.len()),(4100,1100));
    }
    #[test]
    fn interruption_resumes_each_finished_entry_without_a_second_record() {
        let mut index:HashSet<Id>=(0..4000).map(|n|id(n,0)).collect();
        let first=difference(wanted(),|k|if index.contains(k){Present::Ready}else{Present::Missing});
        index.extend(first.missing.into_iter().take(600));
        let resumed=difference(wanted(),|k|if index.contains(k){Present::Ready}else{Present::Missing});
        assert_eq!(resumed.missing.len(),800);
        index.extend(resumed.missing);
        assert!(difference(wanted(),|k|if index.contains(k){Present::Ready}else{Present::Missing}).missing.is_empty());
    }
    #[test]
    fn a_lists_versions_are_added_to_the_players_own_which_come_first() {
        let shared=vec![entry(1,0),entry(1,2),entry(2,0)];
        let own=vec![entry(1,2),entry(1,2)];
        let merged=observed_first(shared,own);
        assert_eq!(merged.iter().map(|e|e.key).collect::<Vec<_>>(),[id(1,2),id(1,0),id(2,0)]);
    }
    #[test]
    fn same_twenty_thousand_entries_are_index_only_and_under_one_second() {
        let entries:Vec<_>=(0..20000).map(|n|entry(n,0)).collect();
        let index:HashSet<Id>=entries.iter().map(|e|e.key).collect();
        let mut lookups=0;
        let start=std::time::Instant::now();
        let plan=difference(entries,|k|{lookups+=1;if index.contains(k){Present::Ready}else{Present::Missing}});
        let elapsed=start.elapsed();
        assert_eq!(lookups,20000);
        assert_eq!((plan.missing.len(),plan.ready),(0,20000));
        assert!(elapsed<std::time::Duration::from_secs(1),"{elapsed:?}");
        eprintln!("reconcile: 20000 entries, zero builds, zero per-entry file opens, {elapsed:?}");
    }
    #[test]
    fn failure_scope_is_supplied_by_the_store_and_duplicates_are_once() {
        let plan=difference(vec![entry(1,0),entry(1,0),entry(2,0)],|k|if *k==id(1,0){Present::Failed}else{Present::Missing});
        assert_eq!((plan.failed,plan.missing.len(),plan.duplicates),(1,1,1));
    }
}
