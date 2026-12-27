//! Isolated map lookup race for the thread-local translation cache's (u64, u64) keys and Arc values.
use std::{collections::HashMap, hash::BuildHasher, hint::black_box, sync::Arc, time::{Duration, Instant}};

type Key = (u64, u64);

fn key(i: u64) -> Key { (0x8000_0000_0000 | i << 8, i.wrapping_mul(0x9e37_79b9_7f4a_7c15)) }

#[inline(never)]
fn lookup<S: BuildHasher>(map: &HashMap<Key, Arc<u64>, S>, queries: &[Key], count: usize) -> (Duration, u64) {
    let mut sum = 0u64;
    let start = Instant::now();
    for query in queries.iter().cycle().take(count) {
        let value = map.get(black_box(query)).cloned();
        sum = sum.wrapping_add(value.as_deref().copied().unwrap_or(0));
        black_box(value);
    }
    (start.elapsed(), black_box(sum))
}

#[inline(never)]
fn empty(queries: &[Key], count: usize) -> Duration {
    let start = Instant::now();
    for query in queries.iter().cycle().take(count) { black_box(query); }
    start.elapsed()
}

fn ticks() -> (u64, u64) {
    let s = std::fs::read_to_string("/proc/stat").expect("CPU accounting");
    let values: Vec<u64> = s.lines().next().unwrap().split_whitespace().skip(1).take(8).map(|x| x.parse().unwrap()).collect();
    (values.iter().sum(), values[3] + values[4])
}

#[cfg(target_os = "linux")]
fn pin() -> usize {
    unsafe extern "C" { fn sched_setaffinity(pid: i32, size: usize, mask: *const u8) -> i32; }
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    let list = s.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:")).unwrap().trim();
    let cpu: usize = list.split([',', '-']).next().unwrap().parse().unwrap();
    let mut mask = vec![0u8; 1024];
    mask[cpu / 8] |= 1 << (cpu % 8);
    assert_eq!(unsafe { sched_setaffinity(0, mask.len(), mask.as_ptr()) }, 0, "pin only this benchmark thread");
    cpu
}

fn mhz(cpu: usize) -> Option<u64> {
    std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")).ok()?.trim().parse::<u64>().ok().map(|khz| khz / 1000)
}

fn main() {
    #[cfg(target_os = "linux")]
    let cpu = pin();
    #[cfg(not(target_os = "linux"))]
    let cpu = 0;
    let before = ticks();
    std::thread::sleep(Duration::from_millis(250));
    let after = ticks();
    let idle = (after.1 - before.1) as f64 / (after.0 - before.0).max(1) as f64;
    println!("cpu={cpu} idle_before={:.2}%", idle * 100.0);
    if idle < 0.95 { eprintln!("refused: machine is not quiet"); std::process::exit(75); }
    if let Ok(cards) = std::fs::read_dir("/sys/class/drm") {
        for card in cards.flatten() {
            if let Ok(text) = std::fs::read_to_string(card.path().join("device/gpu_busy_percent")) {
                if text.trim().parse::<u64>().is_ok_and(|v| v != 0) {
                    eprintln!("refused: GPU is busy"); std::process::exit(75);
                }
            }
        }
    }
    const COUNT: usize = 250_000;
    println!("entries,pair,order,std_net_ns,fx_net_ns,std_raw_ns,fx_raw_ns,empty_ns,mhz_before,mhz_after");
    for size in [256, 2048, 8192] {
        let mut ordinary = HashMap::new();
        let mut fast = prism_util::fx::Map::default();
        for i in 0..size as u64 {
            let value = Arc::new(i.wrapping_mul(37) + 1);
            ordinary.insert(key(i), value.clone()); fast.insert(key(i), value);
        }
        // Exercise misses and replacement of existing keys, not only all-hit probes.
        for i in (0..size as u64).step_by(7) {
            let value = Arc::new(i.wrapping_mul(19) + 3);
            ordinary.insert(key(i), value.clone()); fast.insert(key(i), value);
        }
        let queries: Vec<_> = (0..16384).map(|i| {
            let mut k = key((i * 31337 % size) as u64);
            if i % 11 == 0 { k.0 ^= 1 << 47; } k
        }).collect();
        for q in &queries { assert_eq!(ordinary.get(q), fast.get(q)); }
        assert_eq!(lookup(&ordinary, &queries, COUNT).1, lookup(&fast, &queries, COUNT).1);
        for pair in 0..10 {
            let frequency = mhz(cpu);
            let baseline = empty(&queries, COUNT).as_nanos() as f64 / COUNT as f64;
            let (old, new) = if pair % 2 == 0 {
                (lookup(&ordinary, &queries, COUNT), lookup(&fast, &queries, COUNT))
            } else {
                let new = lookup(&fast, &queries, COUNT); (lookup(&ordinary, &queries, COUNT), new)
            };
            assert_eq!(old.1, new.1);
            let old = old.0.as_nanos() as f64 / COUNT as f64;
            let new = new.0.as_nanos() as f64 / COUNT as f64;
            println!("{size},{pair},{},{:.3},{:.3},{old:.3},{new:.3},{baseline:.3},{frequency:?},{:?}", if pair % 2 == 0 { "AB" } else { "BA" }, old - baseline, new - baseline, mhz(cpu));
        }
    }
}
