//! CPU-only race of the production plan memo; no guest or graphics device.
#[path = "support/plan_cache_original.rs"]
mod original;
#[path = "../src/gpu/shaders_lean_table.rs"]
mod table;
use std::{
    hint::black_box,
    rc::Rc,
    sync::{Arc, Barrier},
    time::Instant,
};

#[derive(Clone, Copy)]
struct Variant {
    name: &'static str,
    slots: usize,
    ways: usize,
    grow: bool,
}
const VARIANTS: [Variant; 7] = [
    Variant {
        name: "baseline",
        slots: 1024,
        ways: 4,
        grow: false,
    },
    Variant {
        name: "fixed4096",
        slots: 4096,
        ways: 4,
        grow: false,
    },
    Variant {
        name: "growing",
        slots: 1024,
        ways: 4,
        grow: true,
    },
    Variant {
        name: "eightways",
        slots: 1024,
        ways: 8,
        grow: false,
    },
    Variant {
        name: "mixed",
        slots: 1024,
        ways: 4,
        grow: false,
    },
    Variant {
        name: "growing_mixed",
        slots: 1024,
        ways: 4,
        grow: true,
    },
    Variant {
        name: "original",
        slots: 1024,
        ways: 4,
        grow: false,
    },
];
trait Memo {
    fn get(&mut self, key: u64, ways: usize) -> Option<Rc<u64>>;
    fn put(&mut self, key: u64, ways: usize, value: Rc<u64>, repeat: bool) -> Option<u64>;
    fn bytes(&self) -> usize;
}
impl<const MIX: bool> Memo for table::Table<Rc<u64>, MIX> {
    #[inline]
    fn get(&mut self, key: u64, ways: usize) -> Option<Rc<u64>> {
        self.get(key, ways, |_| true)
    }
    #[inline]
    fn put(&mut self, key: u64, ways: usize, value: Rc<u64>, repeat: bool) -> Option<u64> {
        self.put(key, ways, value, repeat)
    }
    fn bytes(&self) -> usize {
        self.v.capacity() * std::mem::size_of::<Option<(u64, Rc<u64>)>>() + self.v.len() * 4
    }
}
impl Memo for original::Table<Rc<u64>> {
    #[inline]
    fn get(&mut self, key: u64, ways: usize) -> Option<Rc<u64>> {
        self.get(key, ways, |_| true)
    }
    #[inline]
    fn put(&mut self, key: u64, ways: usize, value: Rc<u64>, _: bool) -> Option<u64> {
        self.put(key, ways, value)
    }
    fn bytes(&self) -> usize {
        self.v.capacity() * std::mem::size_of::<Option<(u64, Rc<u64>)>>() + self.v.len() * 4
    }
}
fn run<T: Memo>(
    mut t: T,
    keys: &[u64],
    variant: Variant,
    barrier: &Barrier,
) -> (f64, usize, usize, usize, usize) {
    let mut dropped = std::collections::HashSet::new();
    let mut misses = 0;
    let mut evictions = 0;
    for pass in 0..24 {
        for &key in keys {
            if t.get(key, variant.ways).is_none() {
                if pass == 23 {
                    misses += 1;
                }
                if let Some(gone) = t.put(
                    key,
                    variant.ways,
                    Rc::new(key),
                    variant.grow && dropped.contains(&key),
                ) {
                    dropped.insert(gone);
                    if pass == 23 {
                        evictions += 1;
                    }
                }
            }
        }
    }
    let resident: Vec<_> = keys
        .iter()
        .copied()
        .filter(|&k| t.get(k, variant.ways).is_some())
        .collect();
    assert!(!resident.is_empty());
    // Materialize the query sequence outside timing. Every timed request is a hit.
    let queries: Vec<_> = (0..200_000usize)
        .map(|i| resident[i.wrapping_mul(7919) % resident.len()])
        .collect();
    for &k in &queries[..10_000] {
        black_box(t.get(black_box(k), variant.ways));
    }
    barrier.wait();
    let start = Instant::now();
    let mut sum = 0u64;
    for &k in &queries {
        sum = sum.wrapping_add(*black_box(t.get(black_box(k), variant.ways)).expect("resident"));
    }
    let ns = start.elapsed().as_secs_f64() * 1e9 / queries.len() as f64;
    black_box(sum);
    let bytes = t.bytes();
    (ns, resident.len(), misses, evictions, bytes)
}
fn main() {
    let mut keys: Vec<_> =
        std::fs::read_to_string(std::env::args().nth(1).expect("saved keys path"))
            .unwrap()
            .lines()
            .map(|s| u64::from_str_radix(s, 16).unwrap())
            .collect();
    // Reproducible shuffle so a sorted hash file does not imply a temporal trace.
    let mut seed = 0x68ab_195d_482f_6013u64;
    for i in (1..keys.len()).rev() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        keys.swap(i, seed as usize % (i + 1));
    }
    assert!(keys.len() >= 5000);
    println!("threads,live,pair,variant,worker,hit_ns,resident,last_pass_misses,last_pass_evictions,metadata_bytes");
    for threads in [1, 8] {
        for live in [300, 1000, 2200, 5000] {
            for pair in 0..20 {
                let order: Vec<_> = if pair % 2 == 0 {
                    (0..VARIANTS.len()).collect()
                } else {
                    (0..VARIANTS.len()).rev().collect()
                };
                for vi in order {
                    let v = VARIANTS[vi];
                    let barrier = Arc::new(Barrier::new(threads));
                    let keys = &keys[..live];
                    let rows = std::thread::scope(|s| {
                        let hs: Vec<_> = (0..threads)
                            .map(|_| {
                                let barrier = barrier.clone();
                                s.spawn(move || {
                                    if vi == 6 {
                                        run(original::Table::new(), keys, v, &barrier)
                                    } else if vi >= 4 {
                                        run(
                                            table::Table::<_, true>::with_slots(v.slots),
                                            keys,
                                            v,
                                            &barrier,
                                        )
                                    } else {
                                        run(
                                            table::Table::<_, false>::with_slots(v.slots),
                                            keys,
                                            v,
                                            &barrier,
                                        )
                                    }
                                })
                            })
                            .collect();
                        hs.into_iter()
                            .map(|h| h.join().unwrap())
                            .collect::<Vec<_>>()
                    });
                    for (worker, (ns, resident, misses, evictions, bytes)) in
                        rows.into_iter().enumerate()
                    {
                        println!("{threads},{live},{pair},{},{worker},{ns:.5},{resident},{misses},{evictions},{bytes}",v.name);
                    }
                }
            }
        }
    }
}
