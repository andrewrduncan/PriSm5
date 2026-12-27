//! Isolated CPU races for pieces of placement-cache lookup. No runtime behavior changes here.
use std::{hint::black_box, time::Instant};
const SIZE: usize = 32;
const QUERIES: usize = 262144;
#[derive(Clone)]
struct Input {
    keys: [(u64, u64); SIZE],
    head: usize,
    lo: u64,
    hi: u64,
    expected: usize,
}
type Variant = fn(&Input) -> usize;

// Baseline index order from gpu::fe2::range_fine; only the covering-key scan is isolated.
#[inline(never)]
fn modulo(q: &Input) -> usize {
    for j in 0..SIZE {
        let i = (q.head + j) % SIZE;
        let (lo, hi) = q.keys[i];
        if lo <= q.lo && q.hi <= hi {
            return i;
        }
    }
    SIZE
}
#[inline(never)]
fn two_ranges(q: &Input) -> usize {
    for i in (q.head..SIZE).chain(0..q.head) {
        let (lo, hi) = q.keys[i];
        if lo <= q.lo && q.hi <= hi {
            return i;
        }
    }
    SIZE
}
#[inline(never)]
fn bool_and(q: &Input) -> usize {
    for j in 0..SIZE {
        let i = (q.head + j) % SIZE;
        let (lo, hi) = q.keys[i];
        if (lo <= q.lo) & (q.hi <= hi) {
            return i;
        }
    }
    SIZE
}
#[inline(never)]
fn mask_rotate(q: &Input) -> usize {
    let mut covered = 0u32;
    for (i, &(lo, hi)) in q.keys.iter().enumerate() {
        covered |= (((lo <= q.lo) & (q.hi <= hi)) as u32) << i;
    }
    let first = covered.rotate_right(q.head as u32).trailing_zeros() as usize;
    if first == SIZE {
        SIZE
    } else {
        (q.head + first) % SIZE
    }
}
#[inline(never)]
fn empty(q: &Input) -> usize {
    black_box(q);
    0
}
fn random(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}
fn inputs(count: usize) -> Vec<Input> {
    let mut state = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
        | 1;
    eprintln!("input_seed={state:016x}");
    (0..count)
        .map(|k| {
            let mut q = Input {
                keys: [(0, 0); SIZE],
                head: random(&mut state) as usize % SIZE,
                lo: random(&mut state) & 0xfffff000,
                hi: 0,
                expected: SIZE,
            };
            q.hi = q.lo + 4096;
            for key in &mut q.keys {
                let a = random(&mut state) & 0xfffff000;
                *key = (a, a + 4096);
            }
            // Half misses; hits at varied distances, including the wrap boundary.
            if k % 2 != 0 {
                let i = random(&mut state) as usize % SIZE;
                q.keys[i] = (q.lo, q.hi);
            }
            q.expected = modulo(&q);
            assert_eq!(two_ranges(&q), q.expected);
            assert_eq!(bool_and(&q), q.expected);
            assert_eq!(mask_rotate(&q), q.expected);
            q
        })
        .collect()
}
#[inline(never)]
fn measure(f: Variant, qs: &[Input], latency: bool) -> (f64, usize) {
    let f = black_box(f);
    let mut sum = 0usize;
    let mut next = 0usize;
    let mask = qs.len() - 1;
    let start = Instant::now();
    for k in 0..QUERIES {
        let index = if latency { next & mask } else { k & mask };
        let value = f(black_box(&qs[index]));
        sum = sum.wrapping_add(value);
        next = k.wrapping_add(value);
    }
    black_box((sum, next));
    (start.elapsed().as_nanos() as f64 / QUERIES as f64, sum)
}
fn main() {
    // Every ring head, first-hit distance, and miss, including multiple covering entries.
    for head in 0..SIZE {
        for hit in 0..=SIZE {
            let mut q = Input {
                keys: [(0, 0); SIZE],
                head,
                lo: 4096,
                hi: 8192,
                expected: SIZE,
            };
            if hit < SIZE {
                q.keys[(head + hit) % SIZE] = (4096, 8192);
                if hit + 1 < SIZE {
                    q.keys[(head + hit + 1) % SIZE] = (0, 16384);
                }
            }
            for f in [two_ranges, bool_and, mask_rotate] {
                assert_eq!(modulo(&q), f(&q));
            }
        }
    }
    println!("piece,working_set,mode,race,round,variant,raw_ns,empty_ns,net_ns,checksum");
    for count in [16, 64, 2048] {
        let qs = black_box(inputs(count));
        for latency in [true, false] {
            for (candidate, f) in [
                ("two_ranges", two_ranges as Variant),
                ("bool_and", bool_and as Variant),
                ("mask_rotate", mask_rotate as Variant),
            ] {
                for _ in 0..3 {
                    black_box(measure(black_box(modulo as Variant), &qs, latency));
                    black_box(measure(black_box(f), &qs, latency));
                }
                for round in 0..20 {
                    let (empty_ns, _) = measure(black_box(empty as Variant), &qs, latency);
                    let (a, sum_a) = measure(black_box(modulo as Variant), &qs, latency);
                    let (b, sum_b) = measure(black_box(f), &qs, latency);
                    assert_eq!(sum_a, sum_b);
                    for (name, ns, sum) in [("A_modulo", a, sum_a), (candidate, b, sum_b)] {
                        println!(
                            "covering_range_scan,{count},{},{candidate},{round},{name},{ns:.5},{empty_ns:.5},{:.5},{sum}",
                            if latency { "latency" } else { "throughput" },
                            ns - empty_ns
                        );
                    }
                }
            }
        }
    }
}
