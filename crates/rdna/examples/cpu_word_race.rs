//! Page-word mask alternatives; zero-length and all valid intervals are checked.
use std::{
    hint::black_box,
    time::{Duration, Instant},
};
const QUERIES: usize = 1048576;
#[derive(Clone, Copy)]
struct Input {
    a: u64,
    e: u64,
    expected: u64,
}
type Variant = fn(&Input) -> u64;
#[inline(never)]
fn original(q: &Input) -> u64 {
    let first = ((q.a >> 12) as usize) & 63;
    let n = ((q.e - q.a) / 4096) as usize;
    if n >= 64 {
        u64::MAX
    } else {
        ((1u64 << n) - 1) << first
    }
}
#[inline(never)]
fn control(q: &Input) -> u64 {
    let first = ((q.a >> 12) as usize) & 63;
    let n = ((q.e - q.a) / 4096) as usize;
    if n >= 64 {
        u64::MAX
    } else {
        ((1u64 << n) - 1) << first
    }
}
#[inline(never)]
fn checked_right(q: &Input) -> u64 {
    let first = ((q.a >> 12) as usize) & 63;
    let n = ((q.e - q.a) / 4096) as usize;
    u64::MAX.checked_shr((64 - n) as u32).unwrap_or(0) << first
}
#[inline(never)]
fn wide(q: &Input) -> u64 {
    let first = ((q.a >> 12) as usize) & 63;
    let n = ((q.e - q.a) / 4096) as usize;
    (((1u128 << n) - 1) as u64) << first
}
#[inline(never)]
fn endpoints(q: &Input) -> u64 {
    let first = ((q.a >> 12) as usize) & 63;
    let n = ((q.e - q.a) / 4096) as usize;
    (u64::MAX << first) & u64::MAX.checked_shr((64 - first - n) as u32).unwrap_or(0)
}
#[inline(never)]
fn empty(q: &Input) -> u64 {
    black_box(q);
    0
}
fn random(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}
#[inline(never)]
fn measure(f: Variant, qs: &[Input], latency: bool) -> (f64, u64) {
    let f = black_box(f);
    let mut sum = 0u64;
    let mut next = 0usize;
    let mask = qs.len() - 1;
    let start = Instant::now();
    for k in 0..QUERIES {
        let index = if latency { next & mask } else { k & mask };
        let v = f(black_box(&qs[index]));
        sum = sum.wrapping_add(v);
        next = k.wrapping_add(v.count_ones() as usize);
    }
    black_box((sum, next));
    (start.elapsed().as_nanos() as f64 / QUERIES as f64, sum)
}
fn main() {
    let variants = [
        ("control", control as Variant),
        ("checked_right", checked_right as Variant),
        ("wide", wide as Variant),
        ("endpoints", endpoints as Variant),
    ];
    for first in 0..64u64 {
        for n in 0..=64 - first {
            let q = Input {
                a: first * 4096,
                e: (first + n) * 4096,
                expected: 0,
            };
            let mut expected = 0;
            for bit in first..first + n {
                expected |= 1u64 << bit;
            }
            assert_eq!(original(&q), expected);
            for (_, f) in variants {
                assert_eq!(f(&q), expected);
            }
        }
    }
    let mut seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
        | 1;
    eprintln!("input_seed={seed:016x}");
    println!("piece,working_set,mode,race,round,variant,raw_ns,empty_ns,net_ns,checksum");
    for count in [64, 2048] {
        let qs: Vec<_> = (0..count)
            .map(|k| {
                let first = if k % 2 == 0 {
                    0
                } else {
                    random(&mut seed) & 63
                };
                let n = if k % 2 == 0 {
                    64
                } else if k % 4 == 1 {
                    1
                } else {
                    random(&mut seed) % (65 - first)
                };
                let base = random(&mut seed) & 0xffff_ffff_fffc_0000;
                let mut q = Input {
                    a: base + first * 4096,
                    e: base + (first + n) * 4096,
                    expected: 0,
                };
                q.expected = original(&q);
                q
            })
            .collect();
        for latency in [true, false] {
            for (name, f) in variants {
                let until = Instant::now() + Duration::from_millis(200);
                while Instant::now() < until {
                    black_box(measure(black_box(original as Variant), &qs, latency));
                    black_box(measure(black_box(f), &qs, latency));
                }
                for round in 0..20 {
                    let (empty_ns, _) = measure(black_box(empty as Variant), &qs, latency);
                    let (a, sa) = measure(black_box(original as Variant), &qs, latency);
                    let (b, sb) = measure(black_box(f), &qs, latency);
                    assert_eq!(sa, sb);
                    for (variant, raw, sum) in [("original", a, sa), (name, b, sb)] {
                        println!("page_word_mask,{count},{},{name},{round},{variant},{raw:.6},{empty_ns:.6},{:.6},{sum}",if latency {"latency"} else {"throughput"},raw-empty_ns);
                    }
                }
            }
        }
    }
}
