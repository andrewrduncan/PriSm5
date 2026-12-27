//! The placement page-word loop: relaxed mark loads, range masks, and population counts.
use std::{
    hint::black_box,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};
const QUERIES: usize = 32768;
const WORDS: usize = 128;
struct Input {
    lo: u64,
    hi: u64,
    bits: [AtomicU64; WORDS],
    expected: u64,
    words: u64,
}
type Variant = fn(&Input) -> u64;
#[inline(always)]
fn old_mask(a: u64, e: u64) -> u64 {
    let first = ((a >> 12) as usize) & 63;
    let n = ((e - a) / 4096) as usize;
    if n >= 64 {
        u64::MAX
    } else {
        ((1u64 << n) - 1) << first
    }
}
#[inline(always)]
fn wide_mask(a: u64, e: u64) -> u64 {
    let first = ((a >> 12) as usize) & 63;
    let n = ((e - a) / 4096) as usize;
    (((1u128 << n) - 1) as u64) << first
}
macro_rules! walk {
    ($name:ident,$mask:ident) => {
        #[inline(never)]
        fn $name(q: &Input) -> u64 {
            let mut n = 0u64;
            let mut a = q.lo;
            while a < q.hi {
                let e = ((a & !(64 * 4096 - 1)) + 64 * 4096).min(q.hi);
                let word = ((a >> 18) as usize) & (WORDS - 1);
                n += (q.bits[word].load(Ordering::Relaxed) & $mask(a, e)).count_ones() as u64;
                a = e;
            }
            n
        }
    };
}
walk!(original, old_mask);
walk!(control, old_mask);
walk!(wide, wide_mask);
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
fn measure(f: Variant, qs: &[Input], dependent: bool) -> (f64, u64, u64) {
    let f = black_box(f);
    let mut sum = 0u64;
    let mut words = 0u64;
    let mut next = 0usize;
    let start = Instant::now();
    for k in 0..QUERIES {
        let index = if dependent {
            next & (qs.len() - 1)
        } else {
            k & (qs.len() - 1)
        };
        let q = black_box(&qs[index]);
        let value = f(q);
        sum = sum.wrapping_add(value);
        words += q.words;
        next = k.wrapping_add(value as usize);
    }
    black_box((sum, words, next));
    (
        start.elapsed().as_nanos() as f64 / QUERIES as f64,
        sum,
        words,
    )
}
fn main() {
    let mut state = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
        | 1;
    eprintln!("seed={state:016x}");
    println!("piece,profile,mode,variant,round,side,raw_query_ns,empty_query_ns,mean_words,net_word_ns,checksum");
    for (profile, max_pages) in [("short", 64), ("long", 4096)] {
        let qs: Vec<_> = (0..64)
            .map(|_| {
                let first = random(&mut state) & 63;
                let pages = 1 + random(&mut state) % max_pages;
                let base = random(&mut state) & 0x0000_ffff_fe00_0000;
                let mut q = Input {
                    lo: base + first * 4096,
                    hi: base + (first + pages) * 4096,
                    bits: std::array::from_fn(|_| AtomicU64::new(random(&mut state))),
                    expected: 0,
                    words: ((first + pages + 63) / 64),
                };
                // Per-page oracle does not use either interval-mask construction.
                for page in first..first + pages {
                    q.expected +=
                        (q.bits[page as usize / 64].load(Ordering::Relaxed) >> (page % 64)) & 1;
                }
                for f in [original as Variant, control, wide] {
                    assert_eq!(f(&q), q.expected);
                }
                q
            })
            .collect();
        for dependent in [true, false] {
            for (name, f) in [("control", control as Variant), ("wide", wide as Variant)] {
                let warm = Instant::now() + Duration::from_millis(200);
                while Instant::now() < warm {
                    black_box(measure(black_box(original as Variant), &qs, dependent));
                    black_box(measure(black_box(f), &qs, dependent));
                }
                for round in 0..20 {
                    let (empty_ns, _, _) = measure(black_box(empty as Variant), &qs, dependent);
                    let (a, sa, wa) = measure(black_box(original as Variant), &qs, dependent);
                    let (b, sb, wb) = measure(black_box(f), &qs, dependent);
                    assert_eq!((sa, wa), (sb, wb));
                    let mean_words = wa as f64 / QUERIES as f64;
                    for (side, ns, sum) in [("A", a, sa), ("B", b, sb)] {
                        println!("page_marks_count,{profile},{},{name},{round},{side},{ns:.6},{empty_ns:.6},{mean_words:.6},{:.6},{sum}",if dependent {"latency"} else {"throughput"},(ns-empty_ns)/mean_words);
                    }
                }
            }
        }
    }
}
