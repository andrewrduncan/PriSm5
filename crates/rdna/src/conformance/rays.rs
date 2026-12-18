//! Random ray-node tests, for comparing the ways `image_bvh*_intersect_ray` can run: the device's
//! own instruction (`Spec::bvh_hw`), the test in arithmetic (`translate::bvh`) and the interpreter
//! (`crate::bvh`). `prism5 --bvh-check` (`gpu::rundispatch`) runs [`Set`]s on the GPU and prints
//! what [`Tally`] makes of the answers.

use crate::asm::{Asm, Src::*};
use crate::bvh::{intersect, node_bytes, Ray};
use crate::emu::{f32_to_half, half_to_f32};

/// Dwords per ray in the input buffer, and per answer in the output buffer.
pub const RAY_DWORDS: usize = 16;
pub const OUT_DWORDS: usize = 4;
/// Threads per workgroup (one wave of 64).
pub const THREADS: u32 = 64;
/// Any address: user data carries it.
pub const TREE_BASE: u64 = 0x5_0000_0000;

const MISS: u32 = u32::MAX;
const INF: f32 = f32::INFINITY;

/// The instruction's form and the descriptor's switches.
#[derive(Clone, Copy, Debug)]
pub struct Form {
    /// `image_bvh64_intersect_ray`: a 64-bit node pointer.
    pub wide: bool,
    /// Direction and inverse direction as 16-bit floats.
    pub a16: bool,
    /// Hit boxes nearest first.
    pub sorted: bool,
    /// Triangles answer I and J (else their id and whether they are hit).
    pub weights: bool,
    /// Box growth (the descriptor's 8 bits).
    pub grow: u32,
}

impl Form {
    pub fn name(&self) -> String {
        let f = |b: bool, s: &str| if b { s.to_string() } else { String::new() };
        format!("image_bvh{}_intersect_ray{}{}{}, grow {}", f(self.wide, "64"), f(self.a16, " a16"), f(self.sorted, ", sorted"), f(self.weights, ", weights"), self.grow)
    }

    /// The program: thread t of workgroup g tests ray 64 g + t of the input (V# in s[0:3]) and
    /// stores the answer (V# in s[4:7]). s[8:9] hold the tree's address, s10 and s11 the
    /// descriptor's words 1 (above the base) and 3, s12 the workgroup.
    pub fn program(&self) -> Vec<u32> {
        let mut a = Asm::new();
        a.sop2("s_lshl_b32", 16, S(12), I(6));
        a.vop2("v_add_u32", 1, S(16), 0);
        a.vop2("v_lshlrev_b32", 2, I(6), 1);
        a.vop2("v_lshlrev_b32", 3, I(4), 1);
        for k in 0..3 {
            a.mubuf("buffer_load_dwordx4", 10 + 4 * k, 2, 0, I(0), 16 * k, true, false);
        }
        a.sop2("s_lshr_b64", 20, S(8), I(8));
        a.sop2("s_or_b32", 21, S(21), S(10));
        a.sop1("s_mov_b32", 22, I(-1));
        a.sop1("s_mov_b32", 23, S(11));
        a.sopp("s_waitcnt", 0);
        // MIMG, opcode 0xE6 / 0xE7, dmask 0xF, unorm: v[30:33] from v10 on, descriptor s[20:23].
        let op = if self.wide { 0xE7u32 } else { 0xE6 };
        a.raw(&[0x3C << 26 | (op & 0x7F) << 18 | 1 << 12 | 0xF << 8 | op >> 7, (self.a16 as u32) << 30 | 5 << 16 | 30 << 8 | 10]);
        a.sopp("s_waitcnt", 0);
        a.mubuf("buffer_store_dwordx4", 30, 3, 4, I(0), 0, true, false);
        a.end();
        a.words()
    }

    /// COMPUTE_PGM_RSRC2: 12 user SGPRs, the workgroup's x after them.
    pub fn rsrc2(&self) -> u32 {
        12 << 1 | 1 << 7
    }

    pub fn user_data(&self, rays: usize) -> Vec<u32> {
        let mut u = super::raw_buffer(super::INPUT_BASE, (rays * RAY_DWORDS * 4) as u32).to_vec();
        u.extend(super::raw_buffer(super::OUTPUT_BASE, (rays * OUT_DWORDS * 4) as u32));
        u.extend([TREE_BASE as u32, (TREE_BASE >> 32) as u32, (self.sorted as u32) << 31 | self.grow << 23, 8 << 28 | (self.weights as u32) << 24 | 0x3FF]);
        u
    }
}

/// One ray and its node.
pub struct Test {
    /// The node pointer, and its first dword in [`Set::tree`].
    pub node: u64,
    pub at: usize,
    pub ray: Ray,
    /// What is particular about the node and the ray.
    pub class: String,
}

/// Nodes and rays for one dispatch.
pub struct Set {
    pub form: Form,
    pub tree: Vec<u32>,
    pub tests: Vec<Test>,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        // (splitmix64)
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ z >> 31) >> 32) as u32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
    /// -1 to 1.
    fn f(&mut self) -> f32 {
        self.next() as f32 / u32::MAX as f32 * 2.0 - 1.0
    }
    fn v(&mut self, s: f32) -> [f32; 3] {
        std::array::from_fn(|_| self.f() * s)
    }
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|k| a[k] + b[k])
}

/// A node of `kind` at the origin of a random scale: its dwords, a point a ray may aim at, its scale
/// and what is particular about it.
fn node(r: &mut Rng, kind: u32) -> (Vec<u32>, [f32; 3], f32, &'static str) {
    let scale = [0.01, 1.0, 1.0, 100.0][r.below(4) as usize];
    let centre = r.v(scale * 4.0);
    if kind < 4 {
        let mut v: [[f32; 3]; 5] = std::array::from_fn(|_| add(centre, r.v(scale)));
        let mut what = "triangle";
        match r.below(16) {
            0 => {
                what = "triangle without area";
                (v[1], v[2], v[3], v[4]) = (v[0], v[0], v[0], v[0]);
            }
            1 => {
                // (Whole numbers: rays through corners and edges.)
                what = "triangle on a grid";
                v = v.map(|p| p.map(|x| (x / scale * 4.0).round() * scale / 4.0));
            }
            2 => {
                what = "triangle with a NaN";
                v[r.below(5) as usize][r.below(3) as usize] = f32::NAN;
            }
            _ => {}
        }
        let mut n: Vec<u32> = v.iter().flatten().map(|x| x.to_bits()).collect();
        // (Corner numbers 0 to 2 each, as builders write them, and the flag bits above them.)
        n.push((0..4).fold(0, |w, k| w | (r.below(3) | r.below(3) << 2) << (8 * k)));
        let c = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]][kind as usize];
        let (mut s, mut t) = (r.f().abs(), r.f().abs());
        if s + t > 1.0 {
            (s, t) = (1.0 - s, 1.0 - t);
        }
        // (An edge or a corner, now and then.)
        match r.below(12) {
            0 => s = 0.0,
            1 => (s, t) = (0.0, 0.0),
            _ => {}
        }
        let aim = std::array::from_fn(|k| v[c[0]][k] + s * (v[c[1]][k] - v[c[0]][k]) + t * (v[c[2]][k] - v[c[0]][k]));
        return (n, aim, scale, what);
    }
    let half = kind == 4;
    let mut n = vec![0u32; if half { 16 } else { 32 }];
    let mut what = "boxes";
    let mut aim = centre;
    let pick = r.below(4);
    let odd = r.below(20);
    let mut bounds = [0.0f32; 24];
    for i in 0..4 {
        let (a, b) = (add(centre, r.v(scale)), add(centre, r.v(scale)));
        let (mut lo, mut hi): ([f32; 3], [f32; 3]) = (std::array::from_fn(|k| a[k].min(b[k])), std::array::from_fn(|k| a[k].max(b[k])));
        if half {
            (lo, hi) = (lo.map(|x| half_to_f32(f32_to_half(x))), hi.map(|x| half_to_f32(f32_to_half(x))));
        }
        n[i as usize] = (r.next() & 0x00FF_FFF8) | if r.below(2) == 0 { 5 } else { r.below(4) };
        if i == pick {
            match odd {
                0 => {
                    what = "a child missing";
                    n[i as usize] = MISS;
                }
                1 => match r.below(3) {
                    0 => {
                        what = "a box of NaNs";
                        (lo, hi) = ([f32::NAN; 3], [f32::NAN; 3]);
                    }
                    1 => {
                        what = "a box with a NaN minimum";
                        lo = [f32::NAN; 3];
                    }
                    _ => {
                        what = "a box with a NaN minimum x";
                        lo[0] = f32::NAN;
                    }
                },
                2 => {
                    what = "an inverted box";
                    std::mem::swap(&mut lo, &mut hi);
                }
                3 => {
                    what = "a flat box";
                    let k = r.below(3) as usize;
                    hi[k] = lo[k];
                }
                4 => {
                    what = "a point box";
                    hi = lo;
                }
                5 => {
                    what = "an endless box";
                    (lo, hi) = ([-INF; 3], [INF; 3]);
                }
                _ => {}
            }
            aim = std::array::from_fn(|k| lo[k] + (hi[k] - lo[k]) * r.f().abs());
            if aim.iter().any(|x| !x.is_finite()) {
                aim = centre;
            }
        }
        for k in 0..3 {
            bounds[i as usize * 6 + k] = lo[k];
            bounds[i as usize * 6 + 3 + k] = hi[k];
        }
    }
    if odd == 6 {
        what = "equal boxes";
        let first: [f32; 6] = bounds[..6].try_into().expect("6");
        bounds.chunks_mut(6).for_each(|c| c.copy_from_slice(&first));
    }
    for (k, x) in bounds.iter().enumerate() {
        if half {
            n[4 + k / 2] |= (f32_to_half(*x) as u32) << (16 * (k % 2));
        } else {
            n[4 + k] = x.to_bits();
        }
    }
    (n, aim, scale, what)
}

fn ray(r: &mut Rng, aim: [f32; 3], scale: f32) -> (Ray, &'static str) {
    let origin = add(aim, r.v(scale * 6.0));
    let dir: [f32; 3] = std::array::from_fn(|k| aim[k] - origin[k]);
    let mut x = Ray { extent: INF, origin, dir, inv: [0.0; 3] };
    let mut inv = true;
    let what = match r.below(24) {
        0 | 1 => {
            x.extent = r.f().abs() * 2.0;
            "a short ray"
        }
        2 | 3 => {
            let k = r.below(3) as usize;
            x.dir = [0.0; 3];
            x.dir[k] = if r.below(2) == 0 { 1.0 } else { -1.0 };
            x.origin = std::array::from_fn(|c| if c == k { origin[c] } else { aim[c] });
            "a ray along an axis"
        }
        4 => {
            let k = r.below(3) as usize;
            x.dir[k] = if r.below(2) == 0 { 0.0 } else { -0.0 };
            x.origin[k] = aim[k];
            "a ray in an axis plane"
        }
        5 => {
            x.origin = aim;
            x.dir = r.v(1.0);
            "a ray from inside"
        }
        6 => {
            x.dir = x.dir.map(|d| -d);
            "a ray that points away"
        }
        7 => match r.below(4) {
            0 => {
                x.extent = 0.0;
                "extent 0"
            }
            1 => {
                x.extent = -1.0;
                "extent -1"
            }
            2 => {
                x.extent = f32::NAN;
                "a NaN extent"
            }
            _ => {
                x.extent = f32::MAX;
                "the largest extent"
            }
        },
        8 => {
            let k = r.below(3) as usize;
            match r.below(3) {
                0 => x.origin[k] = f32::NAN,
                1 => x.dir[k] = f32::NAN,
                _ => {
                    inv = false;
                    x.inv = x.dir.map(|d| 1.0 / d);
                    x.inv[k] = f32::NAN;
                }
            }
            "a NaN in the ray"
        }
        9 => {
            x.dir = [0.0; 3];
            "no direction"
        }
        10 | 11 => {
            x.dir = x.dir.map(|d| d * 1000.0 / scale);
            "a long direction"
        }
        _ => "a ray",
    };
    if inv {
        x.inv = x.dir.map(|d| 1.0 / d);
    }
    (x, what)
}

impl Set {
    /// `n` rays (a multiple of [`THREADS`]), each with a node of its own.
    pub fn random(form: Form, n: usize, seed: u64) -> Set {
        let mut r = Rng(seed);
        let (mut tree, mut tests) = (Vec::new(), Vec::with_capacity(n));
        for _ in 0..n {
            // (Triangles, boxes of both kinds, now and then a kind that is the program's to handle.)
            let kind = match r.below(64) {
                0 => 6,
                1 => 7,
                x if x < 24 => r.below(4),
                x if x < 40 => 4,
                _ => 5,
            };
            let (words, aim, scale, a) = node(&mut r, if kind > 5 { 5 } else { kind });
            let (mut x, b) = ray(&mut r, aim, scale);
            if form.a16 {
                (x.dir, x.inv) = (x.dir.map(|d| half_to_f32(f32_to_half(d))), x.inv.map(|d| half_to_f32(f32_to_half(d))));
            }
            let at = tree.len();
            tree.extend(words);
            let class = if kind > 5 { format!("kind {kind}") } else { format!("kind {}, {a}, {b}", if kind < 4 { 0 } else { kind }) };
            tests.push(Test { node: (at as u64 / 16) << 3 | kind as u64, at, ray: x, class });
        }
        Set { form, tree, tests }
    }

    /// The box nodes of 128 bytes whose halves lie in different 4 KiB pages: the first dword of each.
    pub fn across_pages(&self) -> impl Iterator<Item = usize> + '_ {
        self.tests.iter().filter(|t| t.node & 7 == 5 && t.at % 1024 == 1008).map(|t| t.at)
    }

    /// The input buffer: each ray's address registers in the order the instruction takes them.
    pub fn input(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.tests.len() * RAY_DWORDS);
        for t in &self.tests {
            let end = out.len() + RAY_DWORDS;
            out.push(t.node as u32);
            if self.form.wide {
                out.push((t.node >> 32) as u32);
            }
            out.push(t.ray.extent.to_bits());
            out.extend(t.ray.origin.map(f32::to_bits));
            let d: Vec<f32> = t.ray.dir.iter().chain(&t.ray.inv).copied().collect();
            if self.form.a16 {
                out.extend(d.chunks(2).map(|p| f32_to_half(p[0]) as u32 | (f32_to_half(p[1]) as u32) << 16));
            } else {
                out.extend(d.iter().map(|x| x.to_bits()));
            }
            out.resize(end, 0);
        }
        out
    }

    /// The interpreter's answers.
    pub fn interpreted(&self) -> Vec<[u32; 4]> {
        self.tests
            .iter()
            .map(|t| {
                let kind = t.node as u32 & 7;
                intersect(&self.tree[t.at..t.at + node_bytes(kind) / 4], kind, &t.ray, self.form.sorted, self.form.weights)
            })
            .collect()
    }
}

/// What a difference between the arithmetic's answer and the card's comes from.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Why {
    /// None of the below: one of the two is wrong.
    Unexplained,
    /// Triangles: the last bits of the four words, hit, side, distance and weights the same.
    Rounding,
    /// Both miss: an infinite or NaN distance either way, in other words.
    MissWords,
    /// The ray passes an edge or a corner within rounding: each hits or misses by its own rule.
    Edge,
    /// The hit is at the ray's origin within rounding.
    Origin,
    /// The ray runs along the triangle's plane within rounding, or the triangle has no area.
    Grazing,
    /// The triangle is hit at the extent within rounding.
    Extent,
    /// A NaN in the ray or the triangle.
    Nan,
    /// A box whose minimum has a NaN and whose maximum has not: the card may enter it.
    NanBox,
    /// A box within rounding of the ray (the arithmetic widens boxes by 2^-22, the card by the
    /// descriptor's growth), or boxes entered at the same distance in another order.
    BoxRounding,
}

/// How many roundings of 2^-23 the products of a triangle test may gather in `difference`.
const ROUNDINGS: f64 = 8.0;

/// The triangle test in 64 bits: the least weight (as a share of the sum), the distance, and what
/// rounding to 24 bits can move a weight's share by (the products' size over the sum they leave).
fn exactly(set: &Set, t: &Test) -> (f64, f64, f64) {
    let n = &set.tree[t.at..t.at + 16];
    let corners = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]][t.node as usize & 3];
    let (o, d) = (t.ray.origin.map(f64::from), t.ray.dir.map(f64::from));
    let v = corners.map(|k: usize| -> [f64; 3] { std::array::from_fn(|c| f32::from_bits(n[k * 3 + c]) as f64 - o[c]) });
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let w = [dot(d, cross(v[2], v[1])), dot(d, cross(v[0], v[2])), dot(d, cross(v[1], v[0]))];
    let det: f64 = w.iter().sum();
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let normal = cross(sub(v[1], v[0]), sub(v[2], v[0]));
    let len = |a: [f64; 3]| dot(a, a).sqrt();
    let far = v.iter().map(|&p| len(p)).fold(0.0, f64::max);
    let least = w.iter().map(|x| x / det).fold(f64::INFINITY, f64::min);
    (least, dot(normal, v[0]) / dot(normal, d), ROUNDINGS * f32::EPSILON as f64 * len(d) * far * far / det.abs())
}

/// Why the card's answer `b` differs from the arithmetic's `a` (None: equal bit for bit).
pub fn difference(set: &Set, t: &Test, a: [u32; 4], b: [u32; 4]) -> Option<Why> {
    if a == b {
        return None;
    }
    let (kind, r) = (t.node as u32 & 7, &t.ray);
    let nan_ray = r.origin.iter().chain(&r.dir).chain(&r.inv).chain([&r.extent]).any(|x| x.is_nan());
    if kind > 3 {
        if kind > 5 || nan_ray {
            return Some(Why::Unexplained);
        }
        return Some(box_difference(set, t, a, b));
    }
    let f = |x: [u32; 4]| x.map(f32::from_bits);
    let (x, y) = (f(a), f(b));
    let dist = |v: [f32; 4]| v[0] as f64 / v[1] as f64;
    let (hx, hy) = (dist(x).is_finite(), dist(y).is_finite());
    let ids = !set.form.weights;
    let nan_node = set.tree[t.at..t.at + 15].iter().any(|&w| f32::from_bits(w).is_nan());
    if !hx && !hy {
        // (A miss is +infinity over 1 whichever way; I and J are then nobody's, the id is not.)
        let same = a[..2] == b[..2] && (!ids || a[2..] == b[2..]);
        // (A ray with a NaN the card answers with all ones, the id of the miss too.)
        let ones = ids && (nan_ray || nan_node) && a[..2] == b[..2] && b[2..] == [0xFF, 0];
        return Some(if same { Why::MissWords } else if ones { Why::Nan } else { Why::Unexplained });
    }
    let (least, at, noise) = exactly(set, t);
    let reach = r.origin.iter().map(|o| o.abs() as f64).fold(1e-30, f64::max) / r.dir.iter().map(|d| d.abs() as f64).fold(1e-30, f64::max);
    if hx != hy {
        return Some(if nan_ray || nan_node {
            Why::Nan
        } else if noise.is_nan() || noise > 0.1 {
            Why::Grazing
        } else if at.abs() < noise.max(1e-6) * reach {
            Why::Origin
        } else if (at - r.extent as f64).abs() < noise.max(1e-6) * at.abs().max(reach) {
            Why::Extent
        } else if least.abs() < noise {
            Why::Edge
        } else {
            Why::Unexplained
        });
    }
    if ids && a[2..] != b[2..] {
        return Some(Why::Unexplained);
    }
    let same_side = (x[1] < 0.0) == (y[1] < 0.0);
    let off = (dist(x) - dist(y)).abs();
    let near = off <= noise.max(1e-6) * dist(x).abs().max(reach);
    let ij = ids || (2..4).all(|k| ((x[k] / x[1]) as f64 - (y[k] / y[1]) as f64).abs() <= noise.max(1e-6));
    Some(if same_side && near && ij {
        Why::Rounding
    } else if noise.is_nan() || noise > 0.1 {
        Why::Grazing
    } else if nan_ray || nan_node {
        Why::Nan
    } else {
        Why::Unexplained
    })
}

/// `difference` for box nodes: each box the two disagree on, and the order.
fn box_difference(set: &Set, t: &Test, a: [u32; 4], b: [u32; 4]) -> Why {
    let n = &set.tree[t.at..];
    let half = t.node & 7 == 4;
    let bound = |i: usize, k: usize| {
        let k = i * 6 + k;
        if half { half_to_f32((n[4 + k / 2] >> (16 * (k % 2))) as u16) } else { f32::from_bits(n[4 + k]) }
    };
    // A box's slabs in 64 bits: entry, exit, and the rounding the test in 32 bits can be off by.
    let slabs = |i: usize| {
        let (mut near, mut far, mut slack) = (0.0f64, t.ray.extent as f64, 0.0f64);
        for c in 0..3 {
            let (o, inv) = (t.ray.origin[c] as f64, t.ray.inv[c] as f64);
            let (p, q) = ((bound(i, c) as f64 - o) * inv, (bound(i, 3 + c) as f64 - o) * inv);
            let (p, q) = if inv < 0.0 { (q, p) } else { (p, q) };
            (near, far) = (near.max(p), far.min(q));
            slack = [p, q].iter().filter(|x| x.is_finite()).fold(slack, |s, x| s.max(x.abs() * 4e-6));
        }
        (near, far, slack)
    };
    let mut why = Why::BoxRounding;
    for i in 0..4 {
        let child = n[i];
        if a.contains(&child) == b.contains(&child) {
            continue;
        }
        let nan = |k: std::ops::Range<usize>| k.into_iter().any(|k| bound(i, k).is_nan());
        let (near, far, slack) = slabs(i);
        if nan(0..3) && !nan(3..6) {
            why = Why::NanBox;
        } else if (near - far).abs() > slack {
            return Why::Unexplained;
        }
    }
    // The order of the boxes both give: only those entered at the same distance may change places.
    let place = |x: [u32; 4], i: usize| x.iter().position(|&c| c == n[i]);
    for i in 0..4 {
        for j in 0..i {
            let (Some(ai), Some(aj), Some(bi), Some(bj)) = (place(a, i), place(a, j), place(b, i), place(b, j)) else { continue };
            let ((p, _, s), (q, _, s2)) = (slabs(i), slabs(j));
            if n[i] != n[j] && n[i] != u32::MAX && n[j] != u32::MAX && (ai < aj) != (bi < bj) && (p - q).abs() > s.max(s2) {
                return Why::Unexplained;
            }
        }
    }
    why
}

/// Differences between two ways of running the same tests, counted by kind and class.
#[derive(Default)]
pub struct Tally {
    pub tests: usize,
    pub equal: usize,
    /// (What differs, the node's and ray's class): count and the first example.
    pub other: std::collections::BTreeMap<(Why, String), (usize, String)>,
}

impl Tally {
    pub fn add(&mut self, set: &Set, a: &[[u32; 4]], b: &[[u32; 4]]) {
        for ((t, &x), &y) in set.tests.iter().zip(a).zip(b) {
            self.tests += 1;
            match difference(set, t, x, y) {
                None => self.equal += 1,
                Some(d) => {
                    let e = self.other.entry((d, t.class.clone())).or_insert_with(|| {
                        let n = &set.tree[t.at..t.at + (node_bytes(t.node as u32 & 7) / 4).max(16)];
                        (0, format!("{:x?} against {:x?} for node {:#x} {n:x?} {:?}", x, y, t.node, t.ray))
                    });
                    e.0 += 1;
                }
            }
        }
    }

    /// Counts by what differs, the classes summed.
    pub fn by_kind(&self) -> std::collections::BTreeMap<Why, usize> {
        let mut m = std::collections::BTreeMap::new();
        for ((d, _), (n, _)) in &self.other {
            *m.entry(*d).or_insert(0) += n;
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The generated tests reach every kind of node, hit and miss, and the program decodes to the
    /// instruction it is meant to test.
    #[test]
    fn random_sets() {
        for (wide, a16) in [(false, false), (true, false), (false, true), (true, true)] {
            let form = Form { wide, a16, sorted: true, weights: true, grow: 0 };
            let code = crate::decode_program(&form.program()).unwrap();
            let name = if wide { "image_bvh64_intersect_ray" } else { "image_bvh_intersect_ray" };
            assert_eq!(code.iter().filter(|i| i.name() == Some(name)).count(), 1);
            let set = Set::random(form, 4096, 1);
            assert_eq!(set.input().len(), 4096 * RAY_DWORDS);
            let out = set.interpreted();
            for kind in 0..8 {
                let of: Vec<_> = set.tests.iter().zip(&out).filter(|(t, _)| t.node & 7 == kind).collect();
                let hits = of.iter().filter(|(_, o)| if kind < 4 { f32::from_bits(o[0]).is_finite() } else { o[..] != [MISS; 4] }).count();
                assert!(of.len() > 20, "kind {kind}: {}", of.len());
                assert!(if kind > 5 { hits == 0 } else { hits * 4 > of.len() && hits < of.len() }, "kind {kind}: {hits} of {}", of.len());
            }
            let mut t = Tally::default();
            t.add(&set, &out, &out);
            assert_eq!((t.equal, t.other.len()), (4096, 0));
        }
    }
}
