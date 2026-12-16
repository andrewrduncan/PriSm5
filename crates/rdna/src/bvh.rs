//! The ray intersection unit in plain arithmetic: what `image_bvh_intersect_ray` answers for one
//! node (see `translate::bvh` for the node formats). The emulator's side; the translator emits
//! the same steps, so the two can be compared bit for bit.

/// One ray, as the instruction's address registers give it.
#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub extent: f32,
    pub origin: [f32; 3],
    pub dir: [f32; 3],
    pub inv: [f32; 3],
}

const MISS: u32 = u32::MAX;

/// The bytes of a node of `kind` (a node pointer's low 3 bits); 0: the unit reads none.
pub fn node_bytes(kind: u32) -> usize {
    match kind {
        0..=4 => 64,
        5 => 112,
        _ => 0,
    }
}

/// The four result dwords for the node `n` (its dwords; empty when the guest does not map it).
pub fn intersect(n: &[u32], kind: u32, ray: &Ray, sorted: bool, weights: bool) -> [u32; 4] {
    match kind {
        0..=3 => triangle(n, kind, ray, weights),
        4 | 5 if !n.is_empty() => boxes(n, kind == 4, ray, sorted),
        _ => [MISS; 4],
    }
}

fn boxes(n: &[u32], half: bool, ray: &Ray, sorted: bool) -> [u32; 4] {
    let grow = 1.0 + f32::EPSILON * 2.0;
    let mut hits = [(f32::INFINITY, MISS); 4];
    // (A ray with a NaN enters no box.)
    if ray.origin.iter().chain(&ray.inv).chain([&ray.extent]).any(|x| x.is_nan()) {
        return [MISS; 4];
    }
    for (i, h) in hits.iter_mut().enumerate() {
        let at = |m: usize, c: usize| {
            let k = i * 6 + m * 3 + c;
            if half { crate::emu::half_to_f32((n[4 + k / 2] >> (16 * (k % 2))) as u16) } else { f32::from_bits(n[4 + k]) }
        };
        let (mut near, mut far) = (0.0f32, ray.extent);
        for c in 0..3 {
            let t = [(at(0, c) - ray.origin[c]) * ray.inv[c], (at(1, c) - ray.origin[c]) * ray.inv[c]];
            let (a, z) = if ray.inv[c] < 0.0 { (t[1], t[0]) } else { (t[0], t[1]) };
            // (Rust's min and max drop a NaN, as the translation's do.)
            near = near.max(a);
            far = far.min(z * grow);
        }
        if near <= far && n[i] != MISS && !at(0, 0).is_nan() {
            *h = (near, n[i]);
        }
    }
    if sorted {
        for (i, j) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
            if hits[i].0 > hits[j].0 {
                hits.swap(i, j);
            }
        }
    }
    hits.map(|h| h.1)
}

fn triangle(n: &[u32], kind: u32, ray: &Ray, weights: bool) -> [u32; 4] {
    let corners = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]][kind as usize];
    let zero = [0u32; 16];
    let (n, mapped) = if n.is_empty() { (&zero[..], false) } else { (n, true) };
    let mag = ray.dir.map(f32::abs);
    let kz = if mag[0] >= mag[1] && mag[0] >= mag[2] { 0 } else if mag[1] >= mag[2] { 1 } else { 2 };
    let turn = |v: [f32; 3]| {
        let t = [v[(kz + 1) % 3], v[(kz + 2) % 3], v[kz]];
        if ray.dir[kz] < 0.0 { [t[1], t[0], t[2]] } else { t }
    };
    let d = turn(ray.dir);
    let sz = 1.0 / d[2];
    let (sx, sy) = (d[0] * sz, d[1] * sz);
    let v = corners.map(|k| {
        let p = turn([0, 1, 2].map(|c| f32::from_bits(n[k * 3 + c]) - ray.origin[c]));
        [p[0] - sx * p[2], p[1] - sy * p[2], sz * p[2]]
    });
    let edge = |p: [f32; 3], q: [f32; 3]| p[0] * q[1] - p[1] * q[0];
    let w = [edge(v[2], v[1]), edge(v[0], v[2]), edge(v[1], v[0])];
    let det = 0.0 + w[0] + w[1] + w[2];
    let t = 0.0 + w[0] * v[0][2] + w[1] * v[1][2] + w[2] * v[2][2];
    let dist = t / det;
    let both = w.iter().any(|&x| x < 0.0) && w.iter().any(|&x| x > 0.0);
    let hit = mapped && !both && det != 0.0 && !det.is_nan() && dist >= 0.0 && dist <= ray.extent;
    let id = n[15] >> (8 * kind) & 0xFF;
    let corner = |s: u32| match id >> s & 3 {
        1 => w[1],
        2 => w[2],
        _ => w[0],
    };
    let (num, den) = if hit { (t, det) } else { (f32::INFINITY, 1.0) };
    let (a, b) = if weights { (corner(0).to_bits(), corner(2).to_bits()) } else { (id, hit as u32) };
    [num.to_bits(), den.to_bits(), a, b]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ray(origin: [f32; 3], dir: [f32; 3]) -> Ray {
        Ray { extent: 100.0, origin, dir, inv: dir.map(|x| 1.0 / x) }
    }

    /// Triangle 0 is (0,0,0) (1,0,0) (0,1,0) and triangle 1 (1,0,0) (1,1,0) (0,1,0).
    fn quad() -> Vec<u32> {
        let v: [[f32; 3]; 5] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0; 3]];
        let mut n: Vec<u32> = v.iter().flatten().map(|x| x.to_bits()).collect();
        n.push(0x0909);
        n
    }

    #[test]
    fn triangle_distance_weights_and_facing() {
        let f = |r: [u32; 4]| r.map(f32::from_bits);
        for (from, dz) in [(-2.0, 1.0), (2.0, -1.0)] {
            let r = f(intersect(&quad(), 0, &ray([0.25, 0.5, from], [0.0, 0.0, dz]), false, true));
            assert_eq!(r[0] / r[1], 2.0);
            // Id byte 9: I is corner 1's weight (x here), J corner 2's (y).
            assert_eq!((r[2] / r[1], r[3] / r[1]), (0.25, 0.5));
            assert_eq!(r[1] > 0.0, f(intersect(&quad(), 0, &ray([0.1, 0.1, from], [0.0, 0.0, dz]), false, true))[1] > 0.0);
        }
        let front = f(intersect(&quad(), 0, &ray([0.25, 0.5, -2.0], [0.0, 0.0, 1.0]), false, true))[1];
        let back = f(intersect(&quad(), 0, &ray([0.25, 0.5, 2.0], [0.0, 0.0, -1.0]), false, true))[1];
        assert!(front * back < 0.0, "the denominator's sign tells the side");
        // Past the shared edge the other triangle is hit, and only it.
        let r = ray([0.75, 0.75, -2.0], [0.0, 0.0, 1.0]);
        assert_eq!(f(intersect(&quad(), 0, &r, false, true))[0], f32::INFINITY);
        assert_eq!(intersect(&quad(), 0, &r, false, false)[2..], [9, 0]);
        assert_eq!(intersect(&quad(), 1, &r, false, false)[2..], [9, 1]);
        // Behind the origin, and past the extent.
        assert_eq!(f(intersect(&quad(), 0, &ray([0.2, 0.2, 1.0], [0.0, 0.0, 1.0]), false, true))[0], f32::INFINITY);
        assert_eq!(f(intersect(&quad(), 0, &Ray { extent: 1.5, ..ray([0.2, 0.2, -2.0], [0.0, 0.0, 1.0]) }, false, true))[0], f32::INFINITY);
    }

    #[test]
    fn boxes_are_sorted_and_missing_children_left_out() {
        let mut n = vec![0x15, 0x25, MISS, 0x45];
        for (z, x) in [(8.0f32, 0.0f32), (3.0, 0.0), (1.0, 0.0), (1.0, 50.0)] {
            n.extend([x - 1.0, -1.0, z, x + 1.0, 1.0, z + 1.0].map(f32::to_bits));
        }
        let r = ray([0.1, 0.1, 0.0], [0.01, 0.01, 1.0]);
        assert_eq!(intersect(&n, 5, &r, true, false), [0x25, 0x15, MISS, MISS]);
        assert_eq!(intersect(&n, 5, &r, false, false), [0x15, 0x25, MISS, MISS]);
        assert_eq!(intersect(&n, 5, &Ray { extent: 5.0, ..r }, true, false), [0x25, MISS, MISS, MISS]);
        // From the other side, with a negative direction.
        assert_eq!(intersect(&n, 5, &ray([0.1, 0.1, 20.0], [0.01, 0.01, -1.0]), true, false), [0x15, 0x25, MISS, MISS]);
        // A NaN in the ray: nothing. A ray inside a slab's plane (0 times infinity): entered.
        assert_eq!(intersect(&n, 5, &ray([f32::NAN, 0.1, 0.0], [0.01, 0.01, 1.0]), true, false), [MISS; 4]);
        assert_eq!(intersect(&n, 5, &ray([-1.0, 0.1, 0.0], [0.0, 0.01, 1.0]), true, false), [0x25, 0x15, MISS, MISS]);
        // An instance node is the program's to handle.
        assert_eq!(intersect(&n, 6, &r, true, false), [MISS; 4]);
    }

    #[test]
    fn half_boxes() {
        // Child 0 from -1 to 1 on each axis (0xBC00, 0x3C00); the others have NaN minimums.
        let mut n = vec![0x10, 0x20, 0x30, 0x40];
        let mut h = vec![0xBC00u16, 0xBC00, 0xBC00, 0x3C00, 0x3C00, 0x3C00];
        h.resize(24, 0x7E00);
        n.extend(h.chunks(2).map(|p| p[0] as u32 | (p[1] as u32) << 16));
        assert_eq!(intersect(&n, 4, &ray([0.0, 0.0, -4.0], [0.0, 0.0, 1.0]), true, false), [0x10, MISS, MISS, MISS]);
        assert_eq!(intersect(&n, 4, &ray([3.0, 0.0, -4.0], [0.0, 0.0, 1.0]), true, false), [MISS; 4]);
    }
}
