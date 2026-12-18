//! A real FFT of a power of two points for the convolution reverb (`acm`): a complex
//! FFT of half as many over the even and odd samples, then the split step.
//! Spectra are packed as the title's impulse responses are (FINDINGS.md
//! 2026-10-23): half as many complex values, bin 0 holding the DC term as its real
//! part and the Nyquist term as its imaginary part.

#[derive(Clone, Copy, Default, Debug)]
#[repr(C)]
pub struct C {
    pub re: f32,
    pub im: f32,
}

impl C {
    #[inline]
    fn mul(self, o: C) -> C {
        C { re: self.re * o.re - self.im * o.im, im: self.re * o.im + self.im * o.re }
    }
}

pub struct Fft {
    /// Twiddles of the complex FFT of H points: e^(-2 pi i k / H).
    tw: Vec<C>,
    /// e^(-2 pi i k / N) for the split step.
    split: Vec<C>,
    rev: Vec<u32>,
    /// Half the points: the complex FFT's size.
    half: usize,
}

impl Fft {
    /// A transform of `n` points (a power of two, at least 4).
    pub fn new(n: usize) -> Fft {
        assert!(n.is_power_of_two() && n >= 4);
        let h = n / 2;
        let tw = (0..h / 2).map(|k| {
            let a = -2.0 * std::f64::consts::PI * k as f64 / h as f64;
            C { re: a.cos() as f32, im: a.sin() as f32 }
        });
        let split = (0..h).map(|k| {
            let a = -2.0 * std::f64::consts::PI * k as f64 / n as f64;
            C { re: a.cos() as f32, im: a.sin() as f32 }
        });
        let bits = h.trailing_zeros();
        let rev = (0..h as u32).map(|i| i.reverse_bits() >> (32 - bits)).collect();
        Fft { tw: tw.collect(), split: split.collect(), rev, half: h }
    }

    /// In-place complex FFT of h points (forward: e^-; the inverse is the
    /// conjugated transform, unscaled).
    fn cfft(&self, a: &mut [C], inverse: bool) {
        let h = self.half;
        for i in 0..h {
            let j = self.rev[i] as usize;
            if i < j {
                a.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= h {
            let step = h / len;
            for start in (0..h).step_by(len) {
                for k in 0..len / 2 {
                    let mut w = self.tw[k * step];
                    if inverse {
                        w.im = -w.im;
                    }
                    let u = a[start + k];
                    let v = a[start + k + len / 2].mul(w);
                    a[start + k] = C { re: u.re + v.re, im: u.im + v.im };
                    a[start + k + len / 2] = C { re: u.re - v.re, im: u.im - v.im };
                }
            }
            len *= 2;
        }
    }

    /// The packed spectrum of `x` (n samples).
    pub fn forward(&self, x: &[f32], out: &mut [C]) {
        let h = self.half;
        for k in 0..h {
            out[k] = C { re: x[2 * k], im: x[2 * k + 1] };
        }
        self.cfft(out, false);
        // Split: X[k] = (Z[k] + conj Z[h-k]) / 2 + w^k (Z[k] - conj Z[h-k]) / 2i.
        let z0 = out[0];
        out[0] = C { re: z0.re + z0.im, im: z0.re - z0.im };
        for k in 1..=h / 2 {
            let (a, b) = (out[k], out[h - k]);
            let e = C { re: 0.5 * (a.re + b.re), im: 0.5 * (a.im - b.im) };
            let o = C { re: 0.5 * (a.im + b.im), im: -0.5 * (a.re - b.re) };
            let t = o.mul(self.split[k]);
            out[k] = C { re: e.re + t.re, im: e.im + t.im };
            if k != h - k {
                // X[h-k] = conj(e) - conj(t) rotated: from the same pair.
                let t2 = C { re: o.re, im: -o.im }.mul(self.split[h - k]);
                out[h - k] = C { re: e.re + t2.re, im: -e.im + t2.im };
            }
        }
    }

    /// The n samples of the packed spectrum `x` (the inverse of `forward`,
    /// scaled by 1/n).
    pub fn inverse(&self, x: &[C], out: &mut [f32], scratch: &mut [C]) {
        let h = self.half;
        // Z[k] = E[k] + i O[k], E[k] = (X[k] + conj X[h-k]) / 2,
        // O[k] = (X[k] - conj X[h-k]) / 2 * conj(w^k).
        let x0 = x[0];
        scratch[0] = C { re: 0.5 * (x0.re + x0.im), im: 0.5 * (x0.re - x0.im) };
        for k in 1..h {
            let (a, b) = (x[k], x[h - k]);
            let e = C { re: 0.5 * (a.re + b.re), im: 0.5 * (a.im - b.im) };
            let d = C { re: 0.5 * (a.re - b.re), im: 0.5 * (a.im + b.im) };
            let w = self.split[k];
            let o = d.mul(C { re: w.re, im: -w.im });
            scratch[k] = C { re: e.re - o.im, im: e.im + o.re };
        }
        self.cfft(scratch, true);
        let s = 1.0 / h as f32;
        for k in 0..h {
            out[2 * k] = scratch[k].re * s;
            out[2 * k + 1] = scratch[k].im * s;
        }
    }
}

/// The transform of `n` points (a power of two, 4 to 8192), made once.
pub fn fft(n: usize) -> &'static Fft {
    static ALL: [std::sync::OnceLock<Fft>; 14] = [const { std::sync::OnceLock::new() }; 14];
    ALL[n.trailing_zeros() as usize].get_or_init(|| Fft::new(n))
}

/// IEEE half to f32.
pub fn half(h: u16) -> f32 {
    let s = if h >> 15 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1F) as i32;
    let m = (h & 0x3FF) as f32;
    s * match e {
        0 => m * 2f32.powi(-24),
        31 => {
            if m == 0.0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// f32 to the nearest half (ties to even); past the range the largest finite half, NaN to 0.
pub fn to_half(v: f32) -> u16 {
    if v.is_nan() {
        return 0;
    }
    let s = if v.is_sign_negative() { 0x8000u16 } else { 0 };
    let a = v.abs().min(65504.0);
    if a < 2f32.powi(-14) {
        return s | (a * 2f32.powi(24)).round_ties_even() as u16;
    }
    // Rounded at the half's last bit by the bits below it; a carry goes on into the exponent.
    let b = a.to_bits();
    let (kept, rest) = ((b >> 13) - (112 << 10), b & 0x1FFF);
    s | (kept + (rest > 0x1000 || (rest == 0x1000 && kept & 1 == 1)) as u32).min(0x7BFF) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_round_trip() {
        for h in (0..0x7C00u16).chain(0x8000..0xFC00) {
            assert_eq!(to_half(half(h)), h, "{h:#x}");
        }
        assert_eq!((to_half(1.0 + 1.0 / 2048.0), to_half(1.0 + 3.0 / 2048.0), to_half(1e9), to_half(f32::NAN)), (0x3C00, 0x3C02, 0x7BFF, 0));
    }

    #[test]
    fn round_trip_and_known_spectrum() {
        for n in [512, 2048] {
            check(n);
        }
    }

    #[allow(non_snake_case)]
    fn check(N: usize) {
        let H = N / 2;
        let f = Fft::new(N);
        let mut x = vec![0f32; N];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i * 7919) % 101) as f32 / 50.0 - 1.0;
        }
        let mut spec = vec![C::default(); H];
        f.forward(&x, &mut spec);
        // Against a direct DFT at a few bins (packed bin 0: DC, Nyquist).
        let dft = |k: usize| -> (f64, f64) {
            let mut s = (0f64, 0f64);
            for (n, &v) in x.iter().enumerate() {
                let a = -2.0 * std::f64::consts::PI * (k * n) as f64 / N as f64;
                s.0 += v as f64 * a.cos();
                s.1 += v as f64 * a.sin();
            }
            s
        };
        let (dc, _) = dft(0);
        let (ny, _) = dft(H);
        assert!((spec[0].re as f64 - dc).abs() < 1e-2, "dc {} {}", spec[0].re, dc);
        assert!((spec[0].im as f64 - ny).abs() < 1e-2, "nyquist {} {}", spec[0].im, ny);
        for k in [1, 2, 17, H / 2 - 1, H / 2, H / 2 + 1, H - 24, H - 1] {
            let (re, im) = dft(k);
            assert!((spec[k].re as f64 - re).abs() < 1e-2 && (spec[k].im as f64 - im).abs() < 1e-2, "bin {k}: {:?} against ({re}, {im})", spec[k]);
        }
        let mut back = vec![0f32; N];
        let mut scratch = vec![C::default(); H];
        f.inverse(&spec, &mut back, &mut scratch);
        for (a, b) in x.iter().zip(&back) {
            assert!((a - b).abs() < 1e-4, "{a} {b}");
        }
    }
}
