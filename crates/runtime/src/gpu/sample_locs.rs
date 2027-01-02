//! Programmable coverage samples. Register offsets are signed sixteenths from pixel centre.
//! The canonical form also identifies static Vulkan pipeline state and prepared recipes.
use ash::vk;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(unix, derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(unix, serde(try_from = "String", into = "String"))]
pub(crate) struct Locations {
    pub samples: u8,
    pub grid: u8,
    pub words: [u32; 16],
}

impl Locations {
    pub fn from_words(samples: u8, mut words: [u32; 16]) -> Option<Self> {
        if !matches!(samples, 2 | 4 | 8 | 16) || words == [0; 16] {
            return None;
        }
        let used = (samples as usize).div_ceil(4);
        for pixel in 0..4 {
            if samples == 2 {
                words[pixel * 4] &= 0xffff;
            }
            words[pixel * 4 + used..pixel * 4 + 4].fill(0);
        }
        let same = (1..4).all(|pixel| words[pixel * 4..pixel * 4 + used] == words[..used]);
        let grid = if same {
            words[4..].fill(0);
            1
        } else {
            2
        };
        let s = Self {
            samples,
            grid,
            words,
        };
        (!s.standard()).then_some(s)
    }

    /// Absolute coordinates in sixteenths of a pixel, ordered by pixel and sample index.
    pub fn positions(self) -> impl Iterator<Item = [u8; 2]> {
        (0..self.grid as usize * self.grid as usize).flat_map(move |pixel| {
            (0..self.samples as usize).map(move |sample| {
                let w = self.words[pixel * 4 + sample / 4] >> (8 * (sample % 4));
                [((w & 15) ^ 8) as u8, (((w >> 4) & 15) ^ 8) as u8]
            })
        })
    }

    fn standard(self) -> bool {
        // Vulkan specification, Rasterization, Standard Sample Locations. Each entry is a
        // sample index, not a centroid priority or a sorted list of positions.
        let standard: &[[u8; 2]] = match self.samples {
            2 => &[[12, 12], [4, 4]],
            4 => &[[6, 2], [14, 6], [2, 10], [10, 14]],
            8 => &[
                [9, 5],
                [7, 11],
                [13, 9],
                [5, 3],
                [3, 13],
                [1, 7],
                [11, 15],
                [15, 1],
            ],
            16 => &[
                [9, 9],
                [7, 5],
                [5, 10],
                [12, 7],
                [3, 6],
                [10, 13],
                [13, 11],
                [11, 3],
                [6, 14],
                [8, 1],
                [4, 2],
                [2, 12],
                [0, 8],
                [15, 4],
                [14, 15],
                [1, 0],
            ],
            _ => return false,
        };
        self.positions()
            .enumerate()
            .all(|(i, p)| p == standard[i % self.samples as usize])
    }

    pub fn vk_positions(self) -> Vec<vk::SampleLocationEXT> {
        self.positions()
            .into_iter()
            .map(|[x, y]| vk::SampleLocationEXT {
                x: x as f32 / 16.,
                y: y as f32 / 16.,
            })
            .collect()
    }

    pub fn info<'a>(
        self,
        positions: &'a [vk::SampleLocationEXT],
    ) -> vk::SampleLocationsInfoEXT<'a> {
        vk::SampleLocationsInfoEXT::default()
            .sample_locations_per_pixel(vk::SampleCountFlags::from_raw(self.samples as u32))
            .sample_location_grid_size(vk::Extent2D {
                width: self.grid as u32,
                height: self.grid as u32,
            })
            .sample_locations(positions)
    }

    /// The registers' words again, those of all four pixels (`from_words` gives this pattern back).
    pub fn register_words(self) -> [u32; 16] {
        std::array::from_fn(|i| self.words[if self.grid == 1 { i % 4 } else { i }])
    }

    /// A recorded pattern where draws use theirs now: else a draw has the standard places
    /// (the switch is off, or this device takes no such pattern).
    pub fn in_use(self) -> Option<Self> {
        for_words(self.samples, self.register_words())
    }

    pub fn token(self) -> String {
        let words = (0..self.grid as usize * self.grid as usize)
            .flat_map(|p| {
                (0..(self.samples as usize).div_ceil(4))
                    .map(move |i| format!("{:08x}", self.words[p * 4 + i]))
            })
            .collect::<Vec<_>>()
            .join("/");
        format!("loc={}:{}:{words}", self.samples, self.grid)
    }

    pub fn parse(text: &str) -> Option<Self> {
        let mut it = text.strip_prefix("loc=")?.split(':');
        let samples: u8 = it.next()?.parse().ok()?;
        let grid: u8 = it.next()?.parse().ok()?;
        if !matches!(samples, 2 | 4 | 8 | 16) || !matches!(grid, 1 | 2) {
            return None;
        }
        let vals = it
            .next()?
            .split('/')
            .map(|x| u32::from_str_radix(x, 16).ok())
            .collect::<Option<Vec<_>>>()?;
        if it.next().is_some()
            || vals.len() != samples.div_ceil(4) as usize * grid as usize * grid as usize
        {
            return None;
        }
        let mut words = [0; 16];
        let n = samples.div_ceil(4) as usize;
        for pixel in 0..4 {
            for i in 0..n {
                words[pixel * 4 + i] = vals[(if grid == 1 { 0 } else { pixel }) * n + i];
            }
        }
        Self::from_words(samples, words)
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    pub counts: u32,
    pub grid: [u32; 2],
    pub range: [f32; 2],
    pub subpixel_bits: u32,
    pub variable: bool,
}

impl Limits {
    pub fn accepts(self, pattern: Locations) -> bool {
        let quantum = 1u8 << (4 - self.subpixel_bits.min(4));
        self.counts & pattern.samples as u32 != 0
            && self
                .grid
                .iter()
                .all(|&v| v >= pattern.grid as u32 && v % pattern.grid as u32 == 0)
            && pattern.positions().flatten().all(|v| {
                v % quantum == 0 && (self.range[0]..=self.range[1]).contains(&(v as f32 / 16.))
            })
    }
}

pub(crate) fn enabled() -> bool {
    super::tune::sample_locations()
}

pub(crate) fn for_words(samples: u8, words: [u32; 16]) -> Option<Locations> {
    if samples <= 1 || !enabled() {
        return None;
    }
    type Memo = (u8, [u32; 16], Option<Locations>);
    thread_local! {
        static MEMO: std::cell::Cell<Option<Memo>> = const { std::cell::Cell::new(None) };
    }
    MEMO.with(|memo| {
        if let Some((n, w, locations)) = memo.get() {
            if n == samples && w == words {
                return locations;
            }
        }
        let locations = supported(samples, words);
        memo.set(Some((samples, words, locations)));
        locations
    })
}

fn supported(samples: u8, words: [u32; 16]) -> Option<Locations> {
    if words == [0; 16] {
        static LOG: std::sync::Once = std::sync::Once::new();
        LOG.call_once(|| {
            crate::info!("sample locations: registers unprogrammed; retaining standard locations")
        });
        return None;
    }
    let p = Locations::from_words(samples, words)?;
    if crate::gpu::vk::ctx()
        .sample_locations
        .is_some_and(|l| l.accepts(p))
    {
        return Some(p);
    }
    static SEEN: std::sync::Mutex<Vec<Locations>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&p) && seen.len() < 16 {
        seen.push(p);
        crate::warn!(
            "sample locations {} unsupported by this device; retaining standard locations",
            p.token()
        );
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    fn uniform(word: u32) -> [u32; 16] {
        let mut w = [0; 16];
        for p in 0..4 {
            w[p * 4] = word;
        }
        w
    }
    #[test]
    fn quarter_grid_is_signed_from_centre_and_keeps_index_order() {
        let p = Locations::from_words(4, uniform(0x444cc4cc)).unwrap();
        assert_eq!(p.grid, 1);
        assert_eq!(
            p.positions().collect::<Vec<_>>(),
            [[4, 4], [12, 4], [4, 12], [12, 12]]
        );
        assert!(Locations::from_words(4, [0; 16]).is_none());
        assert_eq!(Locations::parse(&p.token()), Some(p));
        assert!(Locations::from_words(4, uniform(0x622ae6ae)).is_none());
        assert_eq!(p.register_words(), uniform(0x444cc4cc));
        assert_eq!(Locations::from_words(4, p.register_words()), Some(p));
    }
    #[test]
    fn distinct_pixel_patterns_and_device_limits_are_not_silently_collapsed() {
        let mut w = uniform(0x444cc4cc);
        w[4] = 0x44c44ccc;
        let p = Locations::from_words(4, w).unwrap();
        assert_eq!(p.grid, 2);
        assert_eq!(p.positions().count(), 16);
        assert_eq!(Locations::from_words(4, p.register_words()), Some(p));
        assert_eq!(Locations::parse(&p.token()), Some(p));
        let l = Limits {
            counts: 4,
            grid: [2, 2],
            range: [0., 1.],
            subpixel_bits: 4,
            variable: false,
        };
        assert!(l.accepts(p));
        assert!(!Limits { grid: [1, 1], ..l }.accepts(p));
        assert!(!Limits { counts: 2, ..l }.accepts(p));
        assert!(
            !Limits {
                range: [0.5, 1.],
                ..l
            }
            .accepts(p)
        );
        assert!(
            !Limits {
                subpixel_bits: 0,
                ..l
            }
            .accepts(p)
        );
    }
}

impl From<Locations> for String {
    fn from(p: Locations) -> Self {
        p.token()
    }
}
impl TryFrom<String> for Locations {
    type Error = String;
    fn try_from(s: String) -> Result<Self, Self::Error> {
        Self::parse(&s).ok_or_else(|| "invalid sample location recipe".into())
    }
}
