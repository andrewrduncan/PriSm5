//! Portable shader build inputs. Lists contain fingerprints and bounded declarative
//! settings only; executable code, addresses and local rendering policy stay outside.
use std::collections::{BTreeMap, BTreeSet};

pub const VERSION: u32 = 1;
pub const MAX_FILE_BYTES: usize = 64 << 20;
pub const MAX_LINE_BYTES: usize = 1 << 20;
pub const MAX_RECORDS: usize = 65_536;
pub const MAX_VARIANTS_PER_SHADER: usize = 256;
pub const MAX_BINDINGS: usize = 256;
pub const MAX_SITES: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Fingerprint(pub [u8; 32]);
impl Fingerprint {
    pub fn from_hex(s: &str) -> Option<Self> {
        if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let mut out = [0u8; 32];
        for (k, c) in s.as_bytes().chunks_exact(2).enumerate() {
            out[k] = u8::from_str_radix(std::str::from_utf8(c).ok()?, 16).ok()?;
        }
        Some(Self(out))
    }
    /// Stable across Rust hashers, translators and drivers. Words are little endian.
    pub fn of_words(words: &[u32]) -> std::io::Result<Self> {
        let mut h = crate::sha::Sha256::new()?;
        h.update(b"P5SHADER1\0")?;
        h.update(&(words.len() as u64).to_le_bytes())?;
        let mut bytes = [0u8; 4096];
        for chunk in words.chunks(1024) {
            for (k, w) in chunk.iter().enumerate() {
                bytes[k * 4..k * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            h.update(&bytes[..chunk.len() * 4])?;
        }
        Ok(Self(h.finish()?))
    }
    pub fn fused(front: Self, back: Self, offset: u32) -> std::io::Result<Self> {
        let mut h = crate::sha::Sha256::new()?;
        h.update(b"P5FUSED1\0")?;
        h.update(&front.0)?;
        h.update(&back.0)?;
        h.update(&offset.to_le_bytes())?;
        Ok(Self(h.finish()?))
    }
    pub fn hex(self) -> String {
        crate::sha::hex(&self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Site {
    pub pc: u32,
    pub sampler: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BufferFormat {
    Fixed(u8),
    Runtime,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Resource {
    Buffer {
        format: BufferFormat,
        selectors: u16,
        /// Read page by page: the title's range goes on past a hole in its memory, which a binding
        /// can't span. Said by the title's own layout of memory, not by an address; without it the
        /// version is another one (966 of 1,258 graphics versions of an NBA 2K27 match, 2026-12-30).
        paged: bool,
    },
    Image {
        dimension: u8,
        class: u8,
        depth: bool,
        order: u16,
    },
    Sampler {
        unnormalized: bool,
    },
    Global,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Binding {
    /// Instruction offsets and roles identify the binding across analysis reorderings.
    pub sites: Vec<Site>,
    pub resource: Resource,
}

/// How a version that ran bound its large image tables: whole, or only the entries the program was
/// seen to read (`rdna::translate::Learn`). What the game's tables hold at a dispatch decides it, not
/// the program alone, so a list must say it: without it GTA VI's list built 449 of 1,248 programs in a
/// form no dispatch asks for (2026-12-29). The number: how often the tables had grown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Learned {
    No,
    Tables(u8),
    Pools(u8),
}
impl Learned {
    pub const MOST: u8 = 2;
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Compute {
    pub code: Fingerprint,
    pub rsrc2: u32,
    pub local: [u32; 3],
    pub wave64: bool,
    /// Observed execution variant; the loader applies the current batching policy.
    pub batched: bool,
    /// Observed thread-sized dispatch variant, never expanded into an unused one.
    /// None means the legacy use record did not retain whole/partial.
    pub partial: Option<bool>,
    /// None: the record is from before lists said it (never the same as a known `No`).
    pub learned: Option<Learned>,
    /// The version reads its plain data on the GPU, its program being one that waits for GPU work
    /// that writes it: made from another plan than one that does not, so its bindings are too. A
    /// program with such a version runs in that form alone.
    pub waits: bool,
    pub bindings: Vec<Binding>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Input {
    pub parameter: u8,
    pub flat: bool,
    pub default: Option<u8>,
    pub custom: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Target {
    pub export: u8,
    pub class: u8,
    pub target: Option<u8>,
    pub permutation: [u8; 4],
}
impl Default for Target {
    fn default() -> Self {
        Self {
            export: 0,
            class: 0,
            target: None,
            permutation: [0, 1, 2, 3],
        }
    }
}

/// Where the back half of a joined program may be linked, from the front half's start.
pub const MAX_FUSED_OFFSET: u32 = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Fused {
    pub front: Fingerprint,
    pub back: Fingerprint,
    /// Relative byte offset, never a process address.
    pub offset: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Primitive {
    /// Guest LDS allocation in bytes, not a device address or native handle.
    pub lds_bytes: u32,
    pub triangles: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Stage {
    pub code: Fingerprint,
    pub users: u8,
    pub wave64: bool,
    pub batched: bool,
    pub base_instance: Option<u8>,
    pub position: u32,
    pub ps_input_addr: u32,
    pub inputs: Vec<Input>,
    pub targets: [Target; 8],
    pub early_tests: bool,
    pub early_ok: bool,
    pub depth_side: u8,
    pub tessellation: u32,
    pub fused: Option<Fused>,
    pub primitive: Option<Primitive>,
    /// None: the record is from before lists said it (never the same as a known `No`).
    pub learned: Option<Learned>,
    pub bindings: Vec<Binding>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GraphicsState {
    pub rectangle: bool,
    pub colors: [u32; 8],
    pub blend: [u32; 8],
    pub masks: [u8; 8],
    pub depth: u32,
    pub topology: u8,
    pub depth_clamp: u8,
    pub fill: u8,
    /// Where the title puts a multisampled draw's samples (PA_SC_AA_SAMPLE_LOCS_PIXEL_*: four words
    /// a pixel, four pixels); all 0: the standard places.
    pub places: [u32; 16],
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Recipe {
    Compute(Compute),
    Graphics {
        vertex: Stage,
        pixel: Option<Stage>,
        state: GraphicsState,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    pub recipe: Recipe,
    pub runs: u32,
    /// False means the count is a verified lower bound, not an invented total.
    pub runs_exact: bool,
    pub first_use: u32,
    pub source_count: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReadReport {
    pub accepted: usize,
    pub skipped: usize,
    pub duplicates: usize,
    pub limited: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Insertion {
    Added,
    Duplicate,
    Full,
    ShaderFull,
}

#[derive(Clone, Debug, Default)]
pub struct Book {
    records: BTreeMap<Recipe, Record>,
    variants: BTreeMap<(Fingerprint, Option<Fingerprint>, bool), BTreeSet<Recipe>>,
}

impl Book {
    pub fn len(&self) -> usize {
        self.records.len()
    }
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
    pub fn records(&self) -> Vec<&Record> {
        let mut rows: Vec<_> = self.records.values().collect();
        rows.sort_by_key(|r| (r.first_use, std::cmp::Reverse(r.runs), &r.recipe));
        rows
    }

    /// Anonymous aggregate counts cannot safely be added: two lists may share runs.
    /// An exporter that still has local witnesses merges those before encoding.
    pub fn insert(&mut self, record: Record) -> Insertion {
        if let Some(old) = self.records.get_mut(&record.recipe) {
            old.first_use = old.first_use.min(record.first_use);
            old.runs_exact = false;
            old.runs = old.runs.max(record.runs);
            old.source_count = old.source_count.max(record.source_count);
            return Insertion::Duplicate;
        }
        let group=match &record.recipe {
            Recipe::Compute(c)=>(c.code,None,false),
            Recipe::Graphics{vertex,pixel,..}=>(vertex.code,pixel.as_ref().map(|p|p.code),true),
        };
        // Compare only this shader's bounded set, never the whole list. A known
        // value refines a missing one, but incomparable partial observations
        // must not manufacture a combination that was never observed.
        let siblings=self.variants.entry(group).or_default();
        let mut replaced=Vec::new();
        for sibling in siblings.iter() {
            if refines(sibling,&record.recipe) {return Insertion::Duplicate;}
            if refines(&record.recipe,sibling) {replaced.push(sibling.clone());}
        }
        if self.records.len()-replaced.len() >= MAX_RECORDS {return Insertion::Full;}
        if siblings.len()-replaced.len() >= MAX_VARIANTS_PER_SHADER {return Insertion::ShaderFull;}
        for old in &replaced {
            self.records.remove(old);
            siblings.remove(old);
        }
        // Unknown evidence cannot establish counts or first use for a specific
        // version. Only the incoming, actually observed record supplies these.
        siblings.insert(record.recipe.clone());
        self.records.insert(record.recipe.clone(), record);
        if replaced.is_empty() {Insertion::Added}else{Insertion::Duplicate}
    }
}

/// Whether every fact in `less` agrees with the observation in `more`.
fn refines(more: &Recipe, less: &Recipe) -> bool {
    let mut comparable=more.clone();
    match (&mut comparable,less) {
        (Recipe::Compute(a),Recipe::Compute(b))=> {
            if b.partial.is_none() {a.partial=None;}
            if b.learned.is_none() {a.learned=None;}
        }
        (Recipe::Graphics{vertex:a,pixel:ap,..},Recipe::Graphics{vertex:b,pixel:bp,..})=> {
            if b.learned.is_none() {a.learned=None;}
            if let (Some(a),Some(b))=(ap,bp) {
                if b.learned.is_none() {a.learned=None;}
            }
        }
        _=>return false,
    }
    comparable==*less
}

mod format;
pub use format::{canonical_bindings, decode_line, encode_line, read, write};

mod packed;
pub use packed::{read_asset, compress_asset, MAX_PACKED_BYTES};
