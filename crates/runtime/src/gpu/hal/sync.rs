//! Execution and memory dependencies: pipeline stages, memory access kinds, image layouts and the
//! barriers built from them.
//!
//! The sets are exactly the stages and accesses the runtime orders work by. Vulkan maps them one
//! for one onto `VkPipelineStageFlags`/`VkAccessFlags`. Metal 4 maps stages onto `MTLStages` and
//! ignores layouts.

use super::backend::Image;

macro_rules! flag_set {
    ($(#[$doc:meta])* $name:ident { $($(#[$fdoc:meta])* $flag:ident = $bit:expr,)* }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
        pub struct $name(u32);
        impl $name {
            $($(#[$fdoc])* pub const $flag: Self = Self(1 << $bit);)*
            pub const fn empty() -> Self { Self(0) }
            pub const fn bits(self) -> u32 { self.0 }
            pub const fn is_empty(self) -> bool { self.0 == 0 }
            pub const fn contains(self, other: Self) -> bool { self.0 & other.0 == other.0 }
            pub const fn intersects(self, other: Self) -> bool { self.0 & other.0 != 0 }
            pub const fn union(self, other: Self) -> Self { Self(self.0 | other.0) }
            /// Every flag with its name, for backends' tables and for `Debug`.
            pub const ALL_FLAGS: &[(&str, Self)] = &[$((stringify!($flag), Self::$flag),)*];
        }
        impl std::ops::BitOr for $name {
            type Output = Self;
            fn bitor(self, o: Self) -> Self { Self(self.0 | o.0) }
        }
        impl std::ops::BitOrAssign for $name {
            fn bitor_assign(&mut self, o: Self) { self.0 |= o.0 }
        }
        impl std::fmt::Debug for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                let names: Vec<&str> = Self::ALL_FLAGS.iter().filter(|(_, v)| self.contains(*v)).map(|(n, _)| *n).collect();
                write!(f, "{}({})", stringify!($name), if names.is_empty() { "empty".to_string() } else { names.join(" | ") })
            }
        }
    };
}

flag_set! {
    /// Where in the GPU's work a dependency starts or ends.
    Stages {
        /// Before any work (the start of a dependency that waits for nothing).
        TOP = 0,
        /// Reading indirect draw and dispatch arguments.
        DRAW_INDIRECT = 1,
        /// Depth and stencil tests before pixel shading.
        EARLY_FRAGMENT_TESTS = 2,
        /// Depth and stencil tests and writes after pixel shading.
        LATE_FRAGMENT_TESTS = 3,
        /// Colour attachment blending and writes.
        COLOR_OUTPUT = 4,
        COMPUTE = 5,
        /// Copies, fills, updates, blits and clears.
        TRANSFER = 6,
        /// The end of all work (the end of a dependency nothing waits on).
        BOTTOM = 7,
        /// Host (CPU) reads and writes of mapped memory.
        HOST = 8,
        /// All work.
        ALL = 9,
    }
}

flag_set! {
    /// The memory accesses a dependency makes visible.
    Access {
        SHADER_READ = 0,
        SHADER_WRITE = 1,
        COLOR_READ = 2,
        COLOR_WRITE = 3,
        DEPTH_STENCIL_READ = 4,
        DEPTH_STENCIL_WRITE = 5,
        TRANSFER_READ = 6,
        TRANSFER_WRITE = 7,
        HOST_READ = 8,
        HOST_WRITE = 9,
        /// Any read.
        MEMORY_READ = 10,
        /// Any write.
        MEMORY_WRITE = 11,
    }
}

flag_set! {
    /// The planes of an image a barrier or view covers.
    Aspects {
        COLOR = 0,
        DEPTH = 1,
        STENCIL = 2,
    }
}

/// How an image's contents are arranged for its next use. The runtime keeps images in `General`
/// apart from transfers and presentation. Backends without layouts (Metal) ignore them.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Layout {
    /// The contents may be discarded.
    Undefined,
    General,
    TransferSrc,
    TransferDst,
    /// Ready for the presentation engine.
    Present,
}

/// Mip levels and array layers of an image.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Subresources {
    pub aspects: Aspects,
    pub base_level: u32,
    pub levels: u32,
    pub base_layer: u32,
    pub layers: u32,
}

impl Subresources {
    /// Every level and layer (`levels`/`layers` of `REMAINING`).
    pub const REMAINING: u32 = u32::MAX;

    /// All levels and layers of the given aspects.
    pub const fn all(aspects: Aspects) -> Self {
        Self { aspects, base_level: 0, levels: Self::REMAINING, base_layer: 0, layers: Self::REMAINING }
    }

    /// The colour aspect, all levels and layers.
    pub const COLOR: Self = Self::all(Aspects::COLOR);
}

/// A dependency on all memory: `src` accesses become visible to `dst` accesses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MemoryBarrier {
    pub src: Access,
    pub dst: Access,
}

impl MemoryBarrier {
    pub const fn new(src: Access, dst: Access) -> Self {
        Self { src, dst }
    }
}

/// A dependency on part of one image, with a layout change.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ImageBarrier {
    pub image: Image,
    pub range: Subresources,
    pub old: Layout,
    pub new: Layout,
    pub src: Access,
    pub dst: Access,
}

impl ImageBarrier {
    /// A layout change of `range`, with no accesses made visible (`src`/`dst` set them).
    pub const fn new(image: Image, range: Subresources, old: Layout, new: Layout) -> Self {
        Self { image, range, old, new, src: Access::empty(), dst: Access::empty() }
    }
    pub const fn access(mut self, src: Access, dst: Access) -> Self {
        self.src = src;
        self.dst = dst;
        self
    }
}
