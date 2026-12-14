//! Image formats.
//!
//! `Format` names the formats the runtime decodes PS5 descriptors into (texture T#s, colour and
//! depth targets) and the few it uses for its own images. The values are numbered exactly as
//! `VkFormat` numbers them. That is deliberate: pipeline keys, the precompile store and pipeline
//! cache fingerprints hashed `VkFormat` numbers before this type existed, and keeping the numbering
//! keeps those on-disk stores valid on every backend. The Vulkan backend converts by value; other
//! backends map each format through their own table.

use super::Aspects;

macro_rules! formats {
    ($($name:ident = $raw:expr,)*) => {
        /// An image format (see the module documentation for the numbering).
        #[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
        #[repr(transparent)]
        pub struct Format(i32);

        #[allow(non_upper_case_globals)]
        impl Format {
            $(pub const $name: Self = Self($raw);)*

            /// Every named format.
            pub const ALL: &[Format] = &[$(Self::$name,)*];

            pub const fn name(self) -> Option<&'static str> {
                match self.0 {
                    $($raw => Some(stringify!($name)),)*
                    _ => None,
                }
            }
        }
    };
}

formats! {
    UNDEFINED = 0,
    R4G4B4A4_UNORM_PACK16 = 2,
    R5G6B5_UNORM_PACK16 = 4,
    R5G5B5A1_UNORM_PACK16 = 6,
    A1R5G5B5_UNORM_PACK16 = 8,
    R8_UNORM = 9,
    R8_SNORM = 10,
    R8_UINT = 13,
    R8_SINT = 14,
    R8_SRGB = 15,
    R8G8_UNORM = 16,
    R8G8_SNORM = 17,
    R8G8_UINT = 20,
    R8G8_SINT = 21,
    R8G8_SRGB = 22,
    R8G8B8A8_UNORM = 37,
    R8G8B8A8_SNORM = 38,
    R8G8B8A8_UINT = 41,
    R8G8B8A8_SINT = 42,
    R8G8B8A8_SRGB = 43,
    B8G8R8A8_UNORM = 44,
    B8G8R8A8_SRGB = 50,
    A2R10G10B10_UNORM_PACK32 = 58,
    A2B10G10R10_UNORM_PACK32 = 64,
    A2B10G10R10_UINT_PACK32 = 68,
    R16_UNORM = 70,
    R16_SNORM = 71,
    R16_UINT = 74,
    R16_SINT = 75,
    R16_SFLOAT = 76,
    R16G16_UNORM = 77,
    R16G16_SNORM = 78,
    R16G16_UINT = 81,
    R16G16_SINT = 82,
    R16G16_SFLOAT = 83,
    R16G16B16A16_UNORM = 91,
    R16G16B16A16_SNORM = 92,
    R16G16B16A16_UINT = 95,
    R16G16B16A16_SINT = 96,
    R16G16B16A16_SFLOAT = 97,
    R32_UINT = 98,
    R32_SINT = 99,
    R32_SFLOAT = 100,
    R32G32_UINT = 101,
    R32G32_SINT = 102,
    R32G32_SFLOAT = 103,
    R64_UINT = 110,
    R64_SINT = 111,
    R32G32B32A32_UINT = 107,
    R32G32B32A32_SINT = 108,
    R32G32B32A32_SFLOAT = 109,
    B10G11R11_UFLOAT_PACK32 = 122,
    E5B9G9R9_UFLOAT_PACK32 = 123,
    D16_UNORM = 124,
    X8_D24_UNORM_PACK32 = 125,
    D32_SFLOAT = 126,
    S8_UINT = 127,
    D16_UNORM_S8_UINT = 128,
    D24_UNORM_S8_UINT = 129,
    D32_SFLOAT_S8_UINT = 130,
    BC1_RGB_UNORM_BLOCK = 131,
    BC1_RGBA_UNORM_BLOCK = 133,
    BC1_RGBA_SRGB_BLOCK = 134,
    BC2_UNORM_BLOCK = 135,
    BC2_SRGB_BLOCK = 136,
    BC3_UNORM_BLOCK = 137,
    BC3_SRGB_BLOCK = 138,
    BC4_UNORM_BLOCK = 139,
    BC4_SNORM_BLOCK = 140,
    BC5_UNORM_BLOCK = 141,
    BC5_SNORM_BLOCK = 142,
    BC6H_UFLOAT_BLOCK = 143,
    BC6H_SFLOAT_BLOCK = 144,
    BC7_UNORM_BLOCK = 145,
    BC7_SRGB_BLOCK = 146,
}

impl Format {
    /// The `VkFormat` number (used by persisted keys; see the module documentation).
    pub const fn as_raw(self) -> i32 {
        self.0
    }

    /// The format with `VkFormat` number `raw`.
    pub const fn from_raw(raw: i32) -> Self {
        Self(raw)
    }

    /// Bytes per texel (per 4x4 block of compressed formats); 0 if unknown.
    pub const fn texel_bytes(self) -> u32 {
        use Format as F;
        match self {
            F::R8_UNORM | F::R8_SNORM | F::R8_UINT | F::R8_SINT | F::R8_SRGB | F::S8_UINT => 1,
            F::R16_UNORM | F::R16_SNORM | F::R16_UINT | F::R16_SINT | F::R16_SFLOAT | F::R8G8_UNORM | F::R8G8_SNORM | F::R8G8_UINT | F::R8G8_SINT | F::R8G8_SRGB | F::D16_UNORM => 2,
            F::R4G4B4A4_UNORM_PACK16 | F::R5G6B5_UNORM_PACK16 | F::R5G5B5A1_UNORM_PACK16 | F::A1R5G5B5_UNORM_PACK16 => 2,
            F::R32_UINT | F::R32_SINT | F::R32_SFLOAT | F::R16G16_UNORM | F::R16G16_SNORM | F::R16G16_UINT | F::R16G16_SINT | F::R16G16_SFLOAT | F::B10G11R11_UFLOAT_PACK32 | F::A2B10G10R10_UNORM_PACK32 | F::A2B10G10R10_UINT_PACK32
            | F::A2R10G10B10_UNORM_PACK32 | F::R8G8B8A8_UNORM | F::R8G8B8A8_SNORM | F::R8G8B8A8_UINT | F::R8G8B8A8_SINT | F::R8G8B8A8_SRGB | F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB | F::E5B9G9R9_UFLOAT_PACK32 | F::D32_SFLOAT => 4,
            F::R64_UINT | F::R64_SINT | F::R32G32_UINT | F::R32G32_SINT | F::R32G32_SFLOAT | F::R16G16B16A16_UNORM | F::R16G16B16A16_SNORM | F::R16G16B16A16_UINT | F::R16G16B16A16_SINT | F::R16G16B16A16_SFLOAT | F::D32_SFLOAT_S8_UINT => 8,
            F::R32G32B32A32_UINT | F::R32G32B32A32_SINT | F::R32G32B32A32_SFLOAT => 16,
            F::BC1_RGBA_UNORM_BLOCK | F::BC1_RGBA_SRGB_BLOCK | F::BC4_UNORM_BLOCK | F::BC4_SNORM_BLOCK => 8,
            F::BC2_UNORM_BLOCK | F::BC2_SRGB_BLOCK | F::BC3_UNORM_BLOCK | F::BC3_SRGB_BLOCK | F::BC5_UNORM_BLOCK | F::BC5_SNORM_BLOCK | F::BC6H_UFLOAT_BLOCK | F::BC6H_SFLOAT_BLOCK | F::BC7_UNORM_BLOCK | F::BC7_SRGB_BLOCK => 16,
            _ => 0,
        }
    }

    /// A depth and/or stencil format.
    pub const fn is_depth(self) -> bool {
        matches!(self, Format::D16_UNORM | Format::D32_SFLOAT | Format::D32_SFLOAT_S8_UINT | Format::D16_UNORM_S8_UINT | Format::D24_UNORM_S8_UINT | Format::S8_UINT)
    }

    pub const fn has_stencil(self) -> bool {
        matches!(self, Format::D32_SFLOAT_S8_UINT | Format::D16_UNORM_S8_UINT | Format::D24_UNORM_S8_UINT | Format::S8_UINT)
    }

    /// All aspects of the format.
    pub const fn aspects(self) -> Aspects {
        match self {
            Format::D16_UNORM | Format::D32_SFLOAT => Aspects::DEPTH,
            Format::S8_UINT => Aspects::STENCIL,
            f if f.is_depth() => Aspects::DEPTH.union(Aspects::STENCIL),
            _ => Aspects::COLOR,
        }
    }

    /// A block-compressed (BC1-BC7) format.
    pub const fn is_compressed(self) -> bool {
        self.0 >= Format::BC1_RGB_UNORM_BLOCK.0 && self.0 <= Format::BC7_SRGB_BLOCK.0
    }
}

impl std::fmt::Debug for Format {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.name() {
            Some(n) => f.write_str(n),
            None => write!(f, "Format({})", self.0),
        }
    }
}
