//! Fixed-function state: primitive topology, blending, depth/stencil tests, rasterization,
//! component swizzles and samplers.
//!
//! The core decodes the PS5's registers and descriptors (CB_BLENDn_CONTROL, DB_DEPTH_CONTROL,
//! VGT_PRIMITIVE_TYPE, S#, T# swizzles) into these; backends map them onto their own enums.

/// How vertices assemble into primitives.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(unix, derive(serde::Serialize, serde::Deserialize))]
pub enum Topology {
    PointList,
    LineList,
    LineStrip,
    TriangleList,
    TriangleStrip,
    /// Not native on every backend (Metal rewrites fans into lists).
    TriangleFan,
    /// Three-control-point patches for generated tessellation stages.
    PatchList,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(unix, derive(serde::Serialize, serde::Deserialize))]
pub enum BlendFactor {
    Zero,
    One,
    SrcColor,
    OneMinusSrcColor,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstAlpha,
    OneMinusDstAlpha,
    DstColor,
    OneMinusDstColor,
    SrcAlphaSaturate,
    ConstantColor,
    OneMinusConstantColor,
    Src1Color,
    OneMinusSrc1Color,
    Src1Alpha,
    OneMinusSrc1Alpha,
    ConstantAlpha,
    OneMinusConstantAlpha,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(unix, derive(serde::Serialize, serde::Deserialize))]
pub enum BlendOp {
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CompareOp {
    Never,
    Less,
    Equal,
    LessOrEqual,
    Greater,
    NotEqual,
    GreaterOrEqual,
    Always,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum StencilOp {
    Keep,
    Zero,
    Replace,
    IncrementClamp,
    DecrementClamp,
    Invert,
    IncrementWrap,
    DecrementWrap,
}

/// The faces of the stencil state a setter applies to.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum StencilFace {
    Front,
    Back,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CullMode {
    None,
    Front,
    Back,
    FrontAndBack,
}

impl CullMode {
    pub const fn new(front: bool, back: bool) -> Self {
        match (front, back) {
            (false, false) => CullMode::None,
            (true, false) => CullMode::Front,
            (false, true) => CullMode::Back,
            (true, true) => CullMode::FrontAndBack,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FrontFace {
    Clockwise,
    CounterClockwise,
}

/// Where a view's component comes from.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Swizzle {
    Zero,
    One,
    R,
    G,
    B,
    A,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AddressMode {
    Repeat,
    MirroredRepeat,
    ClampToEdge,
    /// Mirrored once, then clamped (needs `Caps::mirror_clamp` on Vulkan).
    MirrorClampToEdge,
    ClampToBorder,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Filter {
    Nearest,
    Linear,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BorderColor {
    TransparentBlack,
    OpaqueBlack,
    OpaqueWhite,
}

/// A sampler.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SamplerDesc {
    pub mag: Filter,
    pub min: Filter,
    pub mip: Filter,
    /// U, V, W.
    pub address: [AddressMode; 3],
    pub lod_bias: f32,
    pub min_lod: f32,
    pub max_lod: f32,
    /// Anisotropic filtering up to this many samples.
    pub anisotropy: Option<f32>,
    /// Depth-compare sampling with this function.
    pub compare: Option<CompareOp>,
    pub border: BorderColor,
}
