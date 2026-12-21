//! Programs (DESIGN.md §4): guest code re-encoded for the host through the ACO bridge.

#[cfg(target_os = "linux")]
pub mod aco;
#[cfg(target_os = "linux")]
pub mod graphics;
pub mod store;

/// One lifted program.
#[derive(Clone, Debug)]
pub struct Lifted {
    pub code: Vec<u32>,
    pub vgprs: u32,
    pub log: String,
    pub attribute_ring: Option<AttributeRing>,
}

/// Additional user data required by a lifted primitive program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttributeRing {
    /// Quartet relative to USER_DATA_GS_0, containing a swizzled buffer descriptor.
    pub user_sgpr: u32,
    pub host_user_sgprs: u32,
    /// The descriptor's stride is `param_exports * 16` bytes.
    pub param_exports: u32,
}
